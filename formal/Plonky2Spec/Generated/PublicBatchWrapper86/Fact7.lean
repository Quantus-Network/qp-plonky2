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

theorem publicBatchWrapper86_f5826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 478 79) = a (.wire 20 43) * a (.virt 3632) := by
  have c30603 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30604 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30605 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_478_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row478 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_478_19
  simp only [← c30603, ← c30604, ← c30605] at e_478_19
  have hr := e_478_19
  linear_combination hr

theorem publicBatchWrapper86_f5827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 3) = a (.wire 20 43) * a (.virt 3633) := by
  have c30606 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30607 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30608 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_0
  simp only [← c30606, ← c30607, ← c30608] at e_479_0
  have hr := e_479_0
  linear_combination hr

theorem publicBatchWrapper86_f5828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 7) = a (.wire 20 43) * a (.virt 3634) := by
  have c30609 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30610 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30611 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_1
  simp only [← c30609, ← c30610, ← c30611] at e_479_1
  have hr := e_479_1
  linear_combination hr

theorem publicBatchWrapper86_f5829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 11) = a (.wire 20 43) * a (.virt 3635) := by
  have c30612 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30613 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30614 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_2
  simp only [← c30612, ← c30613, ← c30614] at e_479_2
  have hr := e_479_2
  linear_combination hr

theorem publicBatchWrapper86_f5830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 15) = a (.wire 20 43) * a (.virt 3636) := by
  have c30615 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30616 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30617 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_3
  simp only [← c30615, ← c30616, ← c30617] at e_479_3
  have hr := e_479_3
  linear_combination hr

theorem publicBatchWrapper86_f5831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 19) = a (.wire 20 43) * a (.virt 3637) := by
  have c30618 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30619 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30620 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_4
  simp only [← c30618, ← c30619, ← c30620] at e_479_4
  have hr := e_479_4
  linear_combination hr

theorem publicBatchWrapper86_f5832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 23) = a (.wire 20 43) * a (.virt 3638) := by
  have c30621 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30622 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30623 := (publicBatchWrapper86_copies956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_479_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_5
  simp only [← c30621, ← c30622, ← c30623] at e_479_5
  have hr := e_479_5
  linear_combination hr

theorem publicBatchWrapper86_f5833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 27) = a (.wire 20 43) * a (.virt 3639) := by
  have c30624 := (publicBatchWrapper86_copies957 a h).1
  have c30625 := (publicBatchWrapper86_copies957 a h).2.1
  have c30626 := (publicBatchWrapper86_copies957 a h).2.2.1
  have e_479_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_6
  simp only [← c30624, ← c30625, ← c30626] at e_479_6
  have hr := e_479_6
  linear_combination hr

theorem publicBatchWrapper86_f5834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 31) = a (.wire 20 43) * a (.virt 3640) := by
  have c30627 := (publicBatchWrapper86_copies957 a h).2.2.2.1
  have c30628 := (publicBatchWrapper86_copies957 a h).2.2.2.2.1
  have c30629 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.1
  have e_479_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_7
  simp only [← c30627, ← c30628, ← c30629] at e_479_7
  have hr := e_479_7
  linear_combination hr

theorem publicBatchWrapper86_f5835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 35) = a (.wire 20 43) * a (.virt 3641) := by
  have c30630 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.1
  have c30631 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.1
  have c30632 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.1
  have e_479_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_8
  simp only [← c30630, ← c30631, ← c30632] at e_479_8
  have hr := e_479_8
  linear_combination hr

theorem publicBatchWrapper86_f5836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 39) = a (.wire 20 43) * a (.virt 3642) := by
  have c30633 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.1
  have c30634 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30635 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_9
  simp only [← c30633, ← c30634, ← c30635] at e_479_9
  have hr := e_479_9
  linear_combination hr

theorem publicBatchWrapper86_f5837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 43) = a (.wire 20 43) * a (.virt 3643) := by
  have c30636 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30637 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30638 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_10
  simp only [← c30636, ← c30637, ← c30638] at e_479_10
  have hr := e_479_10
  linear_combination hr

theorem publicBatchWrapper86_f5838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 47) = a (.wire 20 43) * a (.virt 3644) := by
  have c30639 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30640 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30641 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_11
  simp only [← c30639, ← c30640, ← c30641] at e_479_11
  have hr := e_479_11
  linear_combination hr

theorem publicBatchWrapper86_f5839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 51) = a (.wire 20 43) * a (.virt 3645) := by
  have c30642 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30643 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30644 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_12
  simp only [← c30642, ← c30643, ← c30644] at e_479_12
  have hr := e_479_12
  linear_combination hr

theorem publicBatchWrapper86_f5840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 55) = a (.wire 20 43) * a (.virt 3646) := by
  have c30645 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30646 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30647 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_13
  simp only [← c30645, ← c30646, ← c30647] at e_479_13
  have hr := e_479_13
  linear_combination hr

theorem publicBatchWrapper86_f5841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 59) = a (.wire 20 43) * a (.virt 3647) := by
  have c30648 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30649 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30650 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_14
  simp only [← c30648, ← c30649, ← c30650] at e_479_14
  have hr := e_479_14
  linear_combination hr

theorem publicBatchWrapper86_f5842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 63) = a (.wire 20 43) * a (.virt 3648) := by
  have c30651 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30652 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30653 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_479_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_15
  simp only [← c30651, ← c30652, ← c30653] at e_479_15
  have hr := e_479_15
  linear_combination hr

theorem publicBatchWrapper86_f5843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 67) = a (.wire 20 43) * a (.virt 3649) := by
  have c30654 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30655 := (publicBatchWrapper86_copies957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30656 := (publicBatchWrapper86_copies958 a h).1
  have e_479_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_16
  simp only [← c30654, ← c30655, ← c30656] at e_479_16
  have hr := e_479_16
  linear_combination hr

theorem publicBatchWrapper86_f5844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 71) = a (.wire 20 43) * a (.virt 3650) := by
  have c30657 := (publicBatchWrapper86_copies958 a h).2.1
  have c30658 := (publicBatchWrapper86_copies958 a h).2.2.1
  have c30659 := (publicBatchWrapper86_copies958 a h).2.2.2.1
  have e_479_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_17
  simp only [← c30657, ← c30658, ← c30659] at e_479_17
  have hr := e_479_17
  linear_combination hr

theorem publicBatchWrapper86_f5845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 75) = a (.wire 20 43) * a (.virt 3651) := by
  have c30660 := (publicBatchWrapper86_copies958 a h).2.2.2.2.1
  have c30661 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.1
  have c30662 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.1
  have e_479_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_18
  simp only [← c30660, ← c30661, ← c30662] at e_479_18
  have hr := e_479_18
  linear_combination hr

theorem publicBatchWrapper86_f5846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 479 79) = a (.wire 20 43) * a (.virt 3652) := by
  have c30663 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.1
  have c30664 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.1
  have c30665 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.1
  have e_479_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row479 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_479_19
  simp only [← c30663, ← c30664, ← c30665] at e_479_19
  have hr := e_479_19
  linear_combination hr

theorem publicBatchWrapper86_f5847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 3) = a (.wire 20 43) * a (.virt 3653) := by
  have c30666 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30667 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30668 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_0
  simp only [← c30666, ← c30667, ← c30668] at e_480_0
  have hr := e_480_0
  linear_combination hr

theorem publicBatchWrapper86_f5848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 7) = a (.wire 20 43) * a (.virt 3654) := by
  have c30669 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30670 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30671 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_1
  simp only [← c30669, ← c30670, ← c30671] at e_480_1
  have hr := e_480_1
  linear_combination hr

theorem publicBatchWrapper86_f5849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 11) = a (.wire 20 43) * a (.virt 3655) := by
  have c30672 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30673 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30674 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_2
  simp only [← c30672, ← c30673, ← c30674] at e_480_2
  have hr := e_480_2
  linear_combination hr

theorem publicBatchWrapper86_f5850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 15) = a (.wire 20 43) * a (.virt 3656) := by
  have c30675 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30676 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30677 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_3
  simp only [← c30675, ← c30676, ← c30677] at e_480_3
  have hr := e_480_3
  linear_combination hr

theorem publicBatchWrapper86_f5851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 19) = a (.wire 20 43) * a (.virt 3657) := by
  have c30678 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30679 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30680 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_4
  simp only [← c30678, ← c30679, ← c30680] at e_480_4
  have hr := e_480_4
  linear_combination hr

theorem publicBatchWrapper86_f5852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 23) = a (.wire 20 43) * a (.virt 3658) := by
  have c30681 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30682 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30683 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_5
  simp only [← c30681, ← c30682, ← c30683] at e_480_5
  have hr := e_480_5
  linear_combination hr

theorem publicBatchWrapper86_f5853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 27) = a (.wire 20 43) * a (.virt 3659) := by
  have c30684 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30685 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30686 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_6
  simp only [← c30684, ← c30685, ← c30686] at e_480_6
  have hr := e_480_6
  linear_combination hr

theorem publicBatchWrapper86_f5854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 31) = a (.wire 20 43) * a (.virt 3660) := by
  have c30687 := (publicBatchWrapper86_copies958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30688 := (publicBatchWrapper86_copies959 a h).1
  have c30689 := (publicBatchWrapper86_copies959 a h).2.1
  have e_480_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_7
  simp only [← c30687, ← c30688, ← c30689] at e_480_7
  have hr := e_480_7
  linear_combination hr

theorem publicBatchWrapper86_f5855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 35) = a (.wire 20 43) * a (.virt 3661) := by
  have c30690 := (publicBatchWrapper86_copies959 a h).2.2.1
  have c30691 := (publicBatchWrapper86_copies959 a h).2.2.2.1
  have c30692 := (publicBatchWrapper86_copies959 a h).2.2.2.2.1
  have e_480_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_8
  simp only [← c30690, ← c30691, ← c30692] at e_480_8
  have hr := e_480_8
  linear_combination hr

theorem publicBatchWrapper86_f5856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 39) = a (.wire 20 43) * a (.virt 3662) := by
  have c30693 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.1
  have c30694 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.1
  have c30695 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.1
  have e_480_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_9
  simp only [← c30693, ← c30694, ← c30695] at e_480_9
  have hr := e_480_9
  linear_combination hr

theorem publicBatchWrapper86_f5857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 43) = a (.wire 20 43) * a (.virt 3663) := by
  have c30696 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.1
  have c30697 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.1
  have c30698 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_480_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_10
  simp only [← c30696, ← c30697, ← c30698] at e_480_10
  have hr := e_480_10
  linear_combination hr

theorem publicBatchWrapper86_f5858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 47) = a (.wire 20 43) * a (.virt 3664) := by
  have c30699 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30700 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30701 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_11
  simp only [← c30699, ← c30700, ← c30701] at e_480_11
  have hr := e_480_11
  linear_combination hr

theorem publicBatchWrapper86_f5859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 51) = a (.wire 20 43) * a (.virt 3665) := by
  have c30702 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30703 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30704 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_12
  simp only [← c30702, ← c30703, ← c30704] at e_480_12
  have hr := e_480_12
  linear_combination hr

theorem publicBatchWrapper86_f5860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 55) = a (.wire 20 43) * a (.virt 3666) := by
  have c30705 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30706 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30707 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_13
  simp only [← c30705, ← c30706, ← c30707] at e_480_13
  have hr := e_480_13
  linear_combination hr

theorem publicBatchWrapper86_f5861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 59) = a (.wire 20 43) * a (.virt 3667) := by
  have c30708 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30709 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30710 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_14
  simp only [← c30708, ← c30709, ← c30710] at e_480_14
  have hr := e_480_14
  linear_combination hr

theorem publicBatchWrapper86_f5862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 63) = a (.wire 20 43) * a (.virt 3668) := by
  have c30711 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30712 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30713 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_15
  simp only [← c30711, ← c30712, ← c30713] at e_480_15
  have hr := e_480_15
  linear_combination hr

theorem publicBatchWrapper86_f5863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 67) = a (.wire 20 43) * a (.virt 3669) := by
  have c30714 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30715 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30716 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_480_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_16
  simp only [← c30714, ← c30715, ← c30716] at e_480_16
  have hr := e_480_16
  linear_combination hr

theorem publicBatchWrapper86_f5864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 71) = a (.wire 20 43) * a (.virt 3670) := by
  have c30717 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30718 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30719 := (publicBatchWrapper86_copies959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_480_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_17
  simp only [← c30717, ← c30718, ← c30719] at e_480_17
  have hr := e_480_17
  linear_combination hr

theorem publicBatchWrapper86_f5865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 75) = a (.wire 20 43) * a (.virt 3671) := by
  have c30720 := (publicBatchWrapper86_copies960 a h).1
  have c30721 := (publicBatchWrapper86_copies960 a h).2.1
  have c30722 := (publicBatchWrapper86_copies960 a h).2.2.1
  have e_480_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_18
  simp only [← c30720, ← c30721, ← c30722] at e_480_18
  have hr := e_480_18
  linear_combination hr

theorem publicBatchWrapper86_f5866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 480 79) = a (.wire 20 43) * a (.virt 3672) := by
  have c30723 := (publicBatchWrapper86_copies960 a h).2.2.2.1
  have c30724 := (publicBatchWrapper86_copies960 a h).2.2.2.2.1
  have c30725 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.1
  have e_480_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row480 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_480_19
  simp only [← c30723, ← c30724, ← c30725] at e_480_19
  have hr := e_480_19
  linear_combination hr

theorem publicBatchWrapper86_f5867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 3) = a (.wire 20 43) * a (.virt 3673) := by
  have c30726 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.1
  have c30727 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.1
  have c30728 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.1
  have e_481_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_0
  simp only [← c30726, ← c30727, ← c30728] at e_481_0
  have hr := e_481_0
  linear_combination hr

theorem publicBatchWrapper86_f5868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 7) = a (.wire 20 43) * a (.virt 3674) := by
  have c30729 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.1
  have c30730 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30731 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_1
  simp only [← c30729, ← c30730, ← c30731] at e_481_1
  have hr := e_481_1
  linear_combination hr

theorem publicBatchWrapper86_f5869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 11) = a (.wire 20 43) * a (.virt 3675) := by
  have c30732 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30733 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30734 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_2
  simp only [← c30732, ← c30733, ← c30734] at e_481_2
  have hr := e_481_2
  linear_combination hr

theorem publicBatchWrapper86_f5870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 15) = a (.wire 20 43) * a (.virt 3676) := by
  have c30735 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30736 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30737 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_3
  simp only [← c30735, ← c30736, ← c30737] at e_481_3
  have hr := e_481_3
  linear_combination hr

theorem publicBatchWrapper86_f5871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 19) = a (.wire 20 43) * a (.virt 3677) := by
  have c30738 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30739 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30740 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_4
  simp only [← c30738, ← c30739, ← c30740] at e_481_4
  have hr := e_481_4
  linear_combination hr

theorem publicBatchWrapper86_f5872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 23) = a (.wire 20 43) * a (.virt 3678) := by
  have c30741 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30742 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30743 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_5
  simp only [← c30741, ← c30742, ← c30743] at e_481_5
  have hr := e_481_5
  linear_combination hr

theorem publicBatchWrapper86_f5873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 27) = a (.wire 20 43) * a (.virt 3679) := by
  have c30744 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30745 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30746 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_6
  simp only [← c30744, ← c30745, ← c30746] at e_481_6
  have hr := e_481_6
  linear_combination hr

theorem publicBatchWrapper86_f5874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 31) = a (.wire 20 43) * a (.virt 3680) := by
  have c30747 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30748 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30749 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_7
  simp only [← c30747, ← c30748, ← c30749] at e_481_7
  have hr := e_481_7
  linear_combination hr

theorem publicBatchWrapper86_f5875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 35) = a (.wire 20 43) * a (.virt 3681) := by
  have c30750 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30751 := (publicBatchWrapper86_copies960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30752 := (publicBatchWrapper86_copies961 a h).1
  have e_481_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_8
  simp only [← c30750, ← c30751, ← c30752] at e_481_8
  have hr := e_481_8
  linear_combination hr

theorem publicBatchWrapper86_f5876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 39) = a (.wire 20 43) * a (.virt 3682) := by
  have c30753 := (publicBatchWrapper86_copies961 a h).2.1
  have c30754 := (publicBatchWrapper86_copies961 a h).2.2.1
  have c30755 := (publicBatchWrapper86_copies961 a h).2.2.2.1
  have e_481_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_9
  simp only [← c30753, ← c30754, ← c30755] at e_481_9
  have hr := e_481_9
  linear_combination hr

theorem publicBatchWrapper86_f5877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 43) = a (.wire 20 43) * a (.virt 3683) := by
  have c30756 := (publicBatchWrapper86_copies961 a h).2.2.2.2.1
  have c30757 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.1
  have c30758 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.1
  have e_481_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_10
  simp only [← c30756, ← c30757, ← c30758] at e_481_10
  have hr := e_481_10
  linear_combination hr

theorem publicBatchWrapper86_f5878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 47) = a (.wire 20 43) * a (.virt 3684) := by
  have c30759 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.1
  have c30760 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.1
  have c30761 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.1
  have e_481_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_11
  simp only [← c30759, ← c30760, ← c30761] at e_481_11
  have hr := e_481_11
  linear_combination hr

theorem publicBatchWrapper86_f5879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 51) = a (.wire 20 43) * a (.virt 3685) := by
  have c30762 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30763 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30764 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_12
  simp only [← c30762, ← c30763, ← c30764] at e_481_12
  have hr := e_481_12
  linear_combination hr

theorem publicBatchWrapper86_f5880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 55) = a (.wire 20 43) * a (.virt 3686) := by
  have c30765 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30766 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30767 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_13
  simp only [← c30765, ← c30766, ← c30767] at e_481_13
  have hr := e_481_13
  linear_combination hr

theorem publicBatchWrapper86_f5881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 59) = a (.wire 20 43) * a (.virt 3687) := by
  have c30768 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30769 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30770 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_14
  simp only [← c30768, ← c30769, ← c30770] at e_481_14
  have hr := e_481_14
  linear_combination hr

theorem publicBatchWrapper86_f5882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 63) = a (.wire 20 43) * a (.virt 3688) := by
  have c30771 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30772 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30773 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_15
  simp only [← c30771, ← c30772, ← c30773] at e_481_15
  have hr := e_481_15
  linear_combination hr

theorem publicBatchWrapper86_f5883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 67) = a (.wire 20 43) * a (.virt 3689) := by
  have c30774 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30775 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30776 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_16
  simp only [← c30774, ← c30775, ← c30776] at e_481_16
  have hr := e_481_16
  linear_combination hr

theorem publicBatchWrapper86_f5884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 71) = a (.wire 20 43) * a (.virt 3690) := by
  have c30777 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30778 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30779 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_17
  simp only [← c30777, ← c30778, ← c30779] at e_481_17
  have hr := e_481_17
  linear_combination hr

theorem publicBatchWrapper86_f5885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 75) = a (.wire 20 43) * a (.virt 3691) := by
  have c30780 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30781 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30782 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_481_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_18
  simp only [← c30780, ← c30781, ← c30782] at e_481_18
  have hr := e_481_18
  linear_combination hr

theorem publicBatchWrapper86_f5886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 481 79) = a (.wire 20 43) * a (.virt 3692) := by
  have c30783 := (publicBatchWrapper86_copies961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30784 := (publicBatchWrapper86_copies962 a h).1
  have c30785 := (publicBatchWrapper86_copies962 a h).2.1
  have e_481_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row481 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_481_19
  simp only [← c30783, ← c30784, ← c30785] at e_481_19
  have hr := e_481_19
  linear_combination hr

theorem publicBatchWrapper86_f5887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 3) = a (.wire 20 43) * a (.virt 3693) := by
  have c30786 := (publicBatchWrapper86_copies962 a h).2.2.1
  have c30787 := (publicBatchWrapper86_copies962 a h).2.2.2.1
  have c30788 := (publicBatchWrapper86_copies962 a h).2.2.2.2.1
  have e_482_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_0
  simp only [← c30786, ← c30787, ← c30788] at e_482_0
  have hr := e_482_0
  linear_combination hr

theorem publicBatchWrapper86_f5888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 7) = a (.wire 20 43) * a (.virt 3694) := by
  have c30789 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.1
  have c30790 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.1
  have c30791 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.1
  have e_482_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_1
  simp only [← c30789, ← c30790, ← c30791] at e_482_1
  have hr := e_482_1
  linear_combination hr

theorem publicBatchWrapper86_f5889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 11) = a (.wire 20 43) * a (.virt 3695) := by
  have c30792 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.1
  have c30793 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.1
  have c30794 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_482_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_2
  simp only [← c30792, ← c30793, ← c30794] at e_482_2
  have hr := e_482_2
  linear_combination hr

theorem publicBatchWrapper86_f5890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 15) = a (.wire 20 43) * a (.virt 3696) := by
  have c30795 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30796 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30797 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_3
  simp only [← c30795, ← c30796, ← c30797] at e_482_3
  have hr := e_482_3
  linear_combination hr

theorem publicBatchWrapper86_f5891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 19) = a (.wire 20 43) * a (.virt 3697) := by
  have c30798 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30799 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30800 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_4
  simp only [← c30798, ← c30799, ← c30800] at e_482_4
  have hr := e_482_4
  linear_combination hr

theorem publicBatchWrapper86_f5892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 23) = a (.wire 20 43) * a (.virt 3698) := by
  have c30801 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30802 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30803 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_5
  simp only [← c30801, ← c30802, ← c30803] at e_482_5
  have hr := e_482_5
  linear_combination hr

theorem publicBatchWrapper86_f5893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 27) = a (.wire 20 43) * a (.virt 3699) := by
  have c30804 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30805 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30806 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_6
  simp only [← c30804, ← c30805, ← c30806] at e_482_6
  have hr := e_482_6
  linear_combination hr

theorem publicBatchWrapper86_f5894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 31) = a (.wire 20 43) * a (.virt 3700) := by
  have c30807 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30808 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30809 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_7
  simp only [← c30807, ← c30808, ← c30809] at e_482_7
  have hr := e_482_7
  linear_combination hr

theorem publicBatchWrapper86_f5895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 35) = a (.wire 20 43) * a (.virt 3701) := by
  have c30810 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30811 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30812 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_8
  simp only [← c30810, ← c30811, ← c30812] at e_482_8
  have hr := e_482_8
  linear_combination hr

theorem publicBatchWrapper86_f5896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 39) = a (.wire 20 43) * a (.virt 3702) := by
  have c30813 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30814 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30815 := (publicBatchWrapper86_copies962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_482_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_9
  simp only [← c30813, ← c30814, ← c30815] at e_482_9
  have hr := e_482_9
  linear_combination hr

theorem publicBatchWrapper86_f5897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 43) = a (.wire 20 43) * a (.virt 3703) := by
  have c30816 := (publicBatchWrapper86_copies963 a h).1
  have c30817 := (publicBatchWrapper86_copies963 a h).2.1
  have c30818 := (publicBatchWrapper86_copies963 a h).2.2.1
  have e_482_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_10
  simp only [← c30816, ← c30817, ← c30818] at e_482_10
  have hr := e_482_10
  linear_combination hr

theorem publicBatchWrapper86_f5898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 47) = a (.wire 20 43) * a (.virt 3704) := by
  have c30819 := (publicBatchWrapper86_copies963 a h).2.2.2.1
  have c30820 := (publicBatchWrapper86_copies963 a h).2.2.2.2.1
  have c30821 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.1
  have e_482_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_11
  simp only [← c30819, ← c30820, ← c30821] at e_482_11
  have hr := e_482_11
  linear_combination hr

theorem publicBatchWrapper86_f5899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 51) = a (.wire 20 43) * a (.virt 3705) := by
  have c30822 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.1
  have c30823 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.1
  have c30824 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.1
  have e_482_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_12
  simp only [← c30822, ← c30823, ← c30824] at e_482_12
  have hr := e_482_12
  linear_combination hr

theorem publicBatchWrapper86_f5900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 55) = a (.wire 20 43) * a (.virt 3706) := by
  have c30825 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.1
  have c30826 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30827 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_13
  simp only [← c30825, ← c30826, ← c30827] at e_482_13
  have hr := e_482_13
  linear_combination hr

theorem publicBatchWrapper86_f5901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 59) = a (.wire 20 43) * a (.virt 3707) := by
  have c30828 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30829 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30830 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_14
  simp only [← c30828, ← c30829, ← c30830] at e_482_14
  have hr := e_482_14
  linear_combination hr

theorem publicBatchWrapper86_f5902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 63) = a (.wire 20 43) * a (.virt 3708) := by
  have c30831 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30832 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30833 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_15
  simp only [← c30831, ← c30832, ← c30833] at e_482_15
  have hr := e_482_15
  linear_combination hr

theorem publicBatchWrapper86_f5903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 67) = a (.wire 20 43) * a (.virt 3709) := by
  have c30834 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30835 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30836 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_16
  simp only [← c30834, ← c30835, ← c30836] at e_482_16
  have hr := e_482_16
  linear_combination hr

theorem publicBatchWrapper86_f5904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 71) = a (.wire 20 43) * a (.virt 3710) := by
  have c30837 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30838 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30839 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_17
  simp only [← c30837, ← c30838, ← c30839] at e_482_17
  have hr := e_482_17
  linear_combination hr

theorem publicBatchWrapper86_f5905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 75) = a (.wire 20 43) * a (.virt 3711) := by
  have c30840 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30841 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30842 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_18
  simp only [← c30840, ← c30841, ← c30842] at e_482_18
  have hr := e_482_18
  linear_combination hr

theorem publicBatchWrapper86_f5906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 482 79) = a (.wire 20 43) * a (.virt 3712) := by
  have c30843 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30844 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30845 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_482_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row482 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_482_19
  simp only [← c30843, ← c30844, ← c30845] at e_482_19
  have hr := e_482_19
  linear_combination hr

theorem publicBatchWrapper86_f5907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 3) = a (.wire 20 43) * a (.virt 3713) := by
  have c30846 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30847 := (publicBatchWrapper86_copies963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30848 := (publicBatchWrapper86_copies964 a h).1
  have e_483_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_0
  simp only [← c30846, ← c30847, ← c30848] at e_483_0
  have hr := e_483_0
  linear_combination hr

theorem publicBatchWrapper86_f5908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 7) = a (.wire 20 43) * a (.virt 3714) := by
  have c30849 := (publicBatchWrapper86_copies964 a h).2.1
  have c30850 := (publicBatchWrapper86_copies964 a h).2.2.1
  have c30851 := (publicBatchWrapper86_copies964 a h).2.2.2.1
  have e_483_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_1
  simp only [← c30849, ← c30850, ← c30851] at e_483_1
  have hr := e_483_1
  linear_combination hr

theorem publicBatchWrapper86_f5909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 11) = a (.wire 20 43) * a (.virt 3715) := by
  have c30852 := (publicBatchWrapper86_copies964 a h).2.2.2.2.1
  have c30853 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.1
  have c30854 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.1
  have e_483_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_2
  simp only [← c30852, ← c30853, ← c30854] at e_483_2
  have hr := e_483_2
  linear_combination hr

theorem publicBatchWrapper86_f5910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 15) = a (.wire 20 43) * a (.virt 3716) := by
  have c30855 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.1
  have c30856 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.1
  have c30857 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.1
  have e_483_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_3
  simp only [← c30855, ← c30856, ← c30857] at e_483_3
  have hr := e_483_3
  linear_combination hr

theorem publicBatchWrapper86_f5911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 19) = a (.wire 20 43) * a (.virt 3717) := by
  have c30858 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30859 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30860 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_4
  simp only [← c30858, ← c30859, ← c30860] at e_483_4
  have hr := e_483_4
  linear_combination hr

theorem publicBatchWrapper86_f5912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 23) = a (.wire 20 43) * a (.virt 3718) := by
  have c30861 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30862 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30863 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_5
  simp only [← c30861, ← c30862, ← c30863] at e_483_5
  have hr := e_483_5
  linear_combination hr

theorem publicBatchWrapper86_f5913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 27) = a (.wire 20 43) * a (.virt 3719) := by
  have c30864 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30865 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30866 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_6
  simp only [← c30864, ← c30865, ← c30866] at e_483_6
  have hr := e_483_6
  linear_combination hr

theorem publicBatchWrapper86_f5914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 31) = a (.wire 20 43) * a (.virt 3720) := by
  have c30867 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30868 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30869 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_7
  simp only [← c30867, ← c30868, ← c30869] at e_483_7
  have hr := e_483_7
  linear_combination hr

theorem publicBatchWrapper86_f5915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 35) = a (.wire 20 43) * a (.virt 3721) := by
  have c30870 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30871 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30872 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_8
  simp only [← c30870, ← c30871, ← c30872] at e_483_8
  have hr := e_483_8
  linear_combination hr

theorem publicBatchWrapper86_f5916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 39) = a (.wire 20 43) * a (.virt 3722) := by
  have c30873 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30874 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30875 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_9
  simp only [← c30873, ← c30874, ← c30875] at e_483_9
  have hr := e_483_9
  linear_combination hr

theorem publicBatchWrapper86_f5917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 43) = a (.wire 20 43) * a (.virt 3723) := by
  have c30876 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30877 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30878 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_10
  simp only [← c30876, ← c30877, ← c30878] at e_483_10
  have hr := e_483_10
  linear_combination hr

theorem publicBatchWrapper86_f5918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 47) = a (.wire 20 43) * a (.virt 3724) := by
  have c30879 := (publicBatchWrapper86_copies964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30880 := (publicBatchWrapper86_copies965 a h).1
  have c30881 := (publicBatchWrapper86_copies965 a h).2.1
  have e_483_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_11
  simp only [← c30879, ← c30880, ← c30881] at e_483_11
  have hr := e_483_11
  linear_combination hr

theorem publicBatchWrapper86_f5919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 51) = a (.wire 20 43) * a (.virt 3725) := by
  have c30882 := (publicBatchWrapper86_copies965 a h).2.2.1
  have c30883 := (publicBatchWrapper86_copies965 a h).2.2.2.1
  have c30884 := (publicBatchWrapper86_copies965 a h).2.2.2.2.1
  have e_483_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_12
  simp only [← c30882, ← c30883, ← c30884] at e_483_12
  have hr := e_483_12
  linear_combination hr

theorem publicBatchWrapper86_f5920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 55) = a (.wire 20 43) * a (.virt 3726) := by
  have c30885 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.1
  have c30886 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.1
  have c30887 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.1
  have e_483_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_13
  simp only [← c30885, ← c30886, ← c30887] at e_483_13
  have hr := e_483_13
  linear_combination hr

theorem publicBatchWrapper86_f5921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 59) = a (.wire 20 43) * a (.virt 3727) := by
  have c30888 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.1
  have c30889 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.1
  have c30890 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_483_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_14
  simp only [← c30888, ← c30889, ← c30890] at e_483_14
  have hr := e_483_14
  linear_combination hr

theorem publicBatchWrapper86_f5922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 63) = a (.wire 20 43) * a (.virt 3728) := by
  have c30891 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30892 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30893 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_15
  simp only [← c30891, ← c30892, ← c30893] at e_483_15
  have hr := e_483_15
  linear_combination hr

theorem publicBatchWrapper86_f5923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 67) = a (.wire 20 43) * a (.virt 3729) := by
  have c30894 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30895 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30896 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_16
  simp only [← c30894, ← c30895, ← c30896] at e_483_16
  have hr := e_483_16
  linear_combination hr

theorem publicBatchWrapper86_f5924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 71) = a (.wire 20 43) * a (.virt 3730) := by
  have c30897 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30898 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30899 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_17
  simp only [← c30897, ← c30898, ← c30899] at e_483_17
  have hr := e_483_17
  linear_combination hr

theorem publicBatchWrapper86_f5925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 75) = a (.wire 20 43) * a (.virt 3731) := by
  have c30900 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30901 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30902 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_18
  simp only [← c30900, ← c30901, ← c30902] at e_483_18
  have hr := e_483_18
  linear_combination hr

theorem publicBatchWrapper86_f5926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 483 79) = a (.wire 20 43) * a (.virt 3732) := by
  have c30903 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30904 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30905 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_483_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row483 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_483_19
  simp only [← c30903, ← c30904, ← c30905] at e_483_19
  have hr := e_483_19
  linear_combination hr

theorem publicBatchWrapper86_f5927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 3) = a (.wire 20 43) * a (.virt 3733) := by
  have c30906 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30907 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30908 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_0
  simp only [← c30906, ← c30907, ← c30908] at e_484_0
  have hr := e_484_0
  linear_combination hr

theorem publicBatchWrapper86_f5928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 7) = a (.wire 20 43) * a (.virt 3734) := by
  have c30909 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30910 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30911 := (publicBatchWrapper86_copies965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_484_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_1
  simp only [← c30909, ← c30910, ← c30911] at e_484_1
  have hr := e_484_1
  linear_combination hr

theorem publicBatchWrapper86_f5929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 11) = a (.wire 20 43) * a (.virt 3735) := by
  have c30912 := (publicBatchWrapper86_copies966 a h).1
  have c30913 := (publicBatchWrapper86_copies966 a h).2.1
  have c30914 := (publicBatchWrapper86_copies966 a h).2.2.1
  have e_484_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_2
  simp only [← c30912, ← c30913, ← c30914] at e_484_2
  have hr := e_484_2
  linear_combination hr

theorem publicBatchWrapper86_f5930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 15) = a (.wire 20 43) * a (.virt 3736) := by
  have c30915 := (publicBatchWrapper86_copies966 a h).2.2.2.1
  have c30916 := (publicBatchWrapper86_copies966 a h).2.2.2.2.1
  have c30917 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.1
  have e_484_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_3
  simp only [← c30915, ← c30916, ← c30917] at e_484_3
  have hr := e_484_3
  linear_combination hr

theorem publicBatchWrapper86_f5931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 19) = a (.wire 20 43) * a (.virt 3737) := by
  have c30918 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.1
  have c30919 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.1
  have c30920 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.1
  have e_484_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_4
  simp only [← c30918, ← c30919, ← c30920] at e_484_4
  have hr := e_484_4
  linear_combination hr

theorem publicBatchWrapper86_f5932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 23) = a (.wire 20 43) * a (.virt 3738) := by
  have c30921 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.1
  have c30922 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30923 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_5
  simp only [← c30921, ← c30922, ← c30923] at e_484_5
  have hr := e_484_5
  linear_combination hr

theorem publicBatchWrapper86_f5933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 27) = a (.wire 20 43) * a (.virt 3739) := by
  have c30924 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30925 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30926 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_6
  simp only [← c30924, ← c30925, ← c30926] at e_484_6
  have hr := e_484_6
  linear_combination hr

theorem publicBatchWrapper86_f5934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 31) = a (.wire 20 43) * a (.virt 3740) := by
  have c30927 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30928 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30929 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_7
  simp only [← c30927, ← c30928, ← c30929] at e_484_7
  have hr := e_484_7
  linear_combination hr

theorem publicBatchWrapper86_f5935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 35) = a (.wire 20 43) * a (.virt 3741) := by
  have c30930 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30931 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30932 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_8
  simp only [← c30930, ← c30931, ← c30932] at e_484_8
  have hr := e_484_8
  linear_combination hr

theorem publicBatchWrapper86_f5936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 39) = a (.wire 20 43) * a (.virt 3742) := by
  have c30933 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30934 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30935 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_9
  simp only [← c30933, ← c30934, ← c30935] at e_484_9
  have hr := e_484_9
  linear_combination hr

theorem publicBatchWrapper86_f5937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 43) = a (.wire 20 43) * a (.virt 3743) := by
  have c30936 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30937 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30938 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_10
  simp only [← c30936, ← c30937, ← c30938] at e_484_10
  have hr := e_484_10
  linear_combination hr

theorem publicBatchWrapper86_f5938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 47) = a (.wire 20 43) * a (.virt 3744) := by
  have c30939 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30940 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30941 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_11
  simp only [← c30939, ← c30940, ← c30941] at e_484_11
  have hr := e_484_11
  linear_combination hr

theorem publicBatchWrapper86_f5939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 51) = a (.wire 20 43) * a (.virt 3745) := by
  have c30942 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30943 := (publicBatchWrapper86_copies966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30944 := (publicBatchWrapper86_copies967 a h).1
  have e_484_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_12
  simp only [← c30942, ← c30943, ← c30944] at e_484_12
  have hr := e_484_12
  linear_combination hr

theorem publicBatchWrapper86_f5940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 55) = a (.wire 20 43) * a (.virt 3746) := by
  have c30945 := (publicBatchWrapper86_copies967 a h).2.1
  have c30946 := (publicBatchWrapper86_copies967 a h).2.2.1
  have c30947 := (publicBatchWrapper86_copies967 a h).2.2.2.1
  have e_484_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_13
  simp only [← c30945, ← c30946, ← c30947] at e_484_13
  have hr := e_484_13
  linear_combination hr

theorem publicBatchWrapper86_f5941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 59) = a (.wire 20 43) * a (.virt 3747) := by
  have c30948 := (publicBatchWrapper86_copies967 a h).2.2.2.2.1
  have c30949 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.1
  have c30950 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.1
  have e_484_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_14
  simp only [← c30948, ← c30949, ← c30950] at e_484_14
  have hr := e_484_14
  linear_combination hr

theorem publicBatchWrapper86_f5942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 63) = a (.wire 20 43) * a (.virt 3748) := by
  have c30951 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.1
  have c30952 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.1
  have c30953 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.1
  have e_484_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_15
  simp only [← c30951, ← c30952, ← c30953] at e_484_15
  have hr := e_484_15
  linear_combination hr

theorem publicBatchWrapper86_f5943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 67) = a (.wire 20 43) * a (.virt 3749) := by
  have c30954 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.1
  have c30955 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30956 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_16
  simp only [← c30954, ← c30955, ← c30956] at e_484_16
  have hr := e_484_16
  linear_combination hr

theorem publicBatchWrapper86_f5944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 71) = a (.wire 20 43) * a (.virt 3750) := by
  have c30957 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30958 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30959 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_17
  simp only [← c30957, ← c30958, ← c30959] at e_484_17
  have hr := e_484_17
  linear_combination hr

theorem publicBatchWrapper86_f5945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 75) = a (.wire 20 43) * a (.virt 3751) := by
  have c30960 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30961 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30962 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_18
  simp only [← c30960, ← c30961, ← c30962] at e_484_18
  have hr := e_484_18
  linear_combination hr

theorem publicBatchWrapper86_f5946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 484 79) = a (.wire 20 43) * a (.virt 3752) := by
  have c30963 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30964 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30965 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_484_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row484 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_484_19
  simp only [← c30963, ← c30964, ← c30965] at e_484_19
  have hr := e_484_19
  linear_combination hr

theorem publicBatchWrapper86_f5947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 3) = a (.wire 20 43) * a (.virt 3753) := by
  have c30966 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30967 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30968 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_0
  simp only [← c30966, ← c30967, ← c30968] at e_485_0
  have hr := e_485_0
  linear_combination hr

theorem publicBatchWrapper86_f5948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 7) = a (.wire 20 43) * a (.virt 3754) := by
  have c30969 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30970 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30971 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_1
  simp only [← c30969, ← c30970, ← c30971] at e_485_1
  have hr := e_485_1
  linear_combination hr

theorem publicBatchWrapper86_f5949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 11) = a (.wire 20 43) * a (.virt 3755) := by
  have c30972 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30973 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30974 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_2
  simp only [← c30972, ← c30973, ← c30974] at e_485_2
  have hr := e_485_2
  linear_combination hr

theorem publicBatchWrapper86_f5950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 15) = a (.wire 20 43) * a (.virt 3756) := by
  have c30975 := (publicBatchWrapper86_copies967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c30976 := (publicBatchWrapper86_copies968 a h).1
  have c30977 := (publicBatchWrapper86_copies968 a h).2.1
  have e_485_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_3
  simp only [← c30975, ← c30976, ← c30977] at e_485_3
  have hr := e_485_3
  linear_combination hr

theorem publicBatchWrapper86_f5951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 19) = a (.wire 20 43) * a (.virt 3757) := by
  have c30978 := (publicBatchWrapper86_copies968 a h).2.2.1
  have c30979 := (publicBatchWrapper86_copies968 a h).2.2.2.1
  have c30980 := (publicBatchWrapper86_copies968 a h).2.2.2.2.1
  have e_485_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_4
  simp only [← c30978, ← c30979, ← c30980] at e_485_4
  have hr := e_485_4
  linear_combination hr

theorem publicBatchWrapper86_f5952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 23) = a (.wire 20 43) * a (.virt 3758) := by
  have c30981 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.1
  have c30982 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.1
  have c30983 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.1
  have e_485_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_5
  simp only [← c30981, ← c30982, ← c30983] at e_485_5
  have hr := e_485_5
  linear_combination hr

theorem publicBatchWrapper86_f5953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 27) = a (.wire 20 43) * a (.virt 3759) := by
  have c30984 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.1
  have c30985 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.1
  have c30986 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_485_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_6
  simp only [← c30984, ← c30985, ← c30986] at e_485_6
  have hr := e_485_6
  linear_combination hr

theorem publicBatchWrapper86_f5954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 31) = a (.wire 20 43) * a (.virt 3760) := by
  have c30987 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c30988 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30989 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_7
  simp only [← c30987, ← c30988, ← c30989] at e_485_7
  have hr := e_485_7
  linear_combination hr

theorem publicBatchWrapper86_f5955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 35) = a (.wire 20 43) * a (.virt 3761) := by
  have c30990 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30991 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30992 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_8
  simp only [← c30990, ← c30991, ← c30992] at e_485_8
  have hr := e_485_8
  linear_combination hr

theorem publicBatchWrapper86_f5956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 39) = a (.wire 20 43) * a (.virt 3762) := by
  have c30993 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30994 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30995 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_9
  simp only [← c30993, ← c30994, ← c30995] at e_485_9
  have hr := e_485_9
  linear_combination hr

theorem publicBatchWrapper86_f5957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 43) = a (.wire 20 43) * a (.virt 3763) := by
  have c30996 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30997 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c30998 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_10
  simp only [← c30996, ← c30997, ← c30998] at e_485_10
  have hr := e_485_10
  linear_combination hr

theorem publicBatchWrapper86_f5958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 47) = a (.wire 20 43) * a (.virt 3764) := by
  have c30999 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31000 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31001 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_11
  simp only [← c30999, ← c31000, ← c31001] at e_485_11
  have hr := e_485_11
  linear_combination hr

theorem publicBatchWrapper86_f5959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 51) = a (.wire 20 43) * a (.virt 3765) := by
  have c31002 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31003 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31004 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_12
  simp only [← c31002, ← c31003, ← c31004] at e_485_12
  have hr := e_485_12
  linear_combination hr

theorem publicBatchWrapper86_f5960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 55) = a (.wire 20 43) * a (.virt 3766) := by
  have c31005 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31006 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31007 := (publicBatchWrapper86_copies968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_485_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_13
  simp only [← c31005, ← c31006, ← c31007] at e_485_13
  have hr := e_485_13
  linear_combination hr

theorem publicBatchWrapper86_f5961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 59) = a (.wire 20 43) * a (.virt 3767) := by
  have c31008 := (publicBatchWrapper86_copies969 a h).1
  have c31009 := (publicBatchWrapper86_copies969 a h).2.1
  have c31010 := (publicBatchWrapper86_copies969 a h).2.2.1
  have e_485_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_14
  simp only [← c31008, ← c31009, ← c31010] at e_485_14
  have hr := e_485_14
  linear_combination hr

theorem publicBatchWrapper86_f5962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 63) = a (.wire 20 43) * a (.virt 3768) := by
  have c31011 := (publicBatchWrapper86_copies969 a h).2.2.2.1
  have c31012 := (publicBatchWrapper86_copies969 a h).2.2.2.2.1
  have c31013 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.1
  have e_485_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_15
  simp only [← c31011, ← c31012, ← c31013] at e_485_15
  have hr := e_485_15
  linear_combination hr

theorem publicBatchWrapper86_f5963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 67) = a (.wire 20 43) * a (.virt 3769) := by
  have c31014 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.1
  have c31015 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.1
  have c31016 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.1
  have e_485_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_16
  simp only [← c31014, ← c31015, ← c31016] at e_485_16
  have hr := e_485_16
  linear_combination hr

theorem publicBatchWrapper86_f5964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 71) = a (.wire 20 79) * a (.virt 3810) := by
  have c31017 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.1
  have c31018 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31019 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_17
  simp only [← c31017, ← c31018, ← c31019] at e_485_17
  have hr := e_485_17
  linear_combination hr

theorem publicBatchWrapper86_f5965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 75) = a (.wire 20 79) * a (.virt 3811) := by
  have c31020 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31021 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31022 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_18
  simp only [← c31020, ← c31021, ← c31022] at e_485_18
  have hr := e_485_18
  linear_combination hr

theorem publicBatchWrapper86_f5966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 485 79) = a (.wire 20 79) * a (.virt 3812) := by
  have c31023 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31024 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31025 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_485_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row485 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_485_19
  simp only [← c31023, ← c31024, ← c31025] at e_485_19
  have hr := e_485_19
  linear_combination hr

theorem publicBatchWrapper86_f5967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 3) = a (.wire 20 79) * a (.virt 3813) := by
  have c31026 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31027 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31028 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_0
  simp only [← c31026, ← c31027, ← c31028] at e_486_0
  have hr := e_486_0
  linear_combination hr

theorem publicBatchWrapper86_f5968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 7) = a (.wire 20 79) * a (.virt 3814) := by
  have c31029 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31030 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31031 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_1
  simp only [← c31029, ← c31030, ← c31031] at e_486_1
  have hr := e_486_1
  linear_combination hr

theorem publicBatchWrapper86_f5969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 11) = a (.wire 20 79) * a (.virt 3815) := by
  have c31032 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31033 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31034 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_2
  simp only [← c31032, ← c31033, ← c31034] at e_486_2
  have hr := e_486_2
  linear_combination hr

theorem publicBatchWrapper86_f5970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 15) = a (.wire 20 79) * a (.virt 3816) := by
  have c31035 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31036 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31037 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_3
  simp only [← c31035, ← c31036, ← c31037] at e_486_3
  have hr := e_486_3
  linear_combination hr

theorem publicBatchWrapper86_f5971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 19) = a (.wire 20 79) * a (.virt 3817) := by
  have c31038 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31039 := (publicBatchWrapper86_copies969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31040 := (publicBatchWrapper86_copies970 a h).1
  have e_486_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_4
  simp only [← c31038, ← c31039, ← c31040] at e_486_4
  have hr := e_486_4
  linear_combination hr

theorem publicBatchWrapper86_f5972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 23) = a (.wire 20 79) * a (.virt 3818) := by
  have c31041 := (publicBatchWrapper86_copies970 a h).2.1
  have c31042 := (publicBatchWrapper86_copies970 a h).2.2.1
  have c31043 := (publicBatchWrapper86_copies970 a h).2.2.2.1
  have e_486_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_5
  simp only [← c31041, ← c31042, ← c31043] at e_486_5
  have hr := e_486_5
  linear_combination hr

theorem publicBatchWrapper86_f5973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 27) = a (.wire 20 79) * a (.virt 3819) := by
  have c31044 := (publicBatchWrapper86_copies970 a h).2.2.2.2.1
  have c31045 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.1
  have c31046 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.1
  have e_486_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_6
  simp only [← c31044, ← c31045, ← c31046] at e_486_6
  have hr := e_486_6
  linear_combination hr

theorem publicBatchWrapper86_f5974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 31) = a (.wire 20 79) * a (.virt 3820) := by
  have c31047 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.1
  have c31048 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.1
  have c31049 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.1
  have e_486_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_7
  simp only [← c31047, ← c31048, ← c31049] at e_486_7
  have hr := e_486_7
  linear_combination hr

theorem publicBatchWrapper86_f5975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 35) = a (.wire 20 79) * a (.virt 3821) := by
  have c31050 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31051 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31052 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_8
  simp only [← c31050, ← c31051, ← c31052] at e_486_8
  have hr := e_486_8
  linear_combination hr

theorem publicBatchWrapper86_f5976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 39) = a (.wire 20 79) * a (.virt 3822) := by
  have c31053 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31054 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31055 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_9
  simp only [← c31053, ← c31054, ← c31055] at e_486_9
  have hr := e_486_9
  linear_combination hr

theorem publicBatchWrapper86_f5977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 43) = a (.wire 20 79) * a (.virt 3823) := by
  have c31056 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31057 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31058 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_10
  simp only [← c31056, ← c31057, ← c31058] at e_486_10
  have hr := e_486_10
  linear_combination hr

theorem publicBatchWrapper86_f5978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 47) = a (.wire 20 79) * a (.virt 3824) := by
  have c31059 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31060 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31061 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_11
  simp only [← c31059, ← c31060, ← c31061] at e_486_11
  have hr := e_486_11
  linear_combination hr

theorem publicBatchWrapper86_f5979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 51) = a (.wire 20 79) * a (.virt 3825) := by
  have c31062 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31063 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31064 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_12
  simp only [← c31062, ← c31063, ← c31064] at e_486_12
  have hr := e_486_12
  linear_combination hr

theorem publicBatchWrapper86_f5980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 55) = a (.wire 20 79) * a (.virt 3826) := by
  have c31065 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31066 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31067 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_13
  simp only [← c31065, ← c31066, ← c31067] at e_486_13
  have hr := e_486_13
  linear_combination hr

theorem publicBatchWrapper86_f5981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 59) = a (.wire 20 79) * a (.virt 3827) := by
  have c31068 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31069 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31070 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_14
  simp only [← c31068, ← c31069, ← c31070] at e_486_14
  have hr := e_486_14
  linear_combination hr

theorem publicBatchWrapper86_f5982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 63) = a (.wire 20 79) * a (.virt 3828) := by
  have c31071 := (publicBatchWrapper86_copies970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31072 := (publicBatchWrapper86_copies971 a h).1
  have c31073 := (publicBatchWrapper86_copies971 a h).2.1
  have e_486_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_15
  simp only [← c31071, ← c31072, ← c31073] at e_486_15
  have hr := e_486_15
  linear_combination hr

theorem publicBatchWrapper86_f5983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 67) = a (.wire 20 79) * a (.virt 3829) := by
  have c31074 := (publicBatchWrapper86_copies971 a h).2.2.1
  have c31075 := (publicBatchWrapper86_copies971 a h).2.2.2.1
  have c31076 := (publicBatchWrapper86_copies971 a h).2.2.2.2.1
  have e_486_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_16
  simp only [← c31074, ← c31075, ← c31076] at e_486_16
  have hr := e_486_16
  linear_combination hr

theorem publicBatchWrapper86_f5984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 71) = a (.wire 20 79) * a (.virt 3830) := by
  have c31077 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.1
  have c31078 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.1
  have c31079 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.1
  have e_486_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_17
  simp only [← c31077, ← c31078, ← c31079] at e_486_17
  have hr := e_486_17
  linear_combination hr

theorem publicBatchWrapper86_f5985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 75) = a (.wire 20 79) * a (.virt 3831) := by
  have c31080 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.1
  have c31081 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.1
  have c31082 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_486_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_18
  simp only [← c31080, ← c31081, ← c31082] at e_486_18
  have hr := e_486_18
  linear_combination hr

theorem publicBatchWrapper86_f5986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 486 79) = a (.wire 20 79) * a (.virt 3832) := by
  have c31083 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31084 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31085 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_486_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row486 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_486_19
  simp only [← c31083, ← c31084, ← c31085] at e_486_19
  have hr := e_486_19
  linear_combination hr

theorem publicBatchWrapper86_f5987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 3) = a (.wire 20 79) * a (.virt 3833) := by
  have c31086 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31087 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31088 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_0
  simp only [← c31086, ← c31087, ← c31088] at e_487_0
  have hr := e_487_0
  linear_combination hr

theorem publicBatchWrapper86_f5988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 7) = a (.wire 20 79) * a (.virt 3834) := by
  have c31089 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31090 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31091 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_1
  simp only [← c31089, ← c31090, ← c31091] at e_487_1
  have hr := e_487_1
  linear_combination hr

theorem publicBatchWrapper86_f5989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 11) = a (.wire 20 79) * a (.virt 3835) := by
  have c31092 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31093 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31094 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_2
  simp only [← c31092, ← c31093, ← c31094] at e_487_2
  have hr := e_487_2
  linear_combination hr

theorem publicBatchWrapper86_f5990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 15) = a (.wire 20 79) * a (.virt 3836) := by
  have c31095 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31096 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31097 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_3
  simp only [← c31095, ← c31096, ← c31097] at e_487_3
  have hr := e_487_3
  linear_combination hr

theorem publicBatchWrapper86_f5991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 19) = a (.wire 20 79) * a (.virt 3837) := by
  have c31098 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31099 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31100 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_4
  simp only [← c31098, ← c31099, ← c31100] at e_487_4
  have hr := e_487_4
  linear_combination hr

theorem publicBatchWrapper86_f5992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 23) = a (.wire 20 79) * a (.virt 3838) := by
  have c31101 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31102 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31103 := (publicBatchWrapper86_copies971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_487_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_5
  simp only [← c31101, ← c31102, ← c31103] at e_487_5
  have hr := e_487_5
  linear_combination hr

theorem publicBatchWrapper86_f5993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 27) = a (.wire 20 79) * a (.virt 3839) := by
  have c31104 := (publicBatchWrapper86_copies972 a h).1
  have c31105 := (publicBatchWrapper86_copies972 a h).2.1
  have c31106 := (publicBatchWrapper86_copies972 a h).2.2.1
  have e_487_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_6
  simp only [← c31104, ← c31105, ← c31106] at e_487_6
  have hr := e_487_6
  linear_combination hr

theorem publicBatchWrapper86_f5994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 31) = a (.wire 20 79) * a (.virt 3840) := by
  have c31107 := (publicBatchWrapper86_copies972 a h).2.2.2.1
  have c31108 := (publicBatchWrapper86_copies972 a h).2.2.2.2.1
  have c31109 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.1
  have e_487_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_7
  simp only [← c31107, ← c31108, ← c31109] at e_487_7
  have hr := e_487_7
  linear_combination hr

theorem publicBatchWrapper86_f5995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 35) = a (.wire 20 79) * a (.virt 3841) := by
  have c31110 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.1
  have c31111 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.1
  have c31112 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.1
  have e_487_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_8
  simp only [← c31110, ← c31111, ← c31112] at e_487_8
  have hr := e_487_8
  linear_combination hr

theorem publicBatchWrapper86_f5996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 39) = a (.wire 20 79) * a (.virt 3842) := by
  have c31113 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.1
  have c31114 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31115 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_9
  simp only [← c31113, ← c31114, ← c31115] at e_487_9
  have hr := e_487_9
  linear_combination hr

theorem publicBatchWrapper86_f5997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 43) = a (.wire 20 79) * a (.virt 3843) := by
  have c31116 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31117 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31118 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_10
  simp only [← c31116, ← c31117, ← c31118] at e_487_10
  have hr := e_487_10
  linear_combination hr

theorem publicBatchWrapper86_f5998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 47) = a (.wire 20 79) * a (.virt 3844) := by
  have c31119 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31120 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31121 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_11
  simp only [← c31119, ← c31120, ← c31121] at e_487_11
  have hr := e_487_11
  linear_combination hr

theorem publicBatchWrapper86_f5999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 51) = a (.wire 20 79) * a (.virt 3845) := by
  have c31122 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31123 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31124 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_12
  simp only [← c31122, ← c31123, ← c31124] at e_487_12
  have hr := e_487_12
  linear_combination hr

theorem publicBatchWrapper86_f6000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 55) = a (.wire 20 79) * a (.virt 3846) := by
  have c31125 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31126 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31127 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_13
  simp only [← c31125, ← c31126, ← c31127] at e_487_13
  have hr := e_487_13
  linear_combination hr

theorem publicBatchWrapper86_f6001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 59) = a (.wire 20 79) * a (.virt 3847) := by
  have c31128 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31129 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31130 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_14
  simp only [← c31128, ← c31129, ← c31130] at e_487_14
  have hr := e_487_14
  linear_combination hr

theorem publicBatchWrapper86_f6002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 63) = a (.wire 20 79) * a (.virt 3848) := by
  have c31131 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31132 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31133 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_487_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_15
  simp only [← c31131, ← c31132, ← c31133] at e_487_15
  have hr := e_487_15
  linear_combination hr

theorem publicBatchWrapper86_f6003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 67) = a (.wire 20 79) * a (.virt 3849) := by
  have c31134 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31135 := (publicBatchWrapper86_copies972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31136 := (publicBatchWrapper86_copies973 a h).1
  have e_487_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_16
  simp only [← c31134, ← c31135, ← c31136] at e_487_16
  have hr := e_487_16
  linear_combination hr

theorem publicBatchWrapper86_f6004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 71) = a (.wire 20 79) * a (.virt 3850) := by
  have c31137 := (publicBatchWrapper86_copies973 a h).2.1
  have c31138 := (publicBatchWrapper86_copies973 a h).2.2.1
  have c31139 := (publicBatchWrapper86_copies973 a h).2.2.2.1
  have e_487_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_17
  simp only [← c31137, ← c31138, ← c31139] at e_487_17
  have hr := e_487_17
  linear_combination hr

theorem publicBatchWrapper86_f6005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 75) = a (.wire 20 79) * a (.virt 3851) := by
  have c31140 := (publicBatchWrapper86_copies973 a h).2.2.2.2.1
  have c31141 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.1
  have c31142 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.1
  have e_487_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_18
  simp only [← c31140, ← c31141, ← c31142] at e_487_18
  have hr := e_487_18
  linear_combination hr

theorem publicBatchWrapper86_f6006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 487 79) = a (.wire 20 79) * a (.virt 3852) := by
  have c31143 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.1
  have c31144 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.1
  have c31145 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.1
  have e_487_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row487 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_487_19
  simp only [← c31143, ← c31144, ← c31145] at e_487_19
  have hr := e_487_19
  linear_combination hr

theorem publicBatchWrapper86_f6007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 3) = a (.wire 20 79) * a (.virt 3853) := by
  have c31146 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31147 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31148 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_0
  simp only [← c31146, ← c31147, ← c31148] at e_488_0
  have hr := e_488_0
  linear_combination hr

theorem publicBatchWrapper86_f6008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 7) = a (.wire 20 79) * a (.virt 3854) := by
  have c31149 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31150 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31151 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_1
  simp only [← c31149, ← c31150, ← c31151] at e_488_1
  have hr := e_488_1
  linear_combination hr

theorem publicBatchWrapper86_f6009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 11) = a (.wire 20 79) * a (.virt 3855) := by
  have c31152 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31153 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31154 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_2
  simp only [← c31152, ← c31153, ← c31154] at e_488_2
  have hr := e_488_2
  linear_combination hr

theorem publicBatchWrapper86_f6010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 15) = a (.wire 20 79) * a (.virt 3856) := by
  have c31155 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31156 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31157 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_3
  simp only [← c31155, ← c31156, ← c31157] at e_488_3
  have hr := e_488_3
  linear_combination hr

theorem publicBatchWrapper86_f6011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 19) = a (.wire 20 79) * a (.virt 3857) := by
  have c31158 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31159 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31160 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_4
  simp only [← c31158, ← c31159, ← c31160] at e_488_4
  have hr := e_488_4
  linear_combination hr

theorem publicBatchWrapper86_f6012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 23) = a (.wire 20 79) * a (.virt 3858) := by
  have c31161 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31162 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31163 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_5
  simp only [← c31161, ← c31162, ← c31163] at e_488_5
  have hr := e_488_5
  linear_combination hr

theorem publicBatchWrapper86_f6013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 27) = a (.wire 20 79) * a (.virt 3859) := by
  have c31164 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31165 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31166 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_6
  simp only [← c31164, ← c31165, ← c31166] at e_488_6
  have hr := e_488_6
  linear_combination hr

theorem publicBatchWrapper86_f6014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 31) = a (.wire 20 79) * a (.virt 3860) := by
  have c31167 := (publicBatchWrapper86_copies973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31168 := (publicBatchWrapper86_copies974 a h).1
  have c31169 := (publicBatchWrapper86_copies974 a h).2.1
  have e_488_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_7
  simp only [← c31167, ← c31168, ← c31169] at e_488_7
  have hr := e_488_7
  linear_combination hr

theorem publicBatchWrapper86_f6015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 35) = a (.wire 20 79) * a (.virt 3861) := by
  have c31170 := (publicBatchWrapper86_copies974 a h).2.2.1
  have c31171 := (publicBatchWrapper86_copies974 a h).2.2.2.1
  have c31172 := (publicBatchWrapper86_copies974 a h).2.2.2.2.1
  have e_488_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_8
  simp only [← c31170, ← c31171, ← c31172] at e_488_8
  have hr := e_488_8
  linear_combination hr

theorem publicBatchWrapper86_f6016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 39) = a (.wire 20 79) * a (.virt 3862) := by
  have c31173 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.1
  have c31174 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.1
  have c31175 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.1
  have e_488_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_9
  simp only [← c31173, ← c31174, ← c31175] at e_488_9
  have hr := e_488_9
  linear_combination hr

theorem publicBatchWrapper86_f6017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 43) = a (.wire 20 79) * a (.virt 3863) := by
  have c31176 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.1
  have c31177 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.1
  have c31178 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_488_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_10
  simp only [← c31176, ← c31177, ← c31178] at e_488_10
  have hr := e_488_10
  linear_combination hr

theorem publicBatchWrapper86_f6018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 47) = a (.wire 20 79) * a (.virt 3864) := by
  have c31179 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31180 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31181 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_11
  simp only [← c31179, ← c31180, ← c31181] at e_488_11
  have hr := e_488_11
  linear_combination hr

theorem publicBatchWrapper86_f6019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 51) = a (.wire 20 79) * a (.virt 3865) := by
  have c31182 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31183 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31184 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_12
  simp only [← c31182, ← c31183, ← c31184] at e_488_12
  have hr := e_488_12
  linear_combination hr

theorem publicBatchWrapper86_f6020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 55) = a (.wire 20 79) * a (.virt 3866) := by
  have c31185 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31186 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31187 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_13
  simp only [← c31185, ← c31186, ← c31187] at e_488_13
  have hr := e_488_13
  linear_combination hr

theorem publicBatchWrapper86_f6021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 59) = a (.wire 20 79) * a (.virt 3867) := by
  have c31188 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31189 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31190 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_14
  simp only [← c31188, ← c31189, ← c31190] at e_488_14
  have hr := e_488_14
  linear_combination hr

theorem publicBatchWrapper86_f6022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 63) = a (.wire 20 79) * a (.virt 3868) := by
  have c31191 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31192 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31193 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_15
  simp only [← c31191, ← c31192, ← c31193] at e_488_15
  have hr := e_488_15
  linear_combination hr

theorem publicBatchWrapper86_f6023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 67) = a (.wire 20 79) * a (.virt 3869) := by
  have c31194 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31195 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31196 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_488_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_16
  simp only [← c31194, ← c31195, ← c31196] at e_488_16
  have hr := e_488_16
  linear_combination hr

theorem publicBatchWrapper86_f6024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 71) = a (.wire 20 79) * a (.virt 3870) := by
  have c31197 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31198 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31199 := (publicBatchWrapper86_copies974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_488_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_17
  simp only [← c31197, ← c31198, ← c31199] at e_488_17
  have hr := e_488_17
  linear_combination hr

theorem publicBatchWrapper86_f6025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 75) = a (.wire 20 79) * a (.virt 3871) := by
  have c31200 := (publicBatchWrapper86_copies975 a h).1
  have c31201 := (publicBatchWrapper86_copies975 a h).2.1
  have c31202 := (publicBatchWrapper86_copies975 a h).2.2.1
  have e_488_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_18
  simp only [← c31200, ← c31201, ← c31202] at e_488_18
  have hr := e_488_18
  linear_combination hr

theorem publicBatchWrapper86_f6026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 488 79) = a (.wire 20 79) * a (.virt 3872) := by
  have c31203 := (publicBatchWrapper86_copies975 a h).2.2.2.1
  have c31204 := (publicBatchWrapper86_copies975 a h).2.2.2.2.1
  have c31205 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.1
  have e_488_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row488 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_488_19
  simp only [← c31203, ← c31204, ← c31205] at e_488_19
  have hr := e_488_19
  linear_combination hr

theorem publicBatchWrapper86_f6027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 3) = a (.wire 20 79) * a (.virt 3873) := by
  have c31206 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.1
  have c31207 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.1
  have c31208 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.1
  have e_489_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_0
  simp only [← c31206, ← c31207, ← c31208] at e_489_0
  have hr := e_489_0
  linear_combination hr

theorem publicBatchWrapper86_f6028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 7) = a (.wire 20 79) * a (.virt 3874) := by
  have c31209 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.1
  have c31210 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31211 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_1
  simp only [← c31209, ← c31210, ← c31211] at e_489_1
  have hr := e_489_1
  linear_combination hr

theorem publicBatchWrapper86_f6029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 11) = a (.wire 20 79) * a (.virt 3875) := by
  have c31212 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31213 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31214 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_2
  simp only [← c31212, ← c31213, ← c31214] at e_489_2
  have hr := e_489_2
  linear_combination hr

theorem publicBatchWrapper86_f6030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 15) = a (.wire 20 79) * a (.virt 3876) := by
  have c31215 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31216 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31217 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_3
  simp only [← c31215, ← c31216, ← c31217] at e_489_3
  have hr := e_489_3
  linear_combination hr

theorem publicBatchWrapper86_f6031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 19) = a (.wire 20 79) * a (.virt 3877) := by
  have c31218 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31219 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31220 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_4
  simp only [← c31218, ← c31219, ← c31220] at e_489_4
  have hr := e_489_4
  linear_combination hr

theorem publicBatchWrapper86_f6032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 23) = a (.wire 20 79) * a (.virt 3878) := by
  have c31221 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31222 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31223 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_5
  simp only [← c31221, ← c31222, ← c31223] at e_489_5
  have hr := e_489_5
  linear_combination hr

theorem publicBatchWrapper86_f6033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 27) = a (.wire 20 79) * a (.virt 3879) := by
  have c31224 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31225 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31226 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_6
  simp only [← c31224, ← c31225, ← c31226] at e_489_6
  have hr := e_489_6
  linear_combination hr

theorem publicBatchWrapper86_f6034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 31) = a (.wire 20 79) * a (.virt 3880) := by
  have c31227 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31228 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31229 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_7
  simp only [← c31227, ← c31228, ← c31229] at e_489_7
  have hr := e_489_7
  linear_combination hr

theorem publicBatchWrapper86_f6035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 35) = a (.wire 20 79) * a (.virt 3881) := by
  have c31230 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31231 := (publicBatchWrapper86_copies975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31232 := (publicBatchWrapper86_copies976 a h).1
  have e_489_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_8
  simp only [← c31230, ← c31231, ← c31232] at e_489_8
  have hr := e_489_8
  linear_combination hr

theorem publicBatchWrapper86_f6036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 39) = a (.wire 20 79) * a (.virt 3882) := by
  have c31233 := (publicBatchWrapper86_copies976 a h).2.1
  have c31234 := (publicBatchWrapper86_copies976 a h).2.2.1
  have c31235 := (publicBatchWrapper86_copies976 a h).2.2.2.1
  have e_489_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_9
  simp only [← c31233, ← c31234, ← c31235] at e_489_9
  have hr := e_489_9
  linear_combination hr

theorem publicBatchWrapper86_f6037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 43) = a (.wire 20 79) * a (.virt 3883) := by
  have c31236 := (publicBatchWrapper86_copies976 a h).2.2.2.2.1
  have c31237 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.1
  have c31238 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.1
  have e_489_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_10
  simp only [← c31236, ← c31237, ← c31238] at e_489_10
  have hr := e_489_10
  linear_combination hr

theorem publicBatchWrapper86_f6038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 47) = a (.wire 20 79) * a (.virt 3884) := by
  have c31239 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.1
  have c31240 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.1
  have c31241 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.1
  have e_489_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_11
  simp only [← c31239, ← c31240, ← c31241] at e_489_11
  have hr := e_489_11
  linear_combination hr

theorem publicBatchWrapper86_f6039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 51) = a (.wire 20 79) * a (.virt 3885) := by
  have c31242 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31243 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31244 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_12
  simp only [← c31242, ← c31243, ← c31244] at e_489_12
  have hr := e_489_12
  linear_combination hr

theorem publicBatchWrapper86_f6040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 55) = a (.wire 20 79) * a (.virt 3886) := by
  have c31245 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31246 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31247 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_13
  simp only [← c31245, ← c31246, ← c31247] at e_489_13
  have hr := e_489_13
  linear_combination hr

theorem publicBatchWrapper86_f6041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 59) = a (.wire 20 79) * a (.virt 3887) := by
  have c31248 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31249 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31250 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_14
  simp only [← c31248, ← c31249, ← c31250] at e_489_14
  have hr := e_489_14
  linear_combination hr

theorem publicBatchWrapper86_f6042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 63) = a (.wire 20 79) * a (.virt 3888) := by
  have c31251 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31252 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31253 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_15
  simp only [← c31251, ← c31252, ← c31253] at e_489_15
  have hr := e_489_15
  linear_combination hr

theorem publicBatchWrapper86_f6043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 67) = a (.wire 20 79) * a (.virt 3889) := by
  have c31254 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31255 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31256 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_16
  simp only [← c31254, ← c31255, ← c31256] at e_489_16
  have hr := e_489_16
  linear_combination hr

theorem publicBatchWrapper86_f6044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 71) = a (.wire 20 79) * a (.virt 3890) := by
  have c31257 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31258 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31259 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_17
  simp only [← c31257, ← c31258, ← c31259] at e_489_17
  have hr := e_489_17
  linear_combination hr

theorem publicBatchWrapper86_f6045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 75) = a (.wire 20 79) * a (.virt 3891) := by
  have c31260 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31261 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31262 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_489_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_18
  simp only [← c31260, ← c31261, ← c31262] at e_489_18
  have hr := e_489_18
  linear_combination hr

theorem publicBatchWrapper86_f6046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 489 79) = a (.wire 20 79) * a (.virt 3892) := by
  have c31263 := (publicBatchWrapper86_copies976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31264 := (publicBatchWrapper86_copies977 a h).1
  have c31265 := (publicBatchWrapper86_copies977 a h).2.1
  have e_489_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row489 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_489_19
  simp only [← c31263, ← c31264, ← c31265] at e_489_19
  have hr := e_489_19
  linear_combination hr

theorem publicBatchWrapper86_f6047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 3) = a (.wire 20 79) * a (.virt 3893) := by
  have c31266 := (publicBatchWrapper86_copies977 a h).2.2.1
  have c31267 := (publicBatchWrapper86_copies977 a h).2.2.2.1
  have c31268 := (publicBatchWrapper86_copies977 a h).2.2.2.2.1
  have e_490_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_0
  simp only [← c31266, ← c31267, ← c31268] at e_490_0
  have hr := e_490_0
  linear_combination hr

theorem publicBatchWrapper86_f6048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 7) = a (.wire 20 79) * a (.virt 3894) := by
  have c31269 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.1
  have c31270 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.1
  have c31271 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.1
  have e_490_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_1
  simp only [← c31269, ← c31270, ← c31271] at e_490_1
  have hr := e_490_1
  linear_combination hr

theorem publicBatchWrapper86_f6049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 11) = a (.wire 20 79) * a (.virt 3895) := by
  have c31272 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.1
  have c31273 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.1
  have c31274 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_490_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_2
  simp only [← c31272, ← c31273, ← c31274] at e_490_2
  have hr := e_490_2
  linear_combination hr

theorem publicBatchWrapper86_f6050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 15) = a (.wire 20 79) * a (.virt 3896) := by
  have c31275 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31276 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31277 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_3
  simp only [← c31275, ← c31276, ← c31277] at e_490_3
  have hr := e_490_3
  linear_combination hr

theorem publicBatchWrapper86_f6051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 19) = a (.wire 20 79) * a (.virt 3897) := by
  have c31278 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31279 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31280 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_4
  simp only [← c31278, ← c31279, ← c31280] at e_490_4
  have hr := e_490_4
  linear_combination hr

theorem publicBatchWrapper86_f6052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 23) = a (.wire 20 79) * a (.virt 3898) := by
  have c31281 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31282 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31283 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_5
  simp only [← c31281, ← c31282, ← c31283] at e_490_5
  have hr := e_490_5
  linear_combination hr

theorem publicBatchWrapper86_f6053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 27) = a (.wire 20 79) * a (.virt 3899) := by
  have c31284 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31285 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31286 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_6
  simp only [← c31284, ← c31285, ← c31286] at e_490_6
  have hr := e_490_6
  linear_combination hr

theorem publicBatchWrapper86_f6054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 31) = a (.wire 20 79) * a (.virt 3900) := by
  have c31287 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31288 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31289 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_7
  simp only [← c31287, ← c31288, ← c31289] at e_490_7
  have hr := e_490_7
  linear_combination hr

theorem publicBatchWrapper86_f6055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 35) = a (.wire 20 79) * a (.virt 3901) := by
  have c31290 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31291 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31292 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_8
  simp only [← c31290, ← c31291, ← c31292] at e_490_8
  have hr := e_490_8
  linear_combination hr

theorem publicBatchWrapper86_f6056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 39) = a (.wire 20 79) * a (.virt 3902) := by
  have c31293 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31294 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31295 := (publicBatchWrapper86_copies977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_490_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_9
  simp only [← c31293, ← c31294, ← c31295] at e_490_9
  have hr := e_490_9
  linear_combination hr

theorem publicBatchWrapper86_f6057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 43) = a (.wire 20 79) * a (.virt 3903) := by
  have c31296 := (publicBatchWrapper86_copies978 a h).1
  have c31297 := (publicBatchWrapper86_copies978 a h).2.1
  have c31298 := (publicBatchWrapper86_copies978 a h).2.2.1
  have e_490_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_10
  simp only [← c31296, ← c31297, ← c31298] at e_490_10
  have hr := e_490_10
  linear_combination hr

theorem publicBatchWrapper86_f6058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 47) = a (.wire 20 79) * a (.virt 3904) := by
  have c31299 := (publicBatchWrapper86_copies978 a h).2.2.2.1
  have c31300 := (publicBatchWrapper86_copies978 a h).2.2.2.2.1
  have c31301 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.1
  have e_490_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_11
  simp only [← c31299, ← c31300, ← c31301] at e_490_11
  have hr := e_490_11
  linear_combination hr

theorem publicBatchWrapper86_f6059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 51) = a (.wire 20 79) * a (.virt 3905) := by
  have c31302 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.1
  have c31303 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.1
  have c31304 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.1
  have e_490_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_12
  simp only [← c31302, ← c31303, ← c31304] at e_490_12
  have hr := e_490_12
  linear_combination hr

theorem publicBatchWrapper86_f6060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 55) = a (.wire 20 79) * a (.virt 3906) := by
  have c31305 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.1
  have c31306 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31307 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_13
  simp only [← c31305, ← c31306, ← c31307] at e_490_13
  have hr := e_490_13
  linear_combination hr

theorem publicBatchWrapper86_f6061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 59) = a (.wire 20 79) * a (.virt 3907) := by
  have c31308 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31309 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31310 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_14
  simp only [← c31308, ← c31309, ← c31310] at e_490_14
  have hr := e_490_14
  linear_combination hr

theorem publicBatchWrapper86_f6062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 63) = a (.wire 20 79) * a (.virt 3908) := by
  have c31311 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31312 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31313 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_15
  simp only [← c31311, ← c31312, ← c31313] at e_490_15
  have hr := e_490_15
  linear_combination hr

theorem publicBatchWrapper86_f6063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 67) = a (.wire 20 79) * a (.virt 3909) := by
  have c31314 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31315 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31316 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_16
  simp only [← c31314, ← c31315, ← c31316] at e_490_16
  have hr := e_490_16
  linear_combination hr

theorem publicBatchWrapper86_f6064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 71) = a (.wire 20 79) * a (.virt 3910) := by
  have c31317 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31318 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31319 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_17
  simp only [← c31317, ← c31318, ← c31319] at e_490_17
  have hr := e_490_17
  linear_combination hr

theorem publicBatchWrapper86_f6065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 75) = a (.wire 20 79) * a (.virt 3911) := by
  have c31320 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31321 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31322 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_18
  simp only [← c31320, ← c31321, ← c31322] at e_490_18
  have hr := e_490_18
  linear_combination hr

theorem publicBatchWrapper86_f6066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 490 79) = a (.wire 20 79) * a (.virt 3912) := by
  have c31323 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31324 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31325 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_490_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row490 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_490_19
  simp only [← c31323, ← c31324, ← c31325] at e_490_19
  have hr := e_490_19
  linear_combination hr

theorem publicBatchWrapper86_f6067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 3) = a (.wire 20 79) * a (.virt 3913) := by
  have c31326 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31327 := (publicBatchWrapper86_copies978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31328 := (publicBatchWrapper86_copies979 a h).1
  have e_491_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_0
  simp only [← c31326, ← c31327, ← c31328] at e_491_0
  have hr := e_491_0
  linear_combination hr

theorem publicBatchWrapper86_f6068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 7) = a (.wire 20 79) * a (.virt 3914) := by
  have c31329 := (publicBatchWrapper86_copies979 a h).2.1
  have c31330 := (publicBatchWrapper86_copies979 a h).2.2.1
  have c31331 := (publicBatchWrapper86_copies979 a h).2.2.2.1
  have e_491_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_1
  simp only [← c31329, ← c31330, ← c31331] at e_491_1
  have hr := e_491_1
  linear_combination hr

theorem publicBatchWrapper86_f6069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 11) = a (.wire 20 79) * a (.virt 3915) := by
  have c31332 := (publicBatchWrapper86_copies979 a h).2.2.2.2.1
  have c31333 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.1
  have c31334 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.1
  have e_491_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_2
  simp only [← c31332, ← c31333, ← c31334] at e_491_2
  have hr := e_491_2
  linear_combination hr

theorem publicBatchWrapper86_f6070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 15) = a (.wire 20 79) * a (.virt 3916) := by
  have c31335 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.1
  have c31336 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.1
  have c31337 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.1
  have e_491_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_3
  simp only [← c31335, ← c31336, ← c31337] at e_491_3
  have hr := e_491_3
  linear_combination hr

theorem publicBatchWrapper86_f6071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 19) = a (.wire 20 79) * a (.virt 3917) := by
  have c31338 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31339 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31340 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_4
  simp only [← c31338, ← c31339, ← c31340] at e_491_4
  have hr := e_491_4
  linear_combination hr

theorem publicBatchWrapper86_f6072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 23) = a (.wire 20 79) * a (.virt 3918) := by
  have c31341 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31342 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31343 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_5
  simp only [← c31341, ← c31342, ← c31343] at e_491_5
  have hr := e_491_5
  linear_combination hr

theorem publicBatchWrapper86_f6073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 27) = a (.wire 20 79) * a (.virt 3919) := by
  have c31344 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31345 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31346 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_6
  simp only [← c31344, ← c31345, ← c31346] at e_491_6
  have hr := e_491_6
  linear_combination hr

theorem publicBatchWrapper86_f6074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 31) = a (.wire 20 79) * a (.virt 3920) := by
  have c31347 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31348 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31349 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_7
  simp only [← c31347, ← c31348, ← c31349] at e_491_7
  have hr := e_491_7
  linear_combination hr

theorem publicBatchWrapper86_f6075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 35) = a (.wire 20 79) * a (.virt 3921) := by
  have c31350 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31351 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31352 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_8
  simp only [← c31350, ← c31351, ← c31352] at e_491_8
  have hr := e_491_8
  linear_combination hr

theorem publicBatchWrapper86_f6076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 39) = a (.wire 20 79) * a (.virt 3922) := by
  have c31353 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31354 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31355 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_9
  simp only [← c31353, ← c31354, ← c31355] at e_491_9
  have hr := e_491_9
  linear_combination hr

theorem publicBatchWrapper86_f6077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 43) = a (.wire 20 79) * a (.virt 3923) := by
  have c31356 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31357 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31358 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_10
  simp only [← c31356, ← c31357, ← c31358] at e_491_10
  have hr := e_491_10
  linear_combination hr

theorem publicBatchWrapper86_f6078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 47) = a (.wire 20 79) * a (.virt 3924) := by
  have c31359 := (publicBatchWrapper86_copies979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31360 := (publicBatchWrapper86_copies980 a h).1
  have c31361 := (publicBatchWrapper86_copies980 a h).2.1
  have e_491_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_11
  simp only [← c31359, ← c31360, ← c31361] at e_491_11
  have hr := e_491_11
  linear_combination hr

theorem publicBatchWrapper86_f6079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 51) = a (.wire 20 79) * a (.virt 3925) := by
  have c31362 := (publicBatchWrapper86_copies980 a h).2.2.1
  have c31363 := (publicBatchWrapper86_copies980 a h).2.2.2.1
  have c31364 := (publicBatchWrapper86_copies980 a h).2.2.2.2.1
  have e_491_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_12
  simp only [← c31362, ← c31363, ← c31364] at e_491_12
  have hr := e_491_12
  linear_combination hr

theorem publicBatchWrapper86_f6080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 55) = a (.wire 20 79) * a (.virt 3926) := by
  have c31365 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.1
  have c31366 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.1
  have c31367 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.1
  have e_491_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_13
  simp only [← c31365, ← c31366, ← c31367] at e_491_13
  have hr := e_491_13
  linear_combination hr

theorem publicBatchWrapper86_f6081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 59) = a (.wire 20 79) * a (.virt 3927) := by
  have c31368 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.1
  have c31369 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.1
  have c31370 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_491_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_14
  simp only [← c31368, ← c31369, ← c31370] at e_491_14
  have hr := e_491_14
  linear_combination hr

theorem publicBatchWrapper86_f6082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 63) = a (.wire 20 79) * a (.virt 3928) := by
  have c31371 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31372 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31373 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_15
  simp only [← c31371, ← c31372, ← c31373] at e_491_15
  have hr := e_491_15
  linear_combination hr

theorem publicBatchWrapper86_f6083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 67) = a (.wire 20 79) * a (.virt 3929) := by
  have c31374 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31375 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31376 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_16
  simp only [← c31374, ← c31375, ← c31376] at e_491_16
  have hr := e_491_16
  linear_combination hr

theorem publicBatchWrapper86_f6084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 71) = a (.wire 20 79) * a (.virt 3930) := by
  have c31377 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31378 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31379 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_17
  simp only [← c31377, ← c31378, ← c31379] at e_491_17
  have hr := e_491_17
  linear_combination hr

theorem publicBatchWrapper86_f6085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 75) = a (.wire 20 79) * a (.virt 3931) := by
  have c31380 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31381 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31382 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_18
  simp only [← c31380, ← c31381, ← c31382] at e_491_18
  have hr := e_491_18
  linear_combination hr

theorem publicBatchWrapper86_f6086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 491 79) = a (.wire 20 79) * a (.virt 3932) := by
  have c31383 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31384 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31385 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_491_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row491 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_491_19
  simp only [← c31383, ← c31384, ← c31385] at e_491_19
  have hr := e_491_19
  linear_combination hr

theorem publicBatchWrapper86_f6087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 3) = a (.wire 20 79) * a (.virt 3933) := by
  have c31386 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31387 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31388 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_0
  simp only [← c31386, ← c31387, ← c31388] at e_492_0
  have hr := e_492_0
  linear_combination hr

theorem publicBatchWrapper86_f6088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 7) = a (.wire 20 79) * a (.virt 3934) := by
  have c31389 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31390 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31391 := (publicBatchWrapper86_copies980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_492_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_1
  simp only [← c31389, ← c31390, ← c31391] at e_492_1
  have hr := e_492_1
  linear_combination hr

theorem publicBatchWrapper86_f6089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 11) = a (.wire 20 79) * a (.virt 3935) := by
  have c31392 := (publicBatchWrapper86_copies981 a h).1
  have c31393 := (publicBatchWrapper86_copies981 a h).2.1
  have c31394 := (publicBatchWrapper86_copies981 a h).2.2.1
  have e_492_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_2
  simp only [← c31392, ← c31393, ← c31394] at e_492_2
  have hr := e_492_2
  linear_combination hr

theorem publicBatchWrapper86_f6090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 15) = a (.wire 20 79) * a (.virt 3936) := by
  have c31395 := (publicBatchWrapper86_copies981 a h).2.2.2.1
  have c31396 := (publicBatchWrapper86_copies981 a h).2.2.2.2.1
  have c31397 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.1
  have e_492_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_3
  simp only [← c31395, ← c31396, ← c31397] at e_492_3
  have hr := e_492_3
  linear_combination hr

theorem publicBatchWrapper86_f6091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 19) = a (.wire 20 79) * a (.virt 3937) := by
  have c31398 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.1
  have c31399 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.1
  have c31400 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.1
  have e_492_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_4
  simp only [← c31398, ← c31399, ← c31400] at e_492_4
  have hr := e_492_4
  linear_combination hr

theorem publicBatchWrapper86_f6092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 23) = a (.wire 20 79) * a (.virt 3938) := by
  have c31401 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.1
  have c31402 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31403 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_5
  simp only [← c31401, ← c31402, ← c31403] at e_492_5
  have hr := e_492_5
  linear_combination hr

theorem publicBatchWrapper86_f6093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 27) = a (.wire 20 79) * a (.virt 3939) := by
  have c31404 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31405 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31406 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_6
  simp only [← c31404, ← c31405, ← c31406] at e_492_6
  have hr := e_492_6
  linear_combination hr

theorem publicBatchWrapper86_f6094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 31) = a (.wire 20 79) * a (.virt 3940) := by
  have c31407 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31408 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31409 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_7
  simp only [← c31407, ← c31408, ← c31409] at e_492_7
  have hr := e_492_7
  linear_combination hr

theorem publicBatchWrapper86_f6095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 35) = a (.wire 20 79) * a (.virt 3941) := by
  have c31410 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31411 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31412 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_8
  simp only [← c31410, ← c31411, ← c31412] at e_492_8
  have hr := e_492_8
  linear_combination hr

theorem publicBatchWrapper86_f6096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 39) = a (.wire 20 79) * a (.virt 3942) := by
  have c31413 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31414 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31415 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_9
  simp only [← c31413, ← c31414, ← c31415] at e_492_9
  have hr := e_492_9
  linear_combination hr

theorem publicBatchWrapper86_f6097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 43) = a (.wire 20 79) * a (.virt 3943) := by
  have c31416 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31417 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31418 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_10
  simp only [← c31416, ← c31417, ← c31418] at e_492_10
  have hr := e_492_10
  linear_combination hr

theorem publicBatchWrapper86_f6098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 47) = a (.wire 20 79) * a (.virt 3944) := by
  have c31419 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31420 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31421 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_11
  simp only [← c31419, ← c31420, ← c31421] at e_492_11
  have hr := e_492_11
  linear_combination hr

theorem publicBatchWrapper86_f6099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 51) = a (.wire 20 79) * a (.virt 3945) := by
  have c31422 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31423 := (publicBatchWrapper86_copies981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31424 := (publicBatchWrapper86_copies982 a h).1
  have e_492_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_12
  simp only [← c31422, ← c31423, ← c31424] at e_492_12
  have hr := e_492_12
  linear_combination hr

theorem publicBatchWrapper86_f6100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 55) = a (.wire 20 79) * a (.virt 3946) := by
  have c31425 := (publicBatchWrapper86_copies982 a h).2.1
  have c31426 := (publicBatchWrapper86_copies982 a h).2.2.1
  have c31427 := (publicBatchWrapper86_copies982 a h).2.2.2.1
  have e_492_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_13
  simp only [← c31425, ← c31426, ← c31427] at e_492_13
  have hr := e_492_13
  linear_combination hr

theorem publicBatchWrapper86_f6101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 59) = a (.wire 20 79) * a (.virt 3947) := by
  have c31428 := (publicBatchWrapper86_copies982 a h).2.2.2.2.1
  have c31429 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.1
  have c31430 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.1
  have e_492_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_14
  simp only [← c31428, ← c31429, ← c31430] at e_492_14
  have hr := e_492_14
  linear_combination hr

theorem publicBatchWrapper86_f6102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 63) = a (.wire 20 79) * a (.virt 3948) := by
  have c31431 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.1
  have c31432 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.1
  have c31433 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.1
  have e_492_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_15
  simp only [← c31431, ← c31432, ← c31433] at e_492_15
  have hr := e_492_15
  linear_combination hr

theorem publicBatchWrapper86_f6103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 67) = a (.wire 20 79) * a (.virt 3949) := by
  have c31434 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31435 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31436 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_16
  simp only [← c31434, ← c31435, ← c31436] at e_492_16
  have hr := e_492_16
  linear_combination hr

theorem publicBatchWrapper86_f6104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 71) = a (.wire 20 79) * a (.virt 3950) := by
  have c31437 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31438 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31439 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_17
  simp only [← c31437, ← c31438, ← c31439] at e_492_17
  have hr := e_492_17
  linear_combination hr

theorem publicBatchWrapper86_f6105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 75) = a (.wire 20 79) * a (.virt 3951) := by
  have c31440 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31441 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31442 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_18
  simp only [← c31440, ← c31441, ← c31442] at e_492_18
  have hr := e_492_18
  linear_combination hr

theorem publicBatchWrapper86_f6106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 492 79) = a (.wire 20 79) * a (.virt 3952) := by
  have c31443 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31444 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31445 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_492_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row492 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_492_19
  simp only [← c31443, ← c31444, ← c31445] at e_492_19
  have hr := e_492_19
  linear_combination hr

theorem publicBatchWrapper86_f6107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 3) = a (.wire 20 79) * a (.virt 3953) := by
  have c31446 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31447 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31448 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_0
  simp only [← c31446, ← c31447, ← c31448] at e_493_0
  have hr := e_493_0
  linear_combination hr

theorem publicBatchWrapper86_f6108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 7) = a (.wire 20 79) * a (.virt 3954) := by
  have c31449 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31450 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31451 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_1
  simp only [← c31449, ← c31450, ← c31451] at e_493_1
  have hr := e_493_1
  linear_combination hr

theorem publicBatchWrapper86_f6109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 11) = a (.wire 20 79) * a (.virt 3955) := by
  have c31452 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31453 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31454 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_2
  simp only [← c31452, ← c31453, ← c31454] at e_493_2
  have hr := e_493_2
  linear_combination hr

theorem publicBatchWrapper86_f6110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 15) = a (.wire 20 79) * a (.virt 3956) := by
  have c31455 := (publicBatchWrapper86_copies982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31456 := (publicBatchWrapper86_copies983 a h).1
  have c31457 := (publicBatchWrapper86_copies983 a h).2.1
  have e_493_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_3
  simp only [← c31455, ← c31456, ← c31457] at e_493_3
  have hr := e_493_3
  linear_combination hr

theorem publicBatchWrapper86_f6111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 19) = a (.wire 20 79) * a (.virt 3957) := by
  have c31458 := (publicBatchWrapper86_copies983 a h).2.2.1
  have c31459 := (publicBatchWrapper86_copies983 a h).2.2.2.1
  have c31460 := (publicBatchWrapper86_copies983 a h).2.2.2.2.1
  have e_493_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_4
  simp only [← c31458, ← c31459, ← c31460] at e_493_4
  have hr := e_493_4
  linear_combination hr

theorem publicBatchWrapper86_f6112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 23) = a (.wire 20 79) * a (.virt 3958) := by
  have c31461 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.1
  have c31462 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.1
  have c31463 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.1
  have e_493_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_5
  simp only [← c31461, ← c31462, ← c31463] at e_493_5
  have hr := e_493_5
  linear_combination hr

theorem publicBatchWrapper86_f6113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 27) = a (.wire 20 79) * a (.virt 3959) := by
  have c31464 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.1
  have c31465 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.1
  have c31466 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_493_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_6
  simp only [← c31464, ← c31465, ← c31466] at e_493_6
  have hr := e_493_6
  linear_combination hr

theorem publicBatchWrapper86_f6114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 31) = a (.wire 20 79) * a (.virt 3960) := by
  have c31467 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31468 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31469 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_7
  simp only [← c31467, ← c31468, ← c31469] at e_493_7
  have hr := e_493_7
  linear_combination hr

theorem publicBatchWrapper86_f6115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 35) = a (.wire 20 79) * a (.virt 3961) := by
  have c31470 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31471 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31472 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_8
  simp only [← c31470, ← c31471, ← c31472] at e_493_8
  have hr := e_493_8
  linear_combination hr

theorem publicBatchWrapper86_f6116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 39) = a (.wire 20 79) * a (.virt 3962) := by
  have c31473 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31474 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31475 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_9
  simp only [← c31473, ← c31474, ← c31475] at e_493_9
  have hr := e_493_9
  linear_combination hr

theorem publicBatchWrapper86_f6117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 43) = a (.wire 20 79) * a (.virt 3963) := by
  have c31476 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31477 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31478 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_10
  simp only [← c31476, ← c31477, ← c31478] at e_493_10
  have hr := e_493_10
  linear_combination hr

theorem publicBatchWrapper86_f6118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 47) = a (.wire 20 79) * a (.virt 3964) := by
  have c31479 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31480 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31481 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_11
  simp only [← c31479, ← c31480, ← c31481] at e_493_11
  have hr := e_493_11
  linear_combination hr

theorem publicBatchWrapper86_f6119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 51) = a (.wire 20 79) * a (.virt 3965) := by
  have c31482 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31483 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31484 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_12
  simp only [← c31482, ← c31483, ← c31484] at e_493_12
  have hr := e_493_12
  linear_combination hr

theorem publicBatchWrapper86_f6120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 55) = a (.wire 20 79) * a (.virt 3966) := by
  have c31485 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31486 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31487 := (publicBatchWrapper86_copies983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_493_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_13
  simp only [← c31485, ← c31486, ← c31487] at e_493_13
  have hr := e_493_13
  linear_combination hr

theorem publicBatchWrapper86_f6121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 59) = a (.wire 20 79) * a (.virt 3967) := by
  have c31488 := (publicBatchWrapper86_copies984 a h).1
  have c31489 := (publicBatchWrapper86_copies984 a h).2.1
  have c31490 := (publicBatchWrapper86_copies984 a h).2.2.1
  have e_493_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_14
  simp only [← c31488, ← c31489, ← c31490] at e_493_14
  have hr := e_493_14
  linear_combination hr

theorem publicBatchWrapper86_f6122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 63) = a (.wire 20 79) * a (.virt 3968) := by
  have c31491 := (publicBatchWrapper86_copies984 a h).2.2.2.1
  have c31492 := (publicBatchWrapper86_copies984 a h).2.2.2.2.1
  have c31493 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.1
  have e_493_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_15
  simp only [← c31491, ← c31492, ← c31493] at e_493_15
  have hr := e_493_15
  linear_combination hr

theorem publicBatchWrapper86_f6123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 67) = a (.wire 20 79) * a (.virt 3969) := by
  have c31494 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.1
  have c31495 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.1
  have c31496 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.1
  have e_493_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_16
  simp only [← c31494, ← c31495, ← c31496] at e_493_16
  have hr := e_493_16
  linear_combination hr

theorem publicBatchWrapper86_f6124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 71) = a (.wire 22 35) * a (.virt 4010) := by
  have c31497 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.1
  have c31498 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31499 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_17
  simp only [← c31497, ← c31498, ← c31499] at e_493_17
  have hr := e_493_17
  linear_combination hr

theorem publicBatchWrapper86_f6125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 75) = a (.wire 22 35) * a (.virt 4011) := by
  have c31500 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31501 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31502 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_18
  simp only [← c31500, ← c31501, ← c31502] at e_493_18
  have hr := e_493_18
  linear_combination hr

theorem publicBatchWrapper86_f6126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 493 79) = a (.wire 22 35) * a (.virt 4012) := by
  have c31503 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31504 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31505 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_493_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row493 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_493_19
  simp only [← c31503, ← c31504, ← c31505] at e_493_19
  have hr := e_493_19
  linear_combination hr

theorem publicBatchWrapper86_f6127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 3) = a (.wire 22 35) * a (.virt 4013) := by
  have c31506 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31507 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31508 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_0
  simp only [← c31506, ← c31507, ← c31508] at e_494_0
  have hr := e_494_0
  linear_combination hr

theorem publicBatchWrapper86_f6128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 7) = a (.wire 22 35) * a (.virt 4014) := by
  have c31509 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31510 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31511 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_1
  simp only [← c31509, ← c31510, ← c31511] at e_494_1
  have hr := e_494_1
  linear_combination hr

theorem publicBatchWrapper86_f6129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 11) = a (.wire 22 35) * a (.virt 4015) := by
  have c31512 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31513 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31514 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_2
  simp only [← c31512, ← c31513, ← c31514] at e_494_2
  have hr := e_494_2
  linear_combination hr

theorem publicBatchWrapper86_f6130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 15) = a (.wire 22 35) * a (.virt 4016) := by
  have c31515 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31516 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31517 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_3
  simp only [← c31515, ← c31516, ← c31517] at e_494_3
  have hr := e_494_3
  linear_combination hr

theorem publicBatchWrapper86_f6131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 19) = a (.wire 22 35) * a (.virt 4017) := by
  have c31518 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31519 := (publicBatchWrapper86_copies984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31520 := (publicBatchWrapper86_copies985 a h).1
  have e_494_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_4
  simp only [← c31518, ← c31519, ← c31520] at e_494_4
  have hr := e_494_4
  linear_combination hr

theorem publicBatchWrapper86_f6132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 23) = a (.wire 22 35) * a (.virt 4018) := by
  have c31521 := (publicBatchWrapper86_copies985 a h).2.1
  have c31522 := (publicBatchWrapper86_copies985 a h).2.2.1
  have c31523 := (publicBatchWrapper86_copies985 a h).2.2.2.1
  have e_494_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_5
  simp only [← c31521, ← c31522, ← c31523] at e_494_5
  have hr := e_494_5
  linear_combination hr

theorem publicBatchWrapper86_f6133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 27) = a (.wire 22 35) * a (.virt 4019) := by
  have c31524 := (publicBatchWrapper86_copies985 a h).2.2.2.2.1
  have c31525 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.1
  have c31526 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.1
  have e_494_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_6
  simp only [← c31524, ← c31525, ← c31526] at e_494_6
  have hr := e_494_6
  linear_combination hr

theorem publicBatchWrapper86_f6134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 31) = a (.wire 22 35) * a (.virt 4020) := by
  have c31527 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.1
  have c31528 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.1
  have c31529 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.1
  have e_494_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_7
  simp only [← c31527, ← c31528, ← c31529] at e_494_7
  have hr := e_494_7
  linear_combination hr

theorem publicBatchWrapper86_f6135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 35) = a (.wire 22 35) * a (.virt 4021) := by
  have c31530 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31531 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31532 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_8
  simp only [← c31530, ← c31531, ← c31532] at e_494_8
  have hr := e_494_8
  linear_combination hr

theorem publicBatchWrapper86_f6136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 39) = a (.wire 22 35) * a (.virt 4022) := by
  have c31533 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31534 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31535 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_9
  simp only [← c31533, ← c31534, ← c31535] at e_494_9
  have hr := e_494_9
  linear_combination hr

theorem publicBatchWrapper86_f6137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 43) = a (.wire 22 35) * a (.virt 4023) := by
  have c31536 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31537 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31538 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_10
  simp only [← c31536, ← c31537, ← c31538] at e_494_10
  have hr := e_494_10
  linear_combination hr

theorem publicBatchWrapper86_f6138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 47) = a (.wire 22 35) * a (.virt 4024) := by
  have c31539 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31540 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31541 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_11
  simp only [← c31539, ← c31540, ← c31541] at e_494_11
  have hr := e_494_11
  linear_combination hr

theorem publicBatchWrapper86_f6139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 51) = a (.wire 22 35) * a (.virt 4025) := by
  have c31542 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31543 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31544 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_12
  simp only [← c31542, ← c31543, ← c31544] at e_494_12
  have hr := e_494_12
  linear_combination hr

theorem publicBatchWrapper86_f6140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 55) = a (.wire 22 35) * a (.virt 4026) := by
  have c31545 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31546 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31547 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_13
  simp only [← c31545, ← c31546, ← c31547] at e_494_13
  have hr := e_494_13
  linear_combination hr

theorem publicBatchWrapper86_f6141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 59) = a (.wire 22 35) * a (.virt 4027) := by
  have c31548 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31549 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31550 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_14
  simp only [← c31548, ← c31549, ← c31550] at e_494_14
  have hr := e_494_14
  linear_combination hr

theorem publicBatchWrapper86_f6142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 63) = a (.wire 22 35) * a (.virt 4028) := by
  have c31551 := (publicBatchWrapper86_copies985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31552 := (publicBatchWrapper86_copies986 a h).1
  have c31553 := (publicBatchWrapper86_copies986 a h).2.1
  have e_494_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_15
  simp only [← c31551, ← c31552, ← c31553] at e_494_15
  have hr := e_494_15
  linear_combination hr

theorem publicBatchWrapper86_f6143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 67) = a (.wire 22 35) * a (.virt 4029) := by
  have c31554 := (publicBatchWrapper86_copies986 a h).2.2.1
  have c31555 := (publicBatchWrapper86_copies986 a h).2.2.2.1
  have c31556 := (publicBatchWrapper86_copies986 a h).2.2.2.2.1
  have e_494_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_16
  simp only [← c31554, ← c31555, ← c31556] at e_494_16
  have hr := e_494_16
  linear_combination hr

theorem publicBatchWrapper86_f6144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 71) = a (.wire 22 35) * a (.virt 4030) := by
  have c31557 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.1
  have c31558 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.1
  have c31559 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.1
  have e_494_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_17
  simp only [← c31557, ← c31558, ← c31559] at e_494_17
  have hr := e_494_17
  linear_combination hr

theorem publicBatchWrapper86_f6145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 75) = a (.wire 22 35) * a (.virt 4031) := by
  have c31560 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.1
  have c31561 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.1
  have c31562 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_494_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_18
  simp only [← c31560, ← c31561, ← c31562] at e_494_18
  have hr := e_494_18
  linear_combination hr

theorem publicBatchWrapper86_f6146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 494 79) = a (.wire 22 35) * a (.virt 4032) := by
  have c31563 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31564 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31565 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_494_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row494 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_494_19
  simp only [← c31563, ← c31564, ← c31565] at e_494_19
  have hr := e_494_19
  linear_combination hr

theorem publicBatchWrapper86_f6147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 3) = a (.wire 22 35) * a (.virt 4033) := by
  have c31566 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31567 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31568 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_0
  simp only [← c31566, ← c31567, ← c31568] at e_495_0
  have hr := e_495_0
  linear_combination hr

theorem publicBatchWrapper86_f6148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 7) = a (.wire 22 35) * a (.virt 4034) := by
  have c31569 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31570 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31571 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_1
  simp only [← c31569, ← c31570, ← c31571] at e_495_1
  have hr := e_495_1
  linear_combination hr

theorem publicBatchWrapper86_f6149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 11) = a (.wire 22 35) * a (.virt 4035) := by
  have c31572 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31573 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31574 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_2
  simp only [← c31572, ← c31573, ← c31574] at e_495_2
  have hr := e_495_2
  linear_combination hr

theorem publicBatchWrapper86_f6150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 15) = a (.wire 22 35) * a (.virt 4036) := by
  have c31575 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31576 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31577 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_3
  simp only [← c31575, ← c31576, ← c31577] at e_495_3
  have hr := e_495_3
  linear_combination hr

theorem publicBatchWrapper86_f6151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 19) = a (.wire 22 35) * a (.virt 4037) := by
  have c31578 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31579 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31580 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_4
  simp only [← c31578, ← c31579, ← c31580] at e_495_4
  have hr := e_495_4
  linear_combination hr

theorem publicBatchWrapper86_f6152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 23) = a (.wire 22 35) * a (.virt 4038) := by
  have c31581 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31582 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31583 := (publicBatchWrapper86_copies986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_495_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_5
  simp only [← c31581, ← c31582, ← c31583] at e_495_5
  have hr := e_495_5
  linear_combination hr

theorem publicBatchWrapper86_f6153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 27) = a (.wire 22 35) * a (.virt 4039) := by
  have c31584 := (publicBatchWrapper86_copies987 a h).1
  have c31585 := (publicBatchWrapper86_copies987 a h).2.1
  have c31586 := (publicBatchWrapper86_copies987 a h).2.2.1
  have e_495_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_6
  simp only [← c31584, ← c31585, ← c31586] at e_495_6
  have hr := e_495_6
  linear_combination hr

theorem publicBatchWrapper86_f6154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 31) = a (.wire 22 35) * a (.virt 4040) := by
  have c31587 := (publicBatchWrapper86_copies987 a h).2.2.2.1
  have c31588 := (publicBatchWrapper86_copies987 a h).2.2.2.2.1
  have c31589 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.1
  have e_495_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_7
  simp only [← c31587, ← c31588, ← c31589] at e_495_7
  have hr := e_495_7
  linear_combination hr

theorem publicBatchWrapper86_f6155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 35) = a (.wire 22 35) * a (.virt 4041) := by
  have c31590 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.1
  have c31591 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.1
  have c31592 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.1
  have e_495_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_8
  simp only [← c31590, ← c31591, ← c31592] at e_495_8
  have hr := e_495_8
  linear_combination hr

theorem publicBatchWrapper86_f6156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 39) = a (.wire 22 35) * a (.virt 4042) := by
  have c31593 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.1
  have c31594 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31595 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_9
  simp only [← c31593, ← c31594, ← c31595] at e_495_9
  have hr := e_495_9
  linear_combination hr

theorem publicBatchWrapper86_f6157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 43) = a (.wire 22 35) * a (.virt 4043) := by
  have c31596 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31597 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31598 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_10
  simp only [← c31596, ← c31597, ← c31598] at e_495_10
  have hr := e_495_10
  linear_combination hr

theorem publicBatchWrapper86_f6158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 47) = a (.wire 22 35) * a (.virt 4044) := by
  have c31599 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31600 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31601 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_11
  simp only [← c31599, ← c31600, ← c31601] at e_495_11
  have hr := e_495_11
  linear_combination hr

theorem publicBatchWrapper86_f6159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 51) = a (.wire 22 35) * a (.virt 4045) := by
  have c31602 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31603 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31604 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_12
  simp only [← c31602, ← c31603, ← c31604] at e_495_12
  have hr := e_495_12
  linear_combination hr

theorem publicBatchWrapper86_f6160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 55) = a (.wire 22 35) * a (.virt 4046) := by
  have c31605 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31606 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31607 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_13
  simp only [← c31605, ← c31606, ← c31607] at e_495_13
  have hr := e_495_13
  linear_combination hr

theorem publicBatchWrapper86_f6161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 59) = a (.wire 22 35) * a (.virt 4047) := by
  have c31608 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31609 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31610 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_14
  simp only [← c31608, ← c31609, ← c31610] at e_495_14
  have hr := e_495_14
  linear_combination hr

theorem publicBatchWrapper86_f6162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 63) = a (.wire 22 35) * a (.virt 4048) := by
  have c31611 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31612 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31613 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_495_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_15
  simp only [← c31611, ← c31612, ← c31613] at e_495_15
  have hr := e_495_15
  linear_combination hr

theorem publicBatchWrapper86_f6163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 67) = a (.wire 22 35) * a (.virt 4049) := by
  have c31614 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31615 := (publicBatchWrapper86_copies987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31616 := (publicBatchWrapper86_copies988 a h).1
  have e_495_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_16
  simp only [← c31614, ← c31615, ← c31616] at e_495_16
  have hr := e_495_16
  linear_combination hr

theorem publicBatchWrapper86_f6164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 71) = a (.wire 22 35) * a (.virt 4050) := by
  have c31617 := (publicBatchWrapper86_copies988 a h).2.1
  have c31618 := (publicBatchWrapper86_copies988 a h).2.2.1
  have c31619 := (publicBatchWrapper86_copies988 a h).2.2.2.1
  have e_495_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_17
  simp only [← c31617, ← c31618, ← c31619] at e_495_17
  have hr := e_495_17
  linear_combination hr

theorem publicBatchWrapper86_f6165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 75) = a (.wire 22 35) * a (.virt 4051) := by
  have c31620 := (publicBatchWrapper86_copies988 a h).2.2.2.2.1
  have c31621 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.1
  have c31622 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.1
  have e_495_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_18
  simp only [← c31620, ← c31621, ← c31622] at e_495_18
  have hr := e_495_18
  linear_combination hr

theorem publicBatchWrapper86_f6166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 495 79) = a (.wire 22 35) * a (.virt 4052) := by
  have c31623 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.1
  have c31624 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.1
  have c31625 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.1
  have e_495_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row495 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_495_19
  simp only [← c31623, ← c31624, ← c31625] at e_495_19
  have hr := e_495_19
  linear_combination hr

theorem publicBatchWrapper86_f6167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 3) = a (.wire 22 35) * a (.virt 4053) := by
  have c31626 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31627 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31628 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_0
  simp only [← c31626, ← c31627, ← c31628] at e_496_0
  have hr := e_496_0
  linear_combination hr

theorem publicBatchWrapper86_f6168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 7) = a (.wire 22 35) * a (.virt 4054) := by
  have c31629 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31630 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31631 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_1
  simp only [← c31629, ← c31630, ← c31631] at e_496_1
  have hr := e_496_1
  linear_combination hr

theorem publicBatchWrapper86_f6169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 11) = a (.wire 22 35) * a (.virt 4055) := by
  have c31632 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31633 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31634 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_2
  simp only [← c31632, ← c31633, ← c31634] at e_496_2
  have hr := e_496_2
  linear_combination hr

theorem publicBatchWrapper86_f6170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 15) = a (.wire 22 35) * a (.virt 4056) := by
  have c31635 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31636 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31637 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_3
  simp only [← c31635, ← c31636, ← c31637] at e_496_3
  have hr := e_496_3
  linear_combination hr

theorem publicBatchWrapper86_f6171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 19) = a (.wire 22 35) * a (.virt 4057) := by
  have c31638 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31639 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31640 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_4
  simp only [← c31638, ← c31639, ← c31640] at e_496_4
  have hr := e_496_4
  linear_combination hr

theorem publicBatchWrapper86_f6172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 23) = a (.wire 22 35) * a (.virt 4058) := by
  have c31641 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31642 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31643 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_5
  simp only [← c31641, ← c31642, ← c31643] at e_496_5
  have hr := e_496_5
  linear_combination hr

theorem publicBatchWrapper86_f6173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 27) = a (.wire 22 35) * a (.virt 4059) := by
  have c31644 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31645 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31646 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_6
  simp only [← c31644, ← c31645, ← c31646] at e_496_6
  have hr := e_496_6
  linear_combination hr

theorem publicBatchWrapper86_f6174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 31) = a (.wire 22 35) * a (.virt 4060) := by
  have c31647 := (publicBatchWrapper86_copies988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31648 := (publicBatchWrapper86_copies989 a h).1
  have c31649 := (publicBatchWrapper86_copies989 a h).2.1
  have e_496_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_7
  simp only [← c31647, ← c31648, ← c31649] at e_496_7
  have hr := e_496_7
  linear_combination hr

theorem publicBatchWrapper86_f6175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 35) = a (.wire 22 35) * a (.virt 4061) := by
  have c31650 := (publicBatchWrapper86_copies989 a h).2.2.1
  have c31651 := (publicBatchWrapper86_copies989 a h).2.2.2.1
  have c31652 := (publicBatchWrapper86_copies989 a h).2.2.2.2.1
  have e_496_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_8
  simp only [← c31650, ← c31651, ← c31652] at e_496_8
  have hr := e_496_8
  linear_combination hr

theorem publicBatchWrapper86_f6176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 39) = a (.wire 22 35) * a (.virt 4062) := by
  have c31653 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.1
  have c31654 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.1
  have c31655 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.1
  have e_496_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_9
  simp only [← c31653, ← c31654, ← c31655] at e_496_9
  have hr := e_496_9
  linear_combination hr

theorem publicBatchWrapper86_f6177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 43) = a (.wire 22 35) * a (.virt 4063) := by
  have c31656 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.1
  have c31657 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.1
  have c31658 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_496_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_10
  simp only [← c31656, ← c31657, ← c31658] at e_496_10
  have hr := e_496_10
  linear_combination hr

theorem publicBatchWrapper86_f6178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 47) = a (.wire 22 35) * a (.virt 4064) := by
  have c31659 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31660 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31661 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_11
  simp only [← c31659, ← c31660, ← c31661] at e_496_11
  have hr := e_496_11
  linear_combination hr

theorem publicBatchWrapper86_f6179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 51) = a (.wire 22 35) * a (.virt 4065) := by
  have c31662 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31663 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31664 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_12
  simp only [← c31662, ← c31663, ← c31664] at e_496_12
  have hr := e_496_12
  linear_combination hr

theorem publicBatchWrapper86_f6180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 55) = a (.wire 22 35) * a (.virt 4066) := by
  have c31665 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31666 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31667 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_13
  simp only [← c31665, ← c31666, ← c31667] at e_496_13
  have hr := e_496_13
  linear_combination hr

theorem publicBatchWrapper86_f6181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 59) = a (.wire 22 35) * a (.virt 4067) := by
  have c31668 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31669 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31670 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_14
  simp only [← c31668, ← c31669, ← c31670] at e_496_14
  have hr := e_496_14
  linear_combination hr

theorem publicBatchWrapper86_f6182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 63) = a (.wire 22 35) * a (.virt 4068) := by
  have c31671 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31672 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31673 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_15
  simp only [← c31671, ← c31672, ← c31673] at e_496_15
  have hr := e_496_15
  linear_combination hr

theorem publicBatchWrapper86_f6183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 67) = a (.wire 22 35) * a (.virt 4069) := by
  have c31674 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31675 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31676 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_496_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_16
  simp only [← c31674, ← c31675, ← c31676] at e_496_16
  have hr := e_496_16
  linear_combination hr

theorem publicBatchWrapper86_f6184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 71) = a (.wire 22 35) * a (.virt 4070) := by
  have c31677 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31678 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31679 := (publicBatchWrapper86_copies989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_496_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_17
  simp only [← c31677, ← c31678, ← c31679] at e_496_17
  have hr := e_496_17
  linear_combination hr

theorem publicBatchWrapper86_f6185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 75) = a (.wire 22 35) * a (.virt 4071) := by
  have c31680 := (publicBatchWrapper86_copies990 a h).1
  have c31681 := (publicBatchWrapper86_copies990 a h).2.1
  have c31682 := (publicBatchWrapper86_copies990 a h).2.2.1
  have e_496_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_18
  simp only [← c31680, ← c31681, ← c31682] at e_496_18
  have hr := e_496_18
  linear_combination hr

theorem publicBatchWrapper86_f6186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 496 79) = a (.wire 22 35) * a (.virt 4072) := by
  have c31683 := (publicBatchWrapper86_copies990 a h).2.2.2.1
  have c31684 := (publicBatchWrapper86_copies990 a h).2.2.2.2.1
  have c31685 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.1
  have e_496_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row496 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_496_19
  simp only [← c31683, ← c31684, ← c31685] at e_496_19
  have hr := e_496_19
  linear_combination hr

theorem publicBatchWrapper86_f6187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 3) = a (.wire 22 35) * a (.virt 4073) := by
  have c31686 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.1
  have c31687 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.1
  have c31688 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.1
  have e_497_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_0
  simp only [← c31686, ← c31687, ← c31688] at e_497_0
  have hr := e_497_0
  linear_combination hr

theorem publicBatchWrapper86_f6188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 7) = a (.wire 22 35) * a (.virt 4074) := by
  have c31689 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.1
  have c31690 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31691 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_1
  simp only [← c31689, ← c31690, ← c31691] at e_497_1
  have hr := e_497_1
  linear_combination hr

theorem publicBatchWrapper86_f6189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 11) = a (.wire 22 35) * a (.virt 4075) := by
  have c31692 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31693 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31694 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_2
  simp only [← c31692, ← c31693, ← c31694] at e_497_2
  have hr := e_497_2
  linear_combination hr

theorem publicBatchWrapper86_f6190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 15) = a (.wire 22 35) * a (.virt 4076) := by
  have c31695 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31696 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31697 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_3
  simp only [← c31695, ← c31696, ← c31697] at e_497_3
  have hr := e_497_3
  linear_combination hr

theorem publicBatchWrapper86_f6191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 19) = a (.wire 22 35) * a (.virt 4077) := by
  have c31698 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31699 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31700 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_4
  simp only [← c31698, ← c31699, ← c31700] at e_497_4
  have hr := e_497_4
  linear_combination hr

theorem publicBatchWrapper86_f6192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 23) = a (.wire 22 35) * a (.virt 4078) := by
  have c31701 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31702 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31703 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_5
  simp only [← c31701, ← c31702, ← c31703] at e_497_5
  have hr := e_497_5
  linear_combination hr

theorem publicBatchWrapper86_f6193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 27) = a (.wire 22 35) * a (.virt 4079) := by
  have c31704 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31705 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31706 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_6
  simp only [← c31704, ← c31705, ← c31706] at e_497_6
  have hr := e_497_6
  linear_combination hr

theorem publicBatchWrapper86_f6194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 31) = a (.wire 22 35) * a (.virt 4080) := by
  have c31707 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31708 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31709 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_7
  simp only [← c31707, ← c31708, ← c31709] at e_497_7
  have hr := e_497_7
  linear_combination hr

theorem publicBatchWrapper86_f6195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 35) = a (.wire 22 35) * a (.virt 4081) := by
  have c31710 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31711 := (publicBatchWrapper86_copies990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31712 := (publicBatchWrapper86_copies991 a h).1
  have e_497_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_8
  simp only [← c31710, ← c31711, ← c31712] at e_497_8
  have hr := e_497_8
  linear_combination hr

theorem publicBatchWrapper86_f6196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 39) = a (.wire 22 35) * a (.virt 4082) := by
  have c31713 := (publicBatchWrapper86_copies991 a h).2.1
  have c31714 := (publicBatchWrapper86_copies991 a h).2.2.1
  have c31715 := (publicBatchWrapper86_copies991 a h).2.2.2.1
  have e_497_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_9
  simp only [← c31713, ← c31714, ← c31715] at e_497_9
  have hr := e_497_9
  linear_combination hr

theorem publicBatchWrapper86_f6197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 43) = a (.wire 22 35) * a (.virt 4083) := by
  have c31716 := (publicBatchWrapper86_copies991 a h).2.2.2.2.1
  have c31717 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.1
  have c31718 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.1
  have e_497_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_10
  simp only [← c31716, ← c31717, ← c31718] at e_497_10
  have hr := e_497_10
  linear_combination hr

theorem publicBatchWrapper86_f6198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 47) = a (.wire 22 35) * a (.virt 4084) := by
  have c31719 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.1
  have c31720 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.1
  have c31721 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.1
  have e_497_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_11
  simp only [← c31719, ← c31720, ← c31721] at e_497_11
  have hr := e_497_11
  linear_combination hr

theorem publicBatchWrapper86_f6199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 51) = a (.wire 22 35) * a (.virt 4085) := by
  have c31722 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31723 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31724 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_12
  simp only [← c31722, ← c31723, ← c31724] at e_497_12
  have hr := e_497_12
  linear_combination hr

theorem publicBatchWrapper86_f6200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 55) = a (.wire 22 35) * a (.virt 4086) := by
  have c31725 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31726 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31727 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_13
  simp only [← c31725, ← c31726, ← c31727] at e_497_13
  have hr := e_497_13
  linear_combination hr

theorem publicBatchWrapper86_f6201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 59) = a (.wire 22 35) * a (.virt 4087) := by
  have c31728 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31729 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31730 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_14
  simp only [← c31728, ← c31729, ← c31730] at e_497_14
  have hr := e_497_14
  linear_combination hr

theorem publicBatchWrapper86_f6202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 63) = a (.wire 22 35) * a (.virt 4088) := by
  have c31731 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31732 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31733 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_15
  simp only [← c31731, ← c31732, ← c31733] at e_497_15
  have hr := e_497_15
  linear_combination hr

theorem publicBatchWrapper86_f6203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 67) = a (.wire 22 35) * a (.virt 4089) := by
  have c31734 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31735 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31736 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_16
  simp only [← c31734, ← c31735, ← c31736] at e_497_16
  have hr := e_497_16
  linear_combination hr

theorem publicBatchWrapper86_f6204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 71) = a (.wire 22 35) * a (.virt 4090) := by
  have c31737 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31738 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31739 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_17
  simp only [← c31737, ← c31738, ← c31739] at e_497_17
  have hr := e_497_17
  linear_combination hr

theorem publicBatchWrapper86_f6205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 75) = a (.wire 22 35) * a (.virt 4091) := by
  have c31740 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31741 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31742 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_497_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_18
  simp only [← c31740, ← c31741, ← c31742] at e_497_18
  have hr := e_497_18
  linear_combination hr

theorem publicBatchWrapper86_f6206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 497 79) = a (.wire 22 35) * a (.virt 4092) := by
  have c31743 := (publicBatchWrapper86_copies991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31744 := (publicBatchWrapper86_copies992 a h).1
  have c31745 := (publicBatchWrapper86_copies992 a h).2.1
  have e_497_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row497 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_497_19
  simp only [← c31743, ← c31744, ← c31745] at e_497_19
  have hr := e_497_19
  linear_combination hr

theorem publicBatchWrapper86_f6207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 3) = a (.wire 22 35) * a (.virt 4093) := by
  have c31746 := (publicBatchWrapper86_copies992 a h).2.2.1
  have c31747 := (publicBatchWrapper86_copies992 a h).2.2.2.1
  have c31748 := (publicBatchWrapper86_copies992 a h).2.2.2.2.1
  have e_498_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_0
  simp only [← c31746, ← c31747, ← c31748] at e_498_0
  have hr := e_498_0
  linear_combination hr

theorem publicBatchWrapper86_f6208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 7) = a (.wire 22 35) * a (.virt 4094) := by
  have c31749 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.1
  have c31750 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.1
  have c31751 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.1
  have e_498_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_1
  simp only [← c31749, ← c31750, ← c31751] at e_498_1
  have hr := e_498_1
  linear_combination hr

theorem publicBatchWrapper86_f6209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 11) = a (.wire 22 35) * a (.virt 4095) := by
  have c31752 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.1
  have c31753 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.1
  have c31754 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_498_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_2
  simp only [← c31752, ← c31753, ← c31754] at e_498_2
  have hr := e_498_2
  linear_combination hr

theorem publicBatchWrapper86_f6210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 15) = a (.wire 22 35) * a (.virt 4096) := by
  have c31755 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31756 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31757 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_3
  simp only [← c31755, ← c31756, ← c31757] at e_498_3
  have hr := e_498_3
  linear_combination hr

theorem publicBatchWrapper86_f6211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 19) = a (.wire 22 35) * a (.virt 4097) := by
  have c31758 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31759 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31760 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_4
  simp only [← c31758, ← c31759, ← c31760] at e_498_4
  have hr := e_498_4
  linear_combination hr

theorem publicBatchWrapper86_f6212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 23) = a (.wire 22 35) * a (.virt 4098) := by
  have c31761 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31762 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31763 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_5
  simp only [← c31761, ← c31762, ← c31763] at e_498_5
  have hr := e_498_5
  linear_combination hr

theorem publicBatchWrapper86_f6213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 27) = a (.wire 22 35) * a (.virt 4099) := by
  have c31764 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31765 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31766 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_6
  simp only [← c31764, ← c31765, ← c31766] at e_498_6
  have hr := e_498_6
  linear_combination hr

theorem publicBatchWrapper86_f6214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 31) = a (.wire 22 35) * a (.virt 4100) := by
  have c31767 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31768 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31769 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_7
  simp only [← c31767, ← c31768, ← c31769] at e_498_7
  have hr := e_498_7
  linear_combination hr

theorem publicBatchWrapper86_f6215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 35) = a (.wire 22 35) * a (.virt 4101) := by
  have c31770 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31771 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31772 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_8
  simp only [← c31770, ← c31771, ← c31772] at e_498_8
  have hr := e_498_8
  linear_combination hr

theorem publicBatchWrapper86_f6216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 39) = a (.wire 22 35) * a (.virt 4102) := by
  have c31773 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31774 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31775 := (publicBatchWrapper86_copies992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_498_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_9
  simp only [← c31773, ← c31774, ← c31775] at e_498_9
  have hr := e_498_9
  linear_combination hr

theorem publicBatchWrapper86_f6217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 43) = a (.wire 22 35) * a (.virt 4103) := by
  have c31776 := (publicBatchWrapper86_copies993 a h).1
  have c31777 := (publicBatchWrapper86_copies993 a h).2.1
  have c31778 := (publicBatchWrapper86_copies993 a h).2.2.1
  have e_498_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_10
  simp only [← c31776, ← c31777, ← c31778] at e_498_10
  have hr := e_498_10
  linear_combination hr

theorem publicBatchWrapper86_f6218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 47) = a (.wire 22 35) * a (.virt 4104) := by
  have c31779 := (publicBatchWrapper86_copies993 a h).2.2.2.1
  have c31780 := (publicBatchWrapper86_copies993 a h).2.2.2.2.1
  have c31781 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.1
  have e_498_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_11
  simp only [← c31779, ← c31780, ← c31781] at e_498_11
  have hr := e_498_11
  linear_combination hr

theorem publicBatchWrapper86_f6219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 51) = a (.wire 22 35) * a (.virt 4105) := by
  have c31782 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.1
  have c31783 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.1
  have c31784 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.1
  have e_498_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_12
  simp only [← c31782, ← c31783, ← c31784] at e_498_12
  have hr := e_498_12
  linear_combination hr

theorem publicBatchWrapper86_f6220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 55) = a (.wire 22 35) * a (.virt 4106) := by
  have c31785 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.1
  have c31786 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31787 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_13
  simp only [← c31785, ← c31786, ← c31787] at e_498_13
  have hr := e_498_13
  linear_combination hr

theorem publicBatchWrapper86_f6221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 59) = a (.wire 22 35) * a (.virt 4107) := by
  have c31788 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31789 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31790 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_14
  simp only [← c31788, ← c31789, ← c31790] at e_498_14
  have hr := e_498_14
  linear_combination hr

theorem publicBatchWrapper86_f6222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 63) = a (.wire 22 35) * a (.virt 4108) := by
  have c31791 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31792 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31793 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_15
  simp only [← c31791, ← c31792, ← c31793] at e_498_15
  have hr := e_498_15
  linear_combination hr

theorem publicBatchWrapper86_f6223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 67) = a (.wire 22 35) * a (.virt 4109) := by
  have c31794 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31795 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31796 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_16
  simp only [← c31794, ← c31795, ← c31796] at e_498_16
  have hr := e_498_16
  linear_combination hr

theorem publicBatchWrapper86_f6224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 71) = a (.wire 22 35) * a (.virt 4110) := by
  have c31797 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31798 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31799 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_17
  simp only [← c31797, ← c31798, ← c31799] at e_498_17
  have hr := e_498_17
  linear_combination hr

theorem publicBatchWrapper86_f6225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 75) = a (.wire 22 35) * a (.virt 4111) := by
  have c31800 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31801 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31802 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_18
  simp only [← c31800, ← c31801, ← c31802] at e_498_18
  have hr := e_498_18
  linear_combination hr

theorem publicBatchWrapper86_f6226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 498 79) = a (.wire 22 35) * a (.virt 4112) := by
  have c31803 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31804 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31805 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_498_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row498 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_498_19
  simp only [← c31803, ← c31804, ← c31805] at e_498_19
  have hr := e_498_19
  linear_combination hr

theorem publicBatchWrapper86_f6227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 3) = a (.wire 22 35) * a (.virt 4113) := by
  have c31806 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31807 := (publicBatchWrapper86_copies993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31808 := (publicBatchWrapper86_copies994 a h).1
  have e_499_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_0
  simp only [← c31806, ← c31807, ← c31808] at e_499_0
  have hr := e_499_0
  linear_combination hr

theorem publicBatchWrapper86_f6228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 7) = a (.wire 22 35) * a (.virt 4114) := by
  have c31809 := (publicBatchWrapper86_copies994 a h).2.1
  have c31810 := (publicBatchWrapper86_copies994 a h).2.2.1
  have c31811 := (publicBatchWrapper86_copies994 a h).2.2.2.1
  have e_499_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_1
  simp only [← c31809, ← c31810, ← c31811] at e_499_1
  have hr := e_499_1
  linear_combination hr

theorem publicBatchWrapper86_f6229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 11) = a (.wire 22 35) * a (.virt 4115) := by
  have c31812 := (publicBatchWrapper86_copies994 a h).2.2.2.2.1
  have c31813 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.1
  have c31814 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.1
  have e_499_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_2
  simp only [← c31812, ← c31813, ← c31814] at e_499_2
  have hr := e_499_2
  linear_combination hr

theorem publicBatchWrapper86_f6230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 15) = a (.wire 22 35) * a (.virt 4116) := by
  have c31815 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.1
  have c31816 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.1
  have c31817 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.1
  have e_499_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_3
  simp only [← c31815, ← c31816, ← c31817] at e_499_3
  have hr := e_499_3
  linear_combination hr

theorem publicBatchWrapper86_f6231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 19) = a (.wire 22 35) * a (.virt 4117) := by
  have c31818 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31819 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31820 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_4
  simp only [← c31818, ← c31819, ← c31820] at e_499_4
  have hr := e_499_4
  linear_combination hr

theorem publicBatchWrapper86_f6232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 23) = a (.wire 22 35) * a (.virt 4118) := by
  have c31821 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31822 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31823 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_5
  simp only [← c31821, ← c31822, ← c31823] at e_499_5
  have hr := e_499_5
  linear_combination hr

theorem publicBatchWrapper86_f6233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 27) = a (.wire 22 35) * a (.virt 4119) := by
  have c31824 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31825 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31826 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_6
  simp only [← c31824, ← c31825, ← c31826] at e_499_6
  have hr := e_499_6
  linear_combination hr

theorem publicBatchWrapper86_f6234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 31) = a (.wire 22 35) * a (.virt 4120) := by
  have c31827 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31828 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31829 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_7
  simp only [← c31827, ← c31828, ← c31829] at e_499_7
  have hr := e_499_7
  linear_combination hr

theorem publicBatchWrapper86_f6235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 35) = a (.wire 22 35) * a (.virt 4121) := by
  have c31830 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31831 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31832 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_8
  simp only [← c31830, ← c31831, ← c31832] at e_499_8
  have hr := e_499_8
  linear_combination hr

theorem publicBatchWrapper86_f6236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 39) = a (.wire 22 35) * a (.virt 4122) := by
  have c31833 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31834 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31835 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_9
  simp only [← c31833, ← c31834, ← c31835] at e_499_9
  have hr := e_499_9
  linear_combination hr

theorem publicBatchWrapper86_f6237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 43) = a (.wire 22 35) * a (.virt 4123) := by
  have c31836 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31837 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31838 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_10
  simp only [← c31836, ← c31837, ← c31838] at e_499_10
  have hr := e_499_10
  linear_combination hr

theorem publicBatchWrapper86_f6238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 47) = a (.wire 22 35) * a (.virt 4124) := by
  have c31839 := (publicBatchWrapper86_copies994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31840 := (publicBatchWrapper86_copies995 a h).1
  have c31841 := (publicBatchWrapper86_copies995 a h).2.1
  have e_499_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_11
  simp only [← c31839, ← c31840, ← c31841] at e_499_11
  have hr := e_499_11
  linear_combination hr

theorem publicBatchWrapper86_f6239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 51) = a (.wire 22 35) * a (.virt 4125) := by
  have c31842 := (publicBatchWrapper86_copies995 a h).2.2.1
  have c31843 := (publicBatchWrapper86_copies995 a h).2.2.2.1
  have c31844 := (publicBatchWrapper86_copies995 a h).2.2.2.2.1
  have e_499_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_12
  simp only [← c31842, ← c31843, ← c31844] at e_499_12
  have hr := e_499_12
  linear_combination hr

theorem publicBatchWrapper86_f6240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 55) = a (.wire 22 35) * a (.virt 4126) := by
  have c31845 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.1
  have c31846 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.1
  have c31847 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.1
  have e_499_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_13
  simp only [← c31845, ← c31846, ← c31847] at e_499_13
  have hr := e_499_13
  linear_combination hr

theorem publicBatchWrapper86_f6241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 59) = a (.wire 22 35) * a (.virt 4127) := by
  have c31848 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.1
  have c31849 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.1
  have c31850 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_499_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_14
  simp only [← c31848, ← c31849, ← c31850] at e_499_14
  have hr := e_499_14
  linear_combination hr

theorem publicBatchWrapper86_f6242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 63) = a (.wire 22 35) * a (.virt 4128) := by
  have c31851 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31852 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31853 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_15
  simp only [← c31851, ← c31852, ← c31853] at e_499_15
  have hr := e_499_15
  linear_combination hr

theorem publicBatchWrapper86_f6243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 67) = a (.wire 22 35) * a (.virt 4129) := by
  have c31854 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31855 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31856 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_16
  simp only [← c31854, ← c31855, ← c31856] at e_499_16
  have hr := e_499_16
  linear_combination hr

theorem publicBatchWrapper86_f6244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 71) = a (.wire 22 35) * a (.virt 4130) := by
  have c31857 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31858 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31859 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_17
  simp only [← c31857, ← c31858, ← c31859] at e_499_17
  have hr := e_499_17
  linear_combination hr

theorem publicBatchWrapper86_f6245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 75) = a (.wire 22 35) * a (.virt 4131) := by
  have c31860 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31861 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31862 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_18
  simp only [← c31860, ← c31861, ← c31862] at e_499_18
  have hr := e_499_18
  linear_combination hr

theorem publicBatchWrapper86_f6246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 499 79) = a (.wire 22 35) * a (.virt 4132) := by
  have c31863 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31864 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31865 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_499_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row499 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_499_19
  simp only [← c31863, ← c31864, ← c31865] at e_499_19
  have hr := e_499_19
  linear_combination hr

theorem publicBatchWrapper86_f6247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 3) = a (.wire 22 35) * a (.virt 4133) := by
  have c31866 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31867 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31868 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_0
  simp only [← c31866, ← c31867, ← c31868] at e_500_0
  have hr := e_500_0
  linear_combination hr

theorem publicBatchWrapper86_f6248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 7) = a (.wire 22 35) * a (.virt 4134) := by
  have c31869 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31870 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31871 := (publicBatchWrapper86_copies995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_500_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_1
  simp only [← c31869, ← c31870, ← c31871] at e_500_1
  have hr := e_500_1
  linear_combination hr

theorem publicBatchWrapper86_f6249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 11) = a (.wire 22 35) * a (.virt 4135) := by
  have c31872 := (publicBatchWrapper86_copies996 a h).1
  have c31873 := (publicBatchWrapper86_copies996 a h).2.1
  have c31874 := (publicBatchWrapper86_copies996 a h).2.2.1
  have e_500_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_2
  simp only [← c31872, ← c31873, ← c31874] at e_500_2
  have hr := e_500_2
  linear_combination hr

theorem publicBatchWrapper86_f6250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 15) = a (.wire 22 35) * a (.virt 4136) := by
  have c31875 := (publicBatchWrapper86_copies996 a h).2.2.2.1
  have c31876 := (publicBatchWrapper86_copies996 a h).2.2.2.2.1
  have c31877 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.1
  have e_500_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_3
  simp only [← c31875, ← c31876, ← c31877] at e_500_3
  have hr := e_500_3
  linear_combination hr

theorem publicBatchWrapper86_f6251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 19) = a (.wire 22 35) * a (.virt 4137) := by
  have c31878 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.1
  have c31879 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.1
  have c31880 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.1
  have e_500_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_4
  simp only [← c31878, ← c31879, ← c31880] at e_500_4
  have hr := e_500_4
  linear_combination hr

theorem publicBatchWrapper86_f6252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 23) = a (.wire 22 35) * a (.virt 4138) := by
  have c31881 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.1
  have c31882 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31883 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_5
  simp only [← c31881, ← c31882, ← c31883] at e_500_5
  have hr := e_500_5
  linear_combination hr

theorem publicBatchWrapper86_f6253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 27) = a (.wire 22 35) * a (.virt 4139) := by
  have c31884 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31885 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31886 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_6
  simp only [← c31884, ← c31885, ← c31886] at e_500_6
  have hr := e_500_6
  linear_combination hr

theorem publicBatchWrapper86_f6254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 31) = a (.wire 22 35) * a (.virt 4140) := by
  have c31887 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31888 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31889 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_7
  simp only [← c31887, ← c31888, ← c31889] at e_500_7
  have hr := e_500_7
  linear_combination hr

theorem publicBatchWrapper86_f6255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 35) = a (.wire 22 35) * a (.virt 4141) := by
  have c31890 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31891 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31892 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_8
  simp only [← c31890, ← c31891, ← c31892] at e_500_8
  have hr := e_500_8
  linear_combination hr

theorem publicBatchWrapper86_f6256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 39) = a (.wire 22 35) * a (.virt 4142) := by
  have c31893 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31894 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31895 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_9
  simp only [← c31893, ← c31894, ← c31895] at e_500_9
  have hr := e_500_9
  linear_combination hr

theorem publicBatchWrapper86_f6257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 43) = a (.wire 22 35) * a (.virt 4143) := by
  have c31896 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31897 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31898 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_10
  simp only [← c31896, ← c31897, ← c31898] at e_500_10
  have hr := e_500_10
  linear_combination hr

theorem publicBatchWrapper86_f6258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 47) = a (.wire 22 35) * a (.virt 4144) := by
  have c31899 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31900 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31901 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_11
  simp only [← c31899, ← c31900, ← c31901] at e_500_11
  have hr := e_500_11
  linear_combination hr

theorem publicBatchWrapper86_f6259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 51) = a (.wire 22 35) * a (.virt 4145) := by
  have c31902 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31903 := (publicBatchWrapper86_copies996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31904 := (publicBatchWrapper86_copies997 a h).1
  have e_500_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_12
  simp only [← c31902, ← c31903, ← c31904] at e_500_12
  have hr := e_500_12
  linear_combination hr

theorem publicBatchWrapper86_f6260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 55) = a (.wire 22 35) * a (.virt 4146) := by
  have c31905 := (publicBatchWrapper86_copies997 a h).2.1
  have c31906 := (publicBatchWrapper86_copies997 a h).2.2.1
  have c31907 := (publicBatchWrapper86_copies997 a h).2.2.2.1
  have e_500_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_13
  simp only [← c31905, ← c31906, ← c31907] at e_500_13
  have hr := e_500_13
  linear_combination hr

theorem publicBatchWrapper86_f6261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 59) = a (.wire 22 35) * a (.virt 4147) := by
  have c31908 := (publicBatchWrapper86_copies997 a h).2.2.2.2.1
  have c31909 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.1
  have c31910 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.1
  have e_500_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_14
  simp only [← c31908, ← c31909, ← c31910] at e_500_14
  have hr := e_500_14
  linear_combination hr

theorem publicBatchWrapper86_f6262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 63) = a (.wire 22 35) * a (.virt 4148) := by
  have c31911 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.1
  have c31912 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.1
  have c31913 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.1
  have e_500_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_15
  simp only [← c31911, ← c31912, ← c31913] at e_500_15
  have hr := e_500_15
  linear_combination hr

theorem publicBatchWrapper86_f6263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 67) = a (.wire 22 35) * a (.virt 4149) := by
  have c31914 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31915 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31916 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_16
  simp only [← c31914, ← c31915, ← c31916] at e_500_16
  have hr := e_500_16
  linear_combination hr

theorem publicBatchWrapper86_f6264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 71) = a (.wire 22 35) * a (.virt 4150) := by
  have c31917 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31918 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31919 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_17
  simp only [← c31917, ← c31918, ← c31919] at e_500_17
  have hr := e_500_17
  linear_combination hr

theorem publicBatchWrapper86_f6265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 75) = a (.wire 22 35) * a (.virt 4151) := by
  have c31920 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31921 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31922 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_18
  simp only [← c31920, ← c31921, ← c31922] at e_500_18
  have hr := e_500_18
  linear_combination hr

theorem publicBatchWrapper86_f6266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 500 79) = a (.wire 22 35) * a (.virt 4152) := by
  have c31923 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31924 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31925 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_500_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row500 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_500_19
  simp only [← c31923, ← c31924, ← c31925] at e_500_19
  have hr := e_500_19
  linear_combination hr

theorem publicBatchWrapper86_f6267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 3) = a (.wire 22 35) * a (.virt 4153) := by
  have c31926 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31927 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31928 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_0
  simp only [← c31926, ← c31927, ← c31928] at e_501_0
  have hr := e_501_0
  linear_combination hr

theorem publicBatchWrapper86_f6268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 7) = a (.wire 22 35) * a (.virt 4154) := by
  have c31929 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31930 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31931 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_1
  simp only [← c31929, ← c31930, ← c31931] at e_501_1
  have hr := e_501_1
  linear_combination hr

theorem publicBatchWrapper86_f6269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 11) = a (.wire 22 35) * a (.virt 4155) := by
  have c31932 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31933 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31934 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_2
  simp only [← c31932, ← c31933, ← c31934] at e_501_2
  have hr := e_501_2
  linear_combination hr

theorem publicBatchWrapper86_f6270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 15) = a (.wire 22 35) * a (.virt 4156) := by
  have c31935 := (publicBatchWrapper86_copies997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c31936 := (publicBatchWrapper86_copies998 a h).1
  have c31937 := (publicBatchWrapper86_copies998 a h).2.1
  have e_501_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_3
  simp only [← c31935, ← c31936, ← c31937] at e_501_3
  have hr := e_501_3
  linear_combination hr

theorem publicBatchWrapper86_f6271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 19) = a (.wire 22 35) * a (.virt 4157) := by
  have c31938 := (publicBatchWrapper86_copies998 a h).2.2.1
  have c31939 := (publicBatchWrapper86_copies998 a h).2.2.2.1
  have c31940 := (publicBatchWrapper86_copies998 a h).2.2.2.2.1
  have e_501_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_4
  simp only [← c31938, ← c31939, ← c31940] at e_501_4
  have hr := e_501_4
  linear_combination hr

theorem publicBatchWrapper86_f6272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 23) = a (.wire 22 35) * a (.virt 4158) := by
  have c31941 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.1
  have c31942 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.1
  have c31943 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.1
  have e_501_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_5
  simp only [← c31941, ← c31942, ← c31943] at e_501_5
  have hr := e_501_5
  linear_combination hr

theorem publicBatchWrapper86_f6273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 27) = a (.wire 22 35) * a (.virt 4159) := by
  have c31944 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.1
  have c31945 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.1
  have c31946 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_501_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_6
  simp only [← c31944, ← c31945, ← c31946] at e_501_6
  have hr := e_501_6
  linear_combination hr

theorem publicBatchWrapper86_f6274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 31) = a (.wire 22 35) * a (.virt 4160) := by
  have c31947 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c31948 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31949 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_7
  simp only [← c31947, ← c31948, ← c31949] at e_501_7
  have hr := e_501_7
  linear_combination hr

theorem publicBatchWrapper86_f6275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 35) = a (.wire 22 35) * a (.virt 4161) := by
  have c31950 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31951 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31952 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_8
  simp only [← c31950, ← c31951, ← c31952] at e_501_8
  have hr := e_501_8
  linear_combination hr

theorem publicBatchWrapper86_f6276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 39) = a (.wire 22 35) * a (.virt 4162) := by
  have c31953 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31954 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31955 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_9
  simp only [← c31953, ← c31954, ← c31955] at e_501_9
  have hr := e_501_9
  linear_combination hr

theorem publicBatchWrapper86_f6277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 43) = a (.wire 22 35) * a (.virt 4163) := by
  have c31956 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31957 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31958 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_10
  simp only [← c31956, ← c31957, ← c31958] at e_501_10
  have hr := e_501_10
  linear_combination hr

theorem publicBatchWrapper86_f6278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 47) = a (.wire 22 35) * a (.virt 4164) := by
  have c31959 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31960 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31961 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_11
  simp only [← c31959, ← c31960, ← c31961] at e_501_11
  have hr := e_501_11
  linear_combination hr

theorem publicBatchWrapper86_f6279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 51) = a (.wire 22 35) * a (.virt 4165) := by
  have c31962 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31963 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31964 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_12
  simp only [← c31962, ← c31963, ← c31964] at e_501_12
  have hr := e_501_12
  linear_combination hr

theorem publicBatchWrapper86_f6280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 55) = a (.wire 22 35) * a (.virt 4166) := by
  have c31965 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31966 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31967 := (publicBatchWrapper86_copies998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_501_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_13
  simp only [← c31965, ← c31966, ← c31967] at e_501_13
  have hr := e_501_13
  linear_combination hr

theorem publicBatchWrapper86_f6281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 59) = a (.wire 22 35) * a (.virt 4167) := by
  have c31968 := (publicBatchWrapper86_copies999 a h).1
  have c31969 := (publicBatchWrapper86_copies999 a h).2.1
  have c31970 := (publicBatchWrapper86_copies999 a h).2.2.1
  have e_501_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_14
  simp only [← c31968, ← c31969, ← c31970] at e_501_14
  have hr := e_501_14
  linear_combination hr

theorem publicBatchWrapper86_f6282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 63) = a (.wire 22 35) * a (.virt 4168) := by
  have c31971 := (publicBatchWrapper86_copies999 a h).2.2.2.1
  have c31972 := (publicBatchWrapper86_copies999 a h).2.2.2.2.1
  have c31973 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.1
  have e_501_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_15
  simp only [← c31971, ← c31972, ← c31973] at e_501_15
  have hr := e_501_15
  linear_combination hr

theorem publicBatchWrapper86_f6283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 67) = a (.wire 22 35) * a (.virt 4169) := by
  have c31974 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.1
  have c31975 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.1
  have c31976 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.1
  have e_501_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_16
  simp only [← c31974, ← c31975, ← c31976] at e_501_16
  have hr := e_501_16
  linear_combination hr

theorem publicBatchWrapper86_f6284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 71) = a (.wire 22 71) * a (.virt 4210) := by
  have c31977 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.1
  have c31978 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.1
  have c31979 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_17
  simp only [← c31977, ← c31978, ← c31979] at e_501_17
  have hr := e_501_17
  linear_combination hr

theorem publicBatchWrapper86_f6285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 75) = a (.wire 22 71) * a (.virt 4211) := by
  have c31980 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31981 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31982 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_18
  simp only [← c31980, ← c31981, ← c31982] at e_501_18
  have hr := e_501_18
  linear_combination hr

theorem publicBatchWrapper86_f6286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 501 79) = a (.wire 22 71) * a (.virt 4212) := by
  have c31983 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31984 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31985 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_501_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row501 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_501_19
  simp only [← c31983, ← c31984, ← c31985] at e_501_19
  have hr := e_501_19
  linear_combination hr

theorem publicBatchWrapper86_f6287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 3) = a (.wire 22 71) * a (.virt 4213) := by
  have c31986 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31987 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31988 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_0
  simp only [← c31986, ← c31987, ← c31988] at e_502_0
  have hr := e_502_0
  linear_combination hr

theorem publicBatchWrapper86_f6288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 7) = a (.wire 22 71) * a (.virt 4214) := by
  have c31989 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31990 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31991 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_1
  simp only [← c31989, ← c31990, ← c31991] at e_502_1
  have hr := e_502_1
  linear_combination hr

theorem publicBatchWrapper86_f6289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 11) = a (.wire 22 71) * a (.virt 4215) := by
  have c31992 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31993 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31994 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_2
  simp only [← c31992, ← c31993, ← c31994] at e_502_2
  have hr := e_502_2
  linear_combination hr

theorem publicBatchWrapper86_f6290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 15) = a (.wire 22 71) * a (.virt 4216) := by
  have c31995 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31996 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31997 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_3
  simp only [← c31995, ← c31996, ← c31997] at e_502_3
  have hr := e_502_3
  linear_combination hr

theorem publicBatchWrapper86_f6291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 19) = a (.wire 22 71) * a (.virt 4217) := by
  have c31998 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c31999 := (publicBatchWrapper86_copies999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32000 := (publicBatchWrapper86_copies1000 a h).1
  have e_502_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_4
  simp only [← c31998, ← c31999, ← c32000] at e_502_4
  have hr := e_502_4
  linear_combination hr

theorem publicBatchWrapper86_f6292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 23) = a (.wire 22 71) * a (.virt 4218) := by
  have c32001 := (publicBatchWrapper86_copies1000 a h).2.1
  have c32002 := (publicBatchWrapper86_copies1000 a h).2.2.1
  have c32003 := (publicBatchWrapper86_copies1000 a h).2.2.2.1
  have e_502_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_5
  simp only [← c32001, ← c32002, ← c32003] at e_502_5
  have hr := e_502_5
  linear_combination hr

theorem publicBatchWrapper86_f6293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 27) = a (.wire 22 71) * a (.virt 4219) := by
  have c32004 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.1
  have c32005 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.1
  have c32006 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.1
  have e_502_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_6
  simp only [← c32004, ← c32005, ← c32006] at e_502_6
  have hr := e_502_6
  linear_combination hr

theorem publicBatchWrapper86_f6294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 31) = a (.wire 22 71) * a (.virt 4220) := by
  have c32007 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.1
  have c32008 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.1
  have c32009 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.1
  have e_502_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_7
  simp only [← c32007, ← c32008, ← c32009] at e_502_7
  have hr := e_502_7
  linear_combination hr

theorem publicBatchWrapper86_f6295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 35) = a (.wire 22 71) * a (.virt 4221) := by
  have c32010 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32011 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32012 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_8
  simp only [← c32010, ← c32011, ← c32012] at e_502_8
  have hr := e_502_8
  linear_combination hr

theorem publicBatchWrapper86_f6296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 39) = a (.wire 22 71) * a (.virt 4222) := by
  have c32013 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32014 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32015 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_9
  simp only [← c32013, ← c32014, ← c32015] at e_502_9
  have hr := e_502_9
  linear_combination hr

theorem publicBatchWrapper86_f6297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 43) = a (.wire 22 71) * a (.virt 4223) := by
  have c32016 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32017 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32018 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_10
  simp only [← c32016, ← c32017, ← c32018] at e_502_10
  have hr := e_502_10
  linear_combination hr

theorem publicBatchWrapper86_f6298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 47) = a (.wire 22 71) * a (.virt 4224) := by
  have c32019 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32020 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32021 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_11
  simp only [← c32019, ← c32020, ← c32021] at e_502_11
  have hr := e_502_11
  linear_combination hr

theorem publicBatchWrapper86_f6299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 51) = a (.wire 22 71) * a (.virt 4225) := by
  have c32022 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32023 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32024 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_12
  simp only [← c32022, ← c32023, ← c32024] at e_502_12
  have hr := e_502_12
  linear_combination hr

theorem publicBatchWrapper86_f6300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 55) = a (.wire 22 71) * a (.virt 4226) := by
  have c32025 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32026 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32027 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_13
  simp only [← c32025, ← c32026, ← c32027] at e_502_13
  have hr := e_502_13
  linear_combination hr

theorem publicBatchWrapper86_f6301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 59) = a (.wire 22 71) * a (.virt 4227) := by
  have c32028 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32029 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32030 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_14
  simp only [← c32028, ← c32029, ← c32030] at e_502_14
  have hr := e_502_14
  linear_combination hr

theorem publicBatchWrapper86_f6302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 63) = a (.wire 22 71) * a (.virt 4228) := by
  have c32031 := (publicBatchWrapper86_copies1000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32032 := (publicBatchWrapper86_copies1001 a h).1
  have c32033 := (publicBatchWrapper86_copies1001 a h).2.1
  have e_502_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_15
  simp only [← c32031, ← c32032, ← c32033] at e_502_15
  have hr := e_502_15
  linear_combination hr

theorem publicBatchWrapper86_f6303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 67) = a (.wire 22 71) * a (.virt 4229) := by
  have c32034 := (publicBatchWrapper86_copies1001 a h).2.2.1
  have c32035 := (publicBatchWrapper86_copies1001 a h).2.2.2.1
  have c32036 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.1
  have e_502_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_16
  simp only [← c32034, ← c32035, ← c32036] at e_502_16
  have hr := e_502_16
  linear_combination hr

theorem publicBatchWrapper86_f6304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 71) = a (.wire 22 71) * a (.virt 4230) := by
  have c32037 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.1
  have c32038 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.1
  have c32039 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.1
  have e_502_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_17
  simp only [← c32037, ← c32038, ← c32039] at e_502_17
  have hr := e_502_17
  linear_combination hr

theorem publicBatchWrapper86_f6305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 75) = a (.wire 22 71) * a (.virt 4231) := by
  have c32040 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.1
  have c32041 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.1
  have c32042 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_502_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_18
  simp only [← c32040, ← c32041, ← c32042] at e_502_18
  have hr := e_502_18
  linear_combination hr

theorem publicBatchWrapper86_f6306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 502 79) = a (.wire 22 71) * a (.virt 4232) := by
  have c32043 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32044 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32045 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_502_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row502 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_502_19
  simp only [← c32043, ← c32044, ← c32045] at e_502_19
  have hr := e_502_19
  linear_combination hr

theorem publicBatchWrapper86_f6307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 3) = a (.wire 22 71) * a (.virt 4233) := by
  have c32046 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32047 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32048 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_0
  simp only [← c32046, ← c32047, ← c32048] at e_503_0
  have hr := e_503_0
  linear_combination hr

theorem publicBatchWrapper86_f6308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 7) = a (.wire 22 71) * a (.virt 4234) := by
  have c32049 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32050 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32051 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_1
  simp only [← c32049, ← c32050, ← c32051] at e_503_1
  have hr := e_503_1
  linear_combination hr

theorem publicBatchWrapper86_f6309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 11) = a (.wire 22 71) * a (.virt 4235) := by
  have c32052 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32053 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32054 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_2
  simp only [← c32052, ← c32053, ← c32054] at e_503_2
  have hr := e_503_2
  linear_combination hr

theorem publicBatchWrapper86_f6310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 15) = a (.wire 22 71) * a (.virt 4236) := by
  have c32055 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32056 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32057 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_3
  simp only [← c32055, ← c32056, ← c32057] at e_503_3
  have hr := e_503_3
  linear_combination hr

theorem publicBatchWrapper86_f6311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 19) = a (.wire 22 71) * a (.virt 4237) := by
  have c32058 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32059 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32060 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_4
  simp only [← c32058, ← c32059, ← c32060] at e_503_4
  have hr := e_503_4
  linear_combination hr

theorem publicBatchWrapper86_f6312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 23) = a (.wire 22 71) * a (.virt 4238) := by
  have c32061 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32062 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32063 := (publicBatchWrapper86_copies1001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_503_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_5
  simp only [← c32061, ← c32062, ← c32063] at e_503_5
  have hr := e_503_5
  linear_combination hr

theorem publicBatchWrapper86_f6313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 27) = a (.wire 22 71) * a (.virt 4239) := by
  have c32064 := (publicBatchWrapper86_copies1002 a h).1
  have c32065 := (publicBatchWrapper86_copies1002 a h).2.1
  have c32066 := (publicBatchWrapper86_copies1002 a h).2.2.1
  have e_503_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_6
  simp only [← c32064, ← c32065, ← c32066] at e_503_6
  have hr := e_503_6
  linear_combination hr

theorem publicBatchWrapper86_f6314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 31) = a (.wire 22 71) * a (.virt 4240) := by
  have c32067 := (publicBatchWrapper86_copies1002 a h).2.2.2.1
  have c32068 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.1
  have c32069 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.1
  have e_503_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_7
  simp only [← c32067, ← c32068, ← c32069] at e_503_7
  have hr := e_503_7
  linear_combination hr

theorem publicBatchWrapper86_f6315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 35) = a (.wire 22 71) * a (.virt 4241) := by
  have c32070 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.1
  have c32071 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.1
  have c32072 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.1
  have e_503_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_8
  simp only [← c32070, ← c32071, ← c32072] at e_503_8
  have hr := e_503_8
  linear_combination hr

theorem publicBatchWrapper86_f6316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 39) = a (.wire 22 71) * a (.virt 4242) := by
  have c32073 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.1
  have c32074 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32075 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_9
  simp only [← c32073, ← c32074, ← c32075] at e_503_9
  have hr := e_503_9
  linear_combination hr

theorem publicBatchWrapper86_f6317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 43) = a (.wire 22 71) * a (.virt 4243) := by
  have c32076 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32077 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32078 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_10
  simp only [← c32076, ← c32077, ← c32078] at e_503_10
  have hr := e_503_10
  linear_combination hr

theorem publicBatchWrapper86_f6318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 47) = a (.wire 22 71) * a (.virt 4244) := by
  have c32079 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32080 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32081 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_11
  simp only [← c32079, ← c32080, ← c32081] at e_503_11
  have hr := e_503_11
  linear_combination hr

theorem publicBatchWrapper86_f6319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 51) = a (.wire 22 71) * a (.virt 4245) := by
  have c32082 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32083 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32084 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_12
  simp only [← c32082, ← c32083, ← c32084] at e_503_12
  have hr := e_503_12
  linear_combination hr

theorem publicBatchWrapper86_f6320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 55) = a (.wire 22 71) * a (.virt 4246) := by
  have c32085 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32086 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32087 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_13
  simp only [← c32085, ← c32086, ← c32087] at e_503_13
  have hr := e_503_13
  linear_combination hr

theorem publicBatchWrapper86_f6321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 59) = a (.wire 22 71) * a (.virt 4247) := by
  have c32088 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32089 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32090 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_14
  simp only [← c32088, ← c32089, ← c32090] at e_503_14
  have hr := e_503_14
  linear_combination hr

theorem publicBatchWrapper86_f6322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 63) = a (.wire 22 71) * a (.virt 4248) := by
  have c32091 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32092 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32093 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_503_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_15
  simp only [← c32091, ← c32092, ← c32093] at e_503_15
  have hr := e_503_15
  linear_combination hr

theorem publicBatchWrapper86_f6323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 67) = a (.wire 22 71) * a (.virt 4249) := by
  have c32094 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32095 := (publicBatchWrapper86_copies1002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32096 := (publicBatchWrapper86_copies1003 a h).1
  have e_503_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_16
  simp only [← c32094, ← c32095, ← c32096] at e_503_16
  have hr := e_503_16
  linear_combination hr

theorem publicBatchWrapper86_f6324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 71) = a (.wire 22 71) * a (.virt 4250) := by
  have c32097 := (publicBatchWrapper86_copies1003 a h).2.1
  have c32098 := (publicBatchWrapper86_copies1003 a h).2.2.1
  have c32099 := (publicBatchWrapper86_copies1003 a h).2.2.2.1
  have e_503_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_17
  simp only [← c32097, ← c32098, ← c32099] at e_503_17
  have hr := e_503_17
  linear_combination hr

theorem publicBatchWrapper86_f6325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 75) = a (.wire 22 71) * a (.virt 4251) := by
  have c32100 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.1
  have c32101 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.1
  have c32102 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.1
  have e_503_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_18
  simp only [← c32100, ← c32101, ← c32102] at e_503_18
  have hr := e_503_18
  linear_combination hr

theorem publicBatchWrapper86_f6326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 503 79) = a (.wire 22 71) * a (.virt 4252) := by
  have c32103 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.1
  have c32104 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.1
  have c32105 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.1
  have e_503_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row503 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_503_19
  simp only [← c32103, ← c32104, ← c32105] at e_503_19
  have hr := e_503_19
  linear_combination hr

theorem publicBatchWrapper86_f6327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 3) = a (.wire 22 71) * a (.virt 4253) := by
  have c32106 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32107 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32108 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_0
  simp only [← c32106, ← c32107, ← c32108] at e_504_0
  have hr := e_504_0
  linear_combination hr

theorem publicBatchWrapper86_f6328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 7) = a (.wire 22 71) * a (.virt 4254) := by
  have c32109 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32110 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32111 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_1
  simp only [← c32109, ← c32110, ← c32111] at e_504_1
  have hr := e_504_1
  linear_combination hr

theorem publicBatchWrapper86_f6329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 11) = a (.wire 22 71) * a (.virt 4255) := by
  have c32112 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32113 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32114 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_2
  simp only [← c32112, ← c32113, ← c32114] at e_504_2
  have hr := e_504_2
  linear_combination hr

theorem publicBatchWrapper86_f6330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 15) = a (.wire 22 71) * a (.virt 4256) := by
  have c32115 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32116 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32117 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_3
  simp only [← c32115, ← c32116, ← c32117] at e_504_3
  have hr := e_504_3
  linear_combination hr

theorem publicBatchWrapper86_f6331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 19) = a (.wire 22 71) * a (.virt 4257) := by
  have c32118 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32119 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32120 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_4
  simp only [← c32118, ← c32119, ← c32120] at e_504_4
  have hr := e_504_4
  linear_combination hr

theorem publicBatchWrapper86_f6332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 23) = a (.wire 22 71) * a (.virt 4258) := by
  have c32121 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32122 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32123 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_5
  simp only [← c32121, ← c32122, ← c32123] at e_504_5
  have hr := e_504_5
  linear_combination hr

theorem publicBatchWrapper86_f6333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 27) = a (.wire 22 71) * a (.virt 4259) := by
  have c32124 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32125 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32126 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_6
  simp only [← c32124, ← c32125, ← c32126] at e_504_6
  have hr := e_504_6
  linear_combination hr

theorem publicBatchWrapper86_f6334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 31) = a (.wire 22 71) * a (.virt 4260) := by
  have c32127 := (publicBatchWrapper86_copies1003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32128 := (publicBatchWrapper86_copies1004 a h).1
  have c32129 := (publicBatchWrapper86_copies1004 a h).2.1
  have e_504_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_7
  simp only [← c32127, ← c32128, ← c32129] at e_504_7
  have hr := e_504_7
  linear_combination hr

theorem publicBatchWrapper86_f6335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 35) = a (.wire 22 71) * a (.virt 4261) := by
  have c32130 := (publicBatchWrapper86_copies1004 a h).2.2.1
  have c32131 := (publicBatchWrapper86_copies1004 a h).2.2.2.1
  have c32132 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.1
  have e_504_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_8
  simp only [← c32130, ← c32131, ← c32132] at e_504_8
  have hr := e_504_8
  linear_combination hr

theorem publicBatchWrapper86_f6336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 39) = a (.wire 22 71) * a (.virt 4262) := by
  have c32133 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.1
  have c32134 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.1
  have c32135 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.1
  have e_504_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_9
  simp only [← c32133, ← c32134, ← c32135] at e_504_9
  have hr := e_504_9
  linear_combination hr

theorem publicBatchWrapper86_f6337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 43) = a (.wire 22 71) * a (.virt 4263) := by
  have c32136 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.1
  have c32137 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.1
  have c32138 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_504_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_10
  simp only [← c32136, ← c32137, ← c32138] at e_504_10
  have hr := e_504_10
  linear_combination hr

theorem publicBatchWrapper86_f6338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 47) = a (.wire 22 71) * a (.virt 4264) := by
  have c32139 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32140 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32141 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_11
  simp only [← c32139, ← c32140, ← c32141] at e_504_11
  have hr := e_504_11
  linear_combination hr

theorem publicBatchWrapper86_f6339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 51) = a (.wire 22 71) * a (.virt 4265) := by
  have c32142 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32143 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32144 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_12
  simp only [← c32142, ← c32143, ← c32144] at e_504_12
  have hr := e_504_12
  linear_combination hr

theorem publicBatchWrapper86_f6340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 55) = a (.wire 22 71) * a (.virt 4266) := by
  have c32145 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32146 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32147 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_13
  simp only [← c32145, ← c32146, ← c32147] at e_504_13
  have hr := e_504_13
  linear_combination hr

theorem publicBatchWrapper86_f6341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 59) = a (.wire 22 71) * a (.virt 4267) := by
  have c32148 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32149 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32150 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_14
  simp only [← c32148, ← c32149, ← c32150] at e_504_14
  have hr := e_504_14
  linear_combination hr

theorem publicBatchWrapper86_f6342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 63) = a (.wire 22 71) * a (.virt 4268) := by
  have c32151 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32152 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32153 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_15
  simp only [← c32151, ← c32152, ← c32153] at e_504_15
  have hr := e_504_15
  linear_combination hr

theorem publicBatchWrapper86_f6343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 67) = a (.wire 22 71) * a (.virt 4269) := by
  have c32154 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32155 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32156 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_504_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_16
  simp only [← c32154, ← c32155, ← c32156] at e_504_16
  have hr := e_504_16
  linear_combination hr

theorem publicBatchWrapper86_f6344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 71) = a (.wire 22 71) * a (.virt 4270) := by
  have c32157 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32158 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32159 := (publicBatchWrapper86_copies1004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_504_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_17
  simp only [← c32157, ← c32158, ← c32159] at e_504_17
  have hr := e_504_17
  linear_combination hr

theorem publicBatchWrapper86_f6345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 75) = a (.wire 22 71) * a (.virt 4271) := by
  have c32160 := (publicBatchWrapper86_copies1005 a h).1
  have c32161 := (publicBatchWrapper86_copies1005 a h).2.1
  have c32162 := (publicBatchWrapper86_copies1005 a h).2.2.1
  have e_504_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_18
  simp only [← c32160, ← c32161, ← c32162] at e_504_18
  have hr := e_504_18
  linear_combination hr

theorem publicBatchWrapper86_f6346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 504 79) = a (.wire 22 71) * a (.virt 4272) := by
  have c32163 := (publicBatchWrapper86_copies1005 a h).2.2.2.1
  have c32164 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.1
  have c32165 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.1
  have e_504_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row504 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_504_19
  simp only [← c32163, ← c32164, ← c32165] at e_504_19
  have hr := e_504_19
  linear_combination hr

theorem publicBatchWrapper86_f6347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 3) = a (.wire 22 71) * a (.virt 4273) := by
  have c32166 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.1
  have c32167 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.1
  have c32168 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.1
  have e_505_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_0
  simp only [← c32166, ← c32167, ← c32168] at e_505_0
  have hr := e_505_0
  linear_combination hr

theorem publicBatchWrapper86_f6348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 7) = a (.wire 22 71) * a (.virt 4274) := by
  have c32169 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.1
  have c32170 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32171 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_1
  simp only [← c32169, ← c32170, ← c32171] at e_505_1
  have hr := e_505_1
  linear_combination hr

theorem publicBatchWrapper86_f6349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 11) = a (.wire 22 71) * a (.virt 4275) := by
  have c32172 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32173 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32174 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_2
  simp only [← c32172, ← c32173, ← c32174] at e_505_2
  have hr := e_505_2
  linear_combination hr

theorem publicBatchWrapper86_f6350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 15) = a (.wire 22 71) * a (.virt 4276) := by
  have c32175 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32176 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32177 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_3
  simp only [← c32175, ← c32176, ← c32177] at e_505_3
  have hr := e_505_3
  linear_combination hr

theorem publicBatchWrapper86_f6351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 19) = a (.wire 22 71) * a (.virt 4277) := by
  have c32178 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32179 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32180 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_4
  simp only [← c32178, ← c32179, ← c32180] at e_505_4
  have hr := e_505_4
  linear_combination hr

theorem publicBatchWrapper86_f6352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 23) = a (.wire 22 71) * a (.virt 4278) := by
  have c32181 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32182 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32183 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_5
  simp only [← c32181, ← c32182, ← c32183] at e_505_5
  have hr := e_505_5
  linear_combination hr

theorem publicBatchWrapper86_f6353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 27) = a (.wire 22 71) * a (.virt 4279) := by
  have c32184 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32185 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32186 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_6
  simp only [← c32184, ← c32185, ← c32186] at e_505_6
  have hr := e_505_6
  linear_combination hr

theorem publicBatchWrapper86_f6354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 31) = a (.wire 22 71) * a (.virt 4280) := by
  have c32187 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32188 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32189 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_7
  simp only [← c32187, ← c32188, ← c32189] at e_505_7
  have hr := e_505_7
  linear_combination hr

theorem publicBatchWrapper86_f6355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 35) = a (.wire 22 71) * a (.virt 4281) := by
  have c32190 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32191 := (publicBatchWrapper86_copies1005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32192 := (publicBatchWrapper86_copies1006 a h).1
  have e_505_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_8
  simp only [← c32190, ← c32191, ← c32192] at e_505_8
  have hr := e_505_8
  linear_combination hr

theorem publicBatchWrapper86_f6356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 39) = a (.wire 22 71) * a (.virt 4282) := by
  have c32193 := (publicBatchWrapper86_copies1006 a h).2.1
  have c32194 := (publicBatchWrapper86_copies1006 a h).2.2.1
  have c32195 := (publicBatchWrapper86_copies1006 a h).2.2.2.1
  have e_505_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_9
  simp only [← c32193, ← c32194, ← c32195] at e_505_9
  have hr := e_505_9
  linear_combination hr

theorem publicBatchWrapper86_f6357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 43) = a (.wire 22 71) * a (.virt 4283) := by
  have c32196 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.1
  have c32197 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.1
  have c32198 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.1
  have e_505_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_10
  simp only [← c32196, ← c32197, ← c32198] at e_505_10
  have hr := e_505_10
  linear_combination hr

theorem publicBatchWrapper86_f6358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 47) = a (.wire 22 71) * a (.virt 4284) := by
  have c32199 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.1
  have c32200 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.1
  have c32201 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.1
  have e_505_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_11
  simp only [← c32199, ← c32200, ← c32201] at e_505_11
  have hr := e_505_11
  linear_combination hr

theorem publicBatchWrapper86_f6359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 51) = a (.wire 22 71) * a (.virt 4285) := by
  have c32202 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32203 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32204 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_12
  simp only [← c32202, ← c32203, ← c32204] at e_505_12
  have hr := e_505_12
  linear_combination hr

theorem publicBatchWrapper86_f6360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 55) = a (.wire 22 71) * a (.virt 4286) := by
  have c32205 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32206 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32207 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_13
  simp only [← c32205, ← c32206, ← c32207] at e_505_13
  have hr := e_505_13
  linear_combination hr

theorem publicBatchWrapper86_f6361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 59) = a (.wire 22 71) * a (.virt 4287) := by
  have c32208 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32209 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32210 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_14
  simp only [← c32208, ← c32209, ← c32210] at e_505_14
  have hr := e_505_14
  linear_combination hr

theorem publicBatchWrapper86_f6362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 63) = a (.wire 22 71) * a (.virt 4288) := by
  have c32211 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32212 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32213 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_15
  simp only [← c32211, ← c32212, ← c32213] at e_505_15
  have hr := e_505_15
  linear_combination hr

theorem publicBatchWrapper86_f6363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 67) = a (.wire 22 71) * a (.virt 4289) := by
  have c32214 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32215 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32216 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_16
  simp only [← c32214, ← c32215, ← c32216] at e_505_16
  have hr := e_505_16
  linear_combination hr

theorem publicBatchWrapper86_f6364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 71) = a (.wire 22 71) * a (.virt 4290) := by
  have c32217 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32218 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32219 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_17
  simp only [← c32217, ← c32218, ← c32219] at e_505_17
  have hr := e_505_17
  linear_combination hr

theorem publicBatchWrapper86_f6365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 75) = a (.wire 22 71) * a (.virt 4291) := by
  have c32220 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32221 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32222 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_505_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_18
  simp only [← c32220, ← c32221, ← c32222] at e_505_18
  have hr := e_505_18
  linear_combination hr

theorem publicBatchWrapper86_f6366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 505 79) = a (.wire 22 71) * a (.virt 4292) := by
  have c32223 := (publicBatchWrapper86_copies1006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32224 := (publicBatchWrapper86_copies1007 a h).1
  have c32225 := (publicBatchWrapper86_copies1007 a h).2.1
  have e_505_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row505 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_505_19
  simp only [← c32223, ← c32224, ← c32225] at e_505_19
  have hr := e_505_19
  linear_combination hr

theorem publicBatchWrapper86_f6367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 3) = a (.wire 22 71) * a (.virt 4293) := by
  have c32226 := (publicBatchWrapper86_copies1007 a h).2.2.1
  have c32227 := (publicBatchWrapper86_copies1007 a h).2.2.2.1
  have c32228 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.1
  have e_506_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_0
  simp only [← c32226, ← c32227, ← c32228] at e_506_0
  have hr := e_506_0
  linear_combination hr

theorem publicBatchWrapper86_f6368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 7) = a (.wire 22 71) * a (.virt 4294) := by
  have c32229 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.1
  have c32230 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.1
  have c32231 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.1
  have e_506_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_1
  simp only [← c32229, ← c32230, ← c32231] at e_506_1
  have hr := e_506_1
  linear_combination hr

theorem publicBatchWrapper86_f6369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 11) = a (.wire 22 71) * a (.virt 4295) := by
  have c32232 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.1
  have c32233 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.1
  have c32234 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_506_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_2
  simp only [← c32232, ← c32233, ← c32234] at e_506_2
  have hr := e_506_2
  linear_combination hr

theorem publicBatchWrapper86_f6370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 15) = a (.wire 22 71) * a (.virt 4296) := by
  have c32235 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32236 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32237 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_3
  simp only [← c32235, ← c32236, ← c32237] at e_506_3
  have hr := e_506_3
  linear_combination hr

theorem publicBatchWrapper86_f6371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 19) = a (.wire 22 71) * a (.virt 4297) := by
  have c32238 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32239 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32240 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_4
  simp only [← c32238, ← c32239, ← c32240] at e_506_4
  have hr := e_506_4
  linear_combination hr

theorem publicBatchWrapper86_f6372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 23) = a (.wire 22 71) * a (.virt 4298) := by
  have c32241 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32242 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32243 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_5
  simp only [← c32241, ← c32242, ← c32243] at e_506_5
  have hr := e_506_5
  linear_combination hr

theorem publicBatchWrapper86_f6373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 27) = a (.wire 22 71) * a (.virt 4299) := by
  have c32244 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32245 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32246 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_6
  simp only [← c32244, ← c32245, ← c32246] at e_506_6
  have hr := e_506_6
  linear_combination hr

theorem publicBatchWrapper86_f6374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 31) = a (.wire 22 71) * a (.virt 4300) := by
  have c32247 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32248 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32249 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_7
  simp only [← c32247, ← c32248, ← c32249] at e_506_7
  have hr := e_506_7
  linear_combination hr

theorem publicBatchWrapper86_f6375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 35) = a (.wire 22 71) * a (.virt 4301) := by
  have c32250 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32251 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32252 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_8
  simp only [← c32250, ← c32251, ← c32252] at e_506_8
  have hr := e_506_8
  linear_combination hr

theorem publicBatchWrapper86_f6376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 39) = a (.wire 22 71) * a (.virt 4302) := by
  have c32253 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32254 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32255 := (publicBatchWrapper86_copies1007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_506_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_9
  simp only [← c32253, ← c32254, ← c32255] at e_506_9
  have hr := e_506_9
  linear_combination hr

theorem publicBatchWrapper86_f6377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 43) = a (.wire 22 71) * a (.virt 4303) := by
  have c32256 := (publicBatchWrapper86_copies1008 a h).1
  have c32257 := (publicBatchWrapper86_copies1008 a h).2.1
  have c32258 := (publicBatchWrapper86_copies1008 a h).2.2.1
  have e_506_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_10
  simp only [← c32256, ← c32257, ← c32258] at e_506_10
  have hr := e_506_10
  linear_combination hr

theorem publicBatchWrapper86_f6378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 47) = a (.wire 22 71) * a (.virt 4304) := by
  have c32259 := (publicBatchWrapper86_copies1008 a h).2.2.2.1
  have c32260 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.1
  have c32261 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.1
  have e_506_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_11
  simp only [← c32259, ← c32260, ← c32261] at e_506_11
  have hr := e_506_11
  linear_combination hr

theorem publicBatchWrapper86_f6379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 51) = a (.wire 22 71) * a (.virt 4305) := by
  have c32262 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.1
  have c32263 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.1
  have c32264 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.1
  have e_506_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_12
  simp only [← c32262, ← c32263, ← c32264] at e_506_12
  have hr := e_506_12
  linear_combination hr

theorem publicBatchWrapper86_f6380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 55) = a (.wire 22 71) * a (.virt 4306) := by
  have c32265 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.1
  have c32266 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32267 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_13
  simp only [← c32265, ← c32266, ← c32267] at e_506_13
  have hr := e_506_13
  linear_combination hr

theorem publicBatchWrapper86_f6381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 59) = a (.wire 22 71) * a (.virt 4307) := by
  have c32268 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32269 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32270 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_14
  simp only [← c32268, ← c32269, ← c32270] at e_506_14
  have hr := e_506_14
  linear_combination hr

theorem publicBatchWrapper86_f6382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 63) = a (.wire 22 71) * a (.virt 4308) := by
  have c32271 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32272 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32273 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_15
  simp only [← c32271, ← c32272, ← c32273] at e_506_15
  have hr := e_506_15
  linear_combination hr

theorem publicBatchWrapper86_f6383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 67) = a (.wire 22 71) * a (.virt 4309) := by
  have c32274 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32275 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32276 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_16
  simp only [← c32274, ← c32275, ← c32276] at e_506_16
  have hr := e_506_16
  linear_combination hr

theorem publicBatchWrapper86_f6384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 71) = a (.wire 22 71) * a (.virt 4310) := by
  have c32277 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32278 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32279 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_17
  simp only [← c32277, ← c32278, ← c32279] at e_506_17
  have hr := e_506_17
  linear_combination hr

theorem publicBatchWrapper86_f6385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 75) = a (.wire 22 71) * a (.virt 4311) := by
  have c32280 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32281 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32282 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_18
  simp only [← c32280, ← c32281, ← c32282] at e_506_18
  have hr := e_506_18
  linear_combination hr

theorem publicBatchWrapper86_f6386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 506 79) = a (.wire 22 71) * a (.virt 4312) := by
  have c32283 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32284 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32285 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_506_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row506 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_506_19
  simp only [← c32283, ← c32284, ← c32285] at e_506_19
  have hr := e_506_19
  linear_combination hr

theorem publicBatchWrapper86_f6387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 3) = a (.wire 22 71) * a (.virt 4313) := by
  have c32286 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32287 := (publicBatchWrapper86_copies1008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32288 := (publicBatchWrapper86_copies1009 a h).1
  have e_507_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_0
  simp only [← c32286, ← c32287, ← c32288] at e_507_0
  have hr := e_507_0
  linear_combination hr

theorem publicBatchWrapper86_f6388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 7) = a (.wire 22 71) * a (.virt 4314) := by
  have c32289 := (publicBatchWrapper86_copies1009 a h).2.1
  have c32290 := (publicBatchWrapper86_copies1009 a h).2.2.1
  have c32291 := (publicBatchWrapper86_copies1009 a h).2.2.2.1
  have e_507_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_1
  simp only [← c32289, ← c32290, ← c32291] at e_507_1
  have hr := e_507_1
  linear_combination hr

theorem publicBatchWrapper86_f6389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 11) = a (.wire 22 71) * a (.virt 4315) := by
  have c32292 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.1
  have c32293 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.1
  have c32294 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.1
  have e_507_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_2
  simp only [← c32292, ← c32293, ← c32294] at e_507_2
  have hr := e_507_2
  linear_combination hr

theorem publicBatchWrapper86_f6390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 15) = a (.wire 22 71) * a (.virt 4316) := by
  have c32295 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.1
  have c32296 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.1
  have c32297 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.1
  have e_507_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_3
  simp only [← c32295, ← c32296, ← c32297] at e_507_3
  have hr := e_507_3
  linear_combination hr

theorem publicBatchWrapper86_f6391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 19) = a (.wire 22 71) * a (.virt 4317) := by
  have c32298 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32299 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32300 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_4
  simp only [← c32298, ← c32299, ← c32300] at e_507_4
  have hr := e_507_4
  linear_combination hr

theorem publicBatchWrapper86_f6392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 23) = a (.wire 22 71) * a (.virt 4318) := by
  have c32301 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32302 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32303 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_5
  simp only [← c32301, ← c32302, ← c32303] at e_507_5
  have hr := e_507_5
  linear_combination hr

theorem publicBatchWrapper86_f6393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 27) = a (.wire 22 71) * a (.virt 4319) := by
  have c32304 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32305 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32306 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_6
  simp only [← c32304, ← c32305, ← c32306] at e_507_6
  have hr := e_507_6
  linear_combination hr

theorem publicBatchWrapper86_f6394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 31) = a (.wire 22 71) * a (.virt 4320) := by
  have c32307 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32308 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32309 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_7
  simp only [← c32307, ← c32308, ← c32309] at e_507_7
  have hr := e_507_7
  linear_combination hr

theorem publicBatchWrapper86_f6395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 35) = a (.wire 22 71) * a (.virt 4321) := by
  have c32310 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32311 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32312 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_8
  simp only [← c32310, ← c32311, ← c32312] at e_507_8
  have hr := e_507_8
  linear_combination hr

theorem publicBatchWrapper86_f6396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 39) = a (.wire 22 71) * a (.virt 4322) := by
  have c32313 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32314 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32315 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_9
  simp only [← c32313, ← c32314, ← c32315] at e_507_9
  have hr := e_507_9
  linear_combination hr

theorem publicBatchWrapper86_f6397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 43) = a (.wire 22 71) * a (.virt 4323) := by
  have c32316 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32317 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32318 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_10
  simp only [← c32316, ← c32317, ← c32318] at e_507_10
  have hr := e_507_10
  linear_combination hr

theorem publicBatchWrapper86_f6398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 47) = a (.wire 22 71) * a (.virt 4324) := by
  have c32319 := (publicBatchWrapper86_copies1009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32320 := (publicBatchWrapper86_copies1010 a h).1
  have c32321 := (publicBatchWrapper86_copies1010 a h).2.1
  have e_507_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_11
  simp only [← c32319, ← c32320, ← c32321] at e_507_11
  have hr := e_507_11
  linear_combination hr

theorem publicBatchWrapper86_f6399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 51) = a (.wire 22 71) * a (.virt 4325) := by
  have c32322 := (publicBatchWrapper86_copies1010 a h).2.2.1
  have c32323 := (publicBatchWrapper86_copies1010 a h).2.2.2.1
  have c32324 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.1
  have e_507_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_12
  simp only [← c32322, ← c32323, ← c32324] at e_507_12
  have hr := e_507_12
  linear_combination hr

theorem publicBatchWrapper86_f6400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 55) = a (.wire 22 71) * a (.virt 4326) := by
  have c32325 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.1
  have c32326 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.1
  have c32327 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.1
  have e_507_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_13
  simp only [← c32325, ← c32326, ← c32327] at e_507_13
  have hr := e_507_13
  linear_combination hr

theorem publicBatchWrapper86_f6401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 59) = a (.wire 22 71) * a (.virt 4327) := by
  have c32328 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.1
  have c32329 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.1
  have c32330 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_507_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_14
  simp only [← c32328, ← c32329, ← c32330] at e_507_14
  have hr := e_507_14
  linear_combination hr

theorem publicBatchWrapper86_f6402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 63) = a (.wire 22 71) * a (.virt 4328) := by
  have c32331 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32332 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32333 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_15
  simp only [← c32331, ← c32332, ← c32333] at e_507_15
  have hr := e_507_15
  linear_combination hr

theorem publicBatchWrapper86_f6403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 67) = a (.wire 22 71) * a (.virt 4329) := by
  have c32334 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32335 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32336 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_16
  simp only [← c32334, ← c32335, ← c32336] at e_507_16
  have hr := e_507_16
  linear_combination hr

theorem publicBatchWrapper86_f6404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 71) = a (.wire 22 71) * a (.virt 4330) := by
  have c32337 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32338 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32339 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_17
  simp only [← c32337, ← c32338, ← c32339] at e_507_17
  have hr := e_507_17
  linear_combination hr

theorem publicBatchWrapper86_f6405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 75) = a (.wire 22 71) * a (.virt 4331) := by
  have c32340 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32341 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32342 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_18
  simp only [← c32340, ← c32341, ← c32342] at e_507_18
  have hr := e_507_18
  linear_combination hr

theorem publicBatchWrapper86_f6406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 507 79) = a (.wire 22 71) * a (.virt 4332) := by
  have c32343 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32344 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32345 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_507_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row507 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_507_19
  simp only [← c32343, ← c32344, ← c32345] at e_507_19
  have hr := e_507_19
  linear_combination hr

theorem publicBatchWrapper86_f6407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 3) = a (.wire 22 71) * a (.virt 4333) := by
  have c32346 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32347 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32348 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_0
  simp only [← c32346, ← c32347, ← c32348] at e_508_0
  have hr := e_508_0
  linear_combination hr

theorem publicBatchWrapper86_f6408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 7) = a (.wire 22 71) * a (.virt 4334) := by
  have c32349 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32350 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32351 := (publicBatchWrapper86_copies1010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_508_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_1
  simp only [← c32349, ← c32350, ← c32351] at e_508_1
  have hr := e_508_1
  linear_combination hr

theorem publicBatchWrapper86_f6409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 11) = a (.wire 22 71) * a (.virt 4335) := by
  have c32352 := (publicBatchWrapper86_copies1011 a h).1
  have c32353 := (publicBatchWrapper86_copies1011 a h).2.1
  have c32354 := (publicBatchWrapper86_copies1011 a h).2.2.1
  have e_508_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_2
  simp only [← c32352, ← c32353, ← c32354] at e_508_2
  have hr := e_508_2
  linear_combination hr

theorem publicBatchWrapper86_f6410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 15) = a (.wire 22 71) * a (.virt 4336) := by
  have c32355 := (publicBatchWrapper86_copies1011 a h).2.2.2.1
  have c32356 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.1
  have c32357 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.1
  have e_508_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_3
  simp only [← c32355, ← c32356, ← c32357] at e_508_3
  have hr := e_508_3
  linear_combination hr

theorem publicBatchWrapper86_f6411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 19) = a (.wire 22 71) * a (.virt 4337) := by
  have c32358 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.1
  have c32359 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.1
  have c32360 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.1
  have e_508_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_4
  simp only [← c32358, ← c32359, ← c32360] at e_508_4
  have hr := e_508_4
  linear_combination hr

theorem publicBatchWrapper86_f6412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 23) = a (.wire 22 71) * a (.virt 4338) := by
  have c32361 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.1
  have c32362 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32363 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_5
  simp only [← c32361, ← c32362, ← c32363] at e_508_5
  have hr := e_508_5
  linear_combination hr

theorem publicBatchWrapper86_f6413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 27) = a (.wire 22 71) * a (.virt 4339) := by
  have c32364 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32365 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32366 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_6
  simp only [← c32364, ← c32365, ← c32366] at e_508_6
  have hr := e_508_6
  linear_combination hr

theorem publicBatchWrapper86_f6414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 31) = a (.wire 22 71) * a (.virt 4340) := by
  have c32367 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32368 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32369 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_7
  simp only [← c32367, ← c32368, ← c32369] at e_508_7
  have hr := e_508_7
  linear_combination hr

theorem publicBatchWrapper86_f6415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 35) = a (.wire 22 71) * a (.virt 4341) := by
  have c32370 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32371 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32372 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_8
  simp only [← c32370, ← c32371, ← c32372] at e_508_8
  have hr := e_508_8
  linear_combination hr

theorem publicBatchWrapper86_f6416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 39) = a (.wire 22 71) * a (.virt 4342) := by
  have c32373 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32374 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32375 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_9
  simp only [← c32373, ← c32374, ← c32375] at e_508_9
  have hr := e_508_9
  linear_combination hr

theorem publicBatchWrapper86_f6417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 43) = a (.wire 22 71) * a (.virt 4343) := by
  have c32376 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32377 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32378 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_10
  simp only [← c32376, ← c32377, ← c32378] at e_508_10
  have hr := e_508_10
  linear_combination hr

theorem publicBatchWrapper86_f6418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 47) = a (.wire 22 71) * a (.virt 4344) := by
  have c32379 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32380 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32381 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_11
  simp only [← c32379, ← c32380, ← c32381] at e_508_11
  have hr := e_508_11
  linear_combination hr

theorem publicBatchWrapper86_f6419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 51) = a (.wire 22 71) * a (.virt 4345) := by
  have c32382 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32383 := (publicBatchWrapper86_copies1011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32384 := (publicBatchWrapper86_copies1012 a h).1
  have e_508_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_12
  simp only [← c32382, ← c32383, ← c32384] at e_508_12
  have hr := e_508_12
  linear_combination hr

theorem publicBatchWrapper86_f6420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 55) = a (.wire 22 71) * a (.virt 4346) := by
  have c32385 := (publicBatchWrapper86_copies1012 a h).2.1
  have c32386 := (publicBatchWrapper86_copies1012 a h).2.2.1
  have c32387 := (publicBatchWrapper86_copies1012 a h).2.2.2.1
  have e_508_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_13
  simp only [← c32385, ← c32386, ← c32387] at e_508_13
  have hr := e_508_13
  linear_combination hr

theorem publicBatchWrapper86_f6421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 59) = a (.wire 22 71) * a (.virt 4347) := by
  have c32388 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.1
  have c32389 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.1
  have c32390 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.1
  have e_508_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_14
  simp only [← c32388, ← c32389, ← c32390] at e_508_14
  have hr := e_508_14
  linear_combination hr

theorem publicBatchWrapper86_f6422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 63) = a (.wire 22 71) * a (.virt 4348) := by
  have c32391 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.1
  have c32392 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.1
  have c32393 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.1
  have e_508_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_15
  simp only [← c32391, ← c32392, ← c32393] at e_508_15
  have hr := e_508_15
  linear_combination hr

theorem publicBatchWrapper86_f6423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 67) = a (.wire 22 71) * a (.virt 4349) := by
  have c32394 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32395 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32396 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_16
  simp only [← c32394, ← c32395, ← c32396] at e_508_16
  have hr := e_508_16
  linear_combination hr

theorem publicBatchWrapper86_f6424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 71) = a (.wire 22 71) * a (.virt 4350) := by
  have c32397 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32398 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32399 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_17
  simp only [← c32397, ← c32398, ← c32399] at e_508_17
  have hr := e_508_17
  linear_combination hr

theorem publicBatchWrapper86_f6425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 75) = a (.wire 22 71) * a (.virt 4351) := by
  have c32400 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32401 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32402 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_18
  simp only [← c32400, ← c32401, ← c32402] at e_508_18
  have hr := e_508_18
  linear_combination hr

theorem publicBatchWrapper86_f6426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 508 79) = a (.wire 22 71) * a (.virt 4352) := by
  have c32403 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32404 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32405 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_508_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row508 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_508_19
  simp only [← c32403, ← c32404, ← c32405] at e_508_19
  have hr := e_508_19
  linear_combination hr

theorem publicBatchWrapper86_f6427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 3) = a (.wire 22 71) * a (.virt 4353) := by
  have c32406 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32407 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32408 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_0
  simp only [← c32406, ← c32407, ← c32408] at e_509_0
  have hr := e_509_0
  linear_combination hr

theorem publicBatchWrapper86_f6428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 7) = a (.wire 22 71) * a (.virt 4354) := by
  have c32409 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32410 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32411 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_1
  simp only [← c32409, ← c32410, ← c32411] at e_509_1
  have hr := e_509_1
  linear_combination hr

theorem publicBatchWrapper86_f6429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 11) = a (.wire 22 71) * a (.virt 4355) := by
  have c32412 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32413 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32414 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_2
  simp only [← c32412, ← c32413, ← c32414] at e_509_2
  have hr := e_509_2
  linear_combination hr

theorem publicBatchWrapper86_f6430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 15) = a (.wire 22 71) * a (.virt 4356) := by
  have c32415 := (publicBatchWrapper86_copies1012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32416 := (publicBatchWrapper86_copies1013 a h).1
  have c32417 := (publicBatchWrapper86_copies1013 a h).2.1
  have e_509_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_3
  simp only [← c32415, ← c32416, ← c32417] at e_509_3
  have hr := e_509_3
  linear_combination hr

theorem publicBatchWrapper86_f6431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 19) = a (.wire 22 71) * a (.virt 4357) := by
  have c32418 := (publicBatchWrapper86_copies1013 a h).2.2.1
  have c32419 := (publicBatchWrapper86_copies1013 a h).2.2.2.1
  have c32420 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.1
  have e_509_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_4
  simp only [← c32418, ← c32419, ← c32420] at e_509_4
  have hr := e_509_4
  linear_combination hr

theorem publicBatchWrapper86_f6432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 23) = a (.wire 22 71) * a (.virt 4358) := by
  have c32421 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.1
  have c32422 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.1
  have c32423 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.1
  have e_509_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_5
  simp only [← c32421, ← c32422, ← c32423] at e_509_5
  have hr := e_509_5
  linear_combination hr

theorem publicBatchWrapper86_f6433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 27) = a (.wire 22 71) * a (.virt 4359) := by
  have c32424 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.1
  have c32425 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.1
  have c32426 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_509_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_6
  simp only [← c32424, ← c32425, ← c32426] at e_509_6
  have hr := e_509_6
  linear_combination hr

theorem publicBatchWrapper86_f6434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 31) = a (.wire 22 71) * a (.virt 4360) := by
  have c32427 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32428 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32429 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_7
  simp only [← c32427, ← c32428, ← c32429] at e_509_7
  have hr := e_509_7
  linear_combination hr

theorem publicBatchWrapper86_f6435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 35) = a (.wire 22 71) * a (.virt 4361) := by
  have c32430 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32431 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32432 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_8
  simp only [← c32430, ← c32431, ← c32432] at e_509_8
  have hr := e_509_8
  linear_combination hr

theorem publicBatchWrapper86_f6436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 39) = a (.wire 22 71) * a (.virt 4362) := by
  have c32433 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32434 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32435 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_9
  simp only [← c32433, ← c32434, ← c32435] at e_509_9
  have hr := e_509_9
  linear_combination hr

theorem publicBatchWrapper86_f6437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 43) = a (.wire 22 71) * a (.virt 4363) := by
  have c32436 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32437 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32438 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_10
  simp only [← c32436, ← c32437, ← c32438] at e_509_10
  have hr := e_509_10
  linear_combination hr

theorem publicBatchWrapper86_f6438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 47) = a (.wire 22 71) * a (.virt 4364) := by
  have c32439 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32440 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32441 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_11
  simp only [← c32439, ← c32440, ← c32441] at e_509_11
  have hr := e_509_11
  linear_combination hr

theorem publicBatchWrapper86_f6439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 51) = a (.wire 22 71) * a (.virt 4365) := by
  have c32442 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32443 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32444 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_12
  simp only [← c32442, ← c32443, ← c32444] at e_509_12
  have hr := e_509_12
  linear_combination hr

theorem publicBatchWrapper86_f6440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 55) = a (.wire 22 71) * a (.virt 4366) := by
  have c32445 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32446 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32447 := (publicBatchWrapper86_copies1013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_509_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_13
  simp only [← c32445, ← c32446, ← c32447] at e_509_13
  have hr := e_509_13
  linear_combination hr

theorem publicBatchWrapper86_f6441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 59) = a (.wire 22 71) * a (.virt 4367) := by
  have c32448 := (publicBatchWrapper86_copies1014 a h).1
  have c32449 := (publicBatchWrapper86_copies1014 a h).2.1
  have c32450 := (publicBatchWrapper86_copies1014 a h).2.2.1
  have e_509_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_14
  simp only [← c32448, ← c32449, ← c32450] at e_509_14
  have hr := e_509_14
  linear_combination hr

theorem publicBatchWrapper86_f6442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 63) = a (.wire 22 71) * a (.virt 4368) := by
  have c32451 := (publicBatchWrapper86_copies1014 a h).2.2.2.1
  have c32452 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.1
  have c32453 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.1
  have e_509_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_15
  simp only [← c32451, ← c32452, ← c32453] at e_509_15
  have hr := e_509_15
  linear_combination hr

theorem publicBatchWrapper86_f6443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 67) = a (.wire 22 71) * a (.virt 4369) := by
  have c32454 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.1
  have c32455 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.1
  have c32456 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.1
  have e_509_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_16
  simp only [← c32454, ← c32455, ← c32456] at e_509_16
  have hr := e_509_16
  linear_combination hr

theorem publicBatchWrapper86_f6444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 71) = a (.wire 24 27) * a (.virt 4410) := by
  have c32457 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.1
  have c32458 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32459 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_17
  simp only [← c32457, ← c32458, ← c32459] at e_509_17
  have hr := e_509_17
  linear_combination hr

theorem publicBatchWrapper86_f6445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 75) = a (.wire 24 27) * a (.virt 4411) := by
  have c32460 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32461 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32462 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_18
  simp only [← c32460, ← c32461, ← c32462] at e_509_18
  have hr := e_509_18
  linear_combination hr

theorem publicBatchWrapper86_f6446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 509 79) = a (.wire 24 27) * a (.virt 4412) := by
  have c32463 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32464 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32465 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_509_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row509 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_509_19
  simp only [← c32463, ← c32464, ← c32465] at e_509_19
  have hr := e_509_19
  linear_combination hr

theorem publicBatchWrapper86_f6447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 3) = a (.wire 24 27) * a (.virt 4413) := by
  have c32466 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32467 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32468 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_0
  simp only [← c32466, ← c32467, ← c32468] at e_510_0
  have hr := e_510_0
  linear_combination hr

theorem publicBatchWrapper86_f6448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 7) = a (.wire 24 27) * a (.virt 4414) := by
  have c32469 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32470 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32471 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_1
  simp only [← c32469, ← c32470, ← c32471] at e_510_1
  have hr := e_510_1
  linear_combination hr

theorem publicBatchWrapper86_f6449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 11) = a (.wire 24 27) * a (.virt 4415) := by
  have c32472 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32473 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32474 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_2
  simp only [← c32472, ← c32473, ← c32474] at e_510_2
  have hr := e_510_2
  linear_combination hr

theorem publicBatchWrapper86_f6450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 15) = a (.wire 24 27) * a (.virt 4416) := by
  have c32475 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32476 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32477 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_3
  simp only [← c32475, ← c32476, ← c32477] at e_510_3
  have hr := e_510_3
  linear_combination hr

theorem publicBatchWrapper86_f6451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 19) = a (.wire 24 27) * a (.virt 4417) := by
  have c32478 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32479 := (publicBatchWrapper86_copies1014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32480 := (publicBatchWrapper86_copies1015 a h).1
  have e_510_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_4
  simp only [← c32478, ← c32479, ← c32480] at e_510_4
  have hr := e_510_4
  linear_combination hr

theorem publicBatchWrapper86_f6452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 23) = a (.wire 24 27) * a (.virt 4418) := by
  have c32481 := (publicBatchWrapper86_copies1015 a h).2.1
  have c32482 := (publicBatchWrapper86_copies1015 a h).2.2.1
  have c32483 := (publicBatchWrapper86_copies1015 a h).2.2.2.1
  have e_510_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_5
  simp only [← c32481, ← c32482, ← c32483] at e_510_5
  have hr := e_510_5
  linear_combination hr

theorem publicBatchWrapper86_f6453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 27) = a (.wire 24 27) * a (.virt 4419) := by
  have c32484 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.1
  have c32485 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.1
  have c32486 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.1
  have e_510_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_6
  simp only [← c32484, ← c32485, ← c32486] at e_510_6
  have hr := e_510_6
  linear_combination hr

theorem publicBatchWrapper86_f6454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 31) = a (.wire 24 27) * a (.virt 4420) := by
  have c32487 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.1
  have c32488 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.1
  have c32489 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.1
  have e_510_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_7
  simp only [← c32487, ← c32488, ← c32489] at e_510_7
  have hr := e_510_7
  linear_combination hr

theorem publicBatchWrapper86_f6455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 35) = a (.wire 24 27) * a (.virt 4421) := by
  have c32490 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32491 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32492 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_8
  simp only [← c32490, ← c32491, ← c32492] at e_510_8
  have hr := e_510_8
  linear_combination hr

theorem publicBatchWrapper86_f6456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 39) = a (.wire 24 27) * a (.virt 4422) := by
  have c32493 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32494 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32495 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_9
  simp only [← c32493, ← c32494, ← c32495] at e_510_9
  have hr := e_510_9
  linear_combination hr

theorem publicBatchWrapper86_f6457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 43) = a (.wire 24 27) * a (.virt 4423) := by
  have c32496 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32497 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32498 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_10
  simp only [← c32496, ← c32497, ← c32498] at e_510_10
  have hr := e_510_10
  linear_combination hr

theorem publicBatchWrapper86_f6458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 47) = a (.wire 24 27) * a (.virt 4424) := by
  have c32499 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32500 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32501 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_11
  simp only [← c32499, ← c32500, ← c32501] at e_510_11
  have hr := e_510_11
  linear_combination hr

theorem publicBatchWrapper86_f6459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 51) = a (.wire 24 27) * a (.virt 4425) := by
  have c32502 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32503 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32504 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_12
  simp only [← c32502, ← c32503, ← c32504] at e_510_12
  have hr := e_510_12
  linear_combination hr

theorem publicBatchWrapper86_f6460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 55) = a (.wire 24 27) * a (.virt 4426) := by
  have c32505 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32506 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32507 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_13
  simp only [← c32505, ← c32506, ← c32507] at e_510_13
  have hr := e_510_13
  linear_combination hr

theorem publicBatchWrapper86_f6461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 59) = a (.wire 24 27) * a (.virt 4427) := by
  have c32508 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32509 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32510 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_14
  simp only [← c32508, ← c32509, ← c32510] at e_510_14
  have hr := e_510_14
  linear_combination hr

theorem publicBatchWrapper86_f6462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 63) = a (.wire 24 27) * a (.virt 4428) := by
  have c32511 := (publicBatchWrapper86_copies1015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32512 := (publicBatchWrapper86_copies1016 a h).1
  have c32513 := (publicBatchWrapper86_copies1016 a h).2.1
  have e_510_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_15
  simp only [← c32511, ← c32512, ← c32513] at e_510_15
  have hr := e_510_15
  linear_combination hr

theorem publicBatchWrapper86_f6463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 67) = a (.wire 24 27) * a (.virt 4429) := by
  have c32514 := (publicBatchWrapper86_copies1016 a h).2.2.1
  have c32515 := (publicBatchWrapper86_copies1016 a h).2.2.2.1
  have c32516 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.1
  have e_510_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_16
  simp only [← c32514, ← c32515, ← c32516] at e_510_16
  have hr := e_510_16
  linear_combination hr

theorem publicBatchWrapper86_f6464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 71) = a (.wire 24 27) * a (.virt 4430) := by
  have c32517 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.1
  have c32518 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.1
  have c32519 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.1
  have e_510_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_17
  simp only [← c32517, ← c32518, ← c32519] at e_510_17
  have hr := e_510_17
  linear_combination hr

theorem publicBatchWrapper86_f6465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 75) = a (.wire 24 27) * a (.virt 4431) := by
  have c32520 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.1
  have c32521 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.1
  have c32522 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_510_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_18
  simp only [← c32520, ← c32521, ← c32522] at e_510_18
  have hr := e_510_18
  linear_combination hr

theorem publicBatchWrapper86_f6466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 510 79) = a (.wire 24 27) * a (.virt 4432) := by
  have c32523 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32524 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32525 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_510_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row510 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_510_19
  simp only [← c32523, ← c32524, ← c32525] at e_510_19
  have hr := e_510_19
  linear_combination hr

theorem publicBatchWrapper86_f6467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 3) = a (.wire 24 27) * a (.virt 4433) := by
  have c32526 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32527 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32528 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_0
  simp only [← c32526, ← c32527, ← c32528] at e_511_0
  have hr := e_511_0
  linear_combination hr

theorem publicBatchWrapper86_f6468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 7) = a (.wire 24 27) * a (.virt 4434) := by
  have c32529 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32530 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32531 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_1
  simp only [← c32529, ← c32530, ← c32531] at e_511_1
  have hr := e_511_1
  linear_combination hr

theorem publicBatchWrapper86_f6469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 11) = a (.wire 24 27) * a (.virt 4435) := by
  have c32532 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32533 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32534 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_2
  simp only [← c32532, ← c32533, ← c32534] at e_511_2
  have hr := e_511_2
  linear_combination hr

theorem publicBatchWrapper86_f6470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 15) = a (.wire 24 27) * a (.virt 4436) := by
  have c32535 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32536 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32537 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_3
  simp only [← c32535, ← c32536, ← c32537] at e_511_3
  have hr := e_511_3
  linear_combination hr

theorem publicBatchWrapper86_f6471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 19) = a (.wire 24 27) * a (.virt 4437) := by
  have c32538 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32539 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32540 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_4
  simp only [← c32538, ← c32539, ← c32540] at e_511_4
  have hr := e_511_4
  linear_combination hr

theorem publicBatchWrapper86_f6472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 23) = a (.wire 24 27) * a (.virt 4438) := by
  have c32541 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32542 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32543 := (publicBatchWrapper86_copies1016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_511_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_5
  simp only [← c32541, ← c32542, ← c32543] at e_511_5
  have hr := e_511_5
  linear_combination hr

theorem publicBatchWrapper86_f6473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 27) = a (.wire 24 27) * a (.virt 4439) := by
  have c32544 := (publicBatchWrapper86_copies1017 a h).1
  have c32545 := (publicBatchWrapper86_copies1017 a h).2.1
  have c32546 := (publicBatchWrapper86_copies1017 a h).2.2.1
  have e_511_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_6
  simp only [← c32544, ← c32545, ← c32546] at e_511_6
  have hr := e_511_6
  linear_combination hr

theorem publicBatchWrapper86_f6474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 31) = a (.wire 24 27) * a (.virt 4440) := by
  have c32547 := (publicBatchWrapper86_copies1017 a h).2.2.2.1
  have c32548 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.1
  have c32549 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.1
  have e_511_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_7
  simp only [← c32547, ← c32548, ← c32549] at e_511_7
  have hr := e_511_7
  linear_combination hr

theorem publicBatchWrapper86_f6475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 35) = a (.wire 24 27) * a (.virt 4441) := by
  have c32550 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.1
  have c32551 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.1
  have c32552 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.1
  have e_511_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_8
  simp only [← c32550, ← c32551, ← c32552] at e_511_8
  have hr := e_511_8
  linear_combination hr

theorem publicBatchWrapper86_f6476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 39) = a (.wire 24 27) * a (.virt 4442) := by
  have c32553 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.1
  have c32554 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32555 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_9
  simp only [← c32553, ← c32554, ← c32555] at e_511_9
  have hr := e_511_9
  linear_combination hr

theorem publicBatchWrapper86_f6477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 43) = a (.wire 24 27) * a (.virt 4443) := by
  have c32556 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32557 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32558 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_10
  simp only [← c32556, ← c32557, ← c32558] at e_511_10
  have hr := e_511_10
  linear_combination hr

theorem publicBatchWrapper86_f6478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 47) = a (.wire 24 27) * a (.virt 4444) := by
  have c32559 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32560 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32561 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_11
  simp only [← c32559, ← c32560, ← c32561] at e_511_11
  have hr := e_511_11
  linear_combination hr

theorem publicBatchWrapper86_f6479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 51) = a (.wire 24 27) * a (.virt 4445) := by
  have c32562 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32563 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32564 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_12
  simp only [← c32562, ← c32563, ← c32564] at e_511_12
  have hr := e_511_12
  linear_combination hr

theorem publicBatchWrapper86_f6480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 55) = a (.wire 24 27) * a (.virt 4446) := by
  have c32565 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32566 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32567 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_13
  simp only [← c32565, ← c32566, ← c32567] at e_511_13
  have hr := e_511_13
  linear_combination hr

theorem publicBatchWrapper86_f6481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 59) = a (.wire 24 27) * a (.virt 4447) := by
  have c32568 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32569 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32570 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_14
  simp only [← c32568, ← c32569, ← c32570] at e_511_14
  have hr := e_511_14
  linear_combination hr

theorem publicBatchWrapper86_f6482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 63) = a (.wire 24 27) * a (.virt 4448) := by
  have c32571 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32572 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32573 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_511_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_15
  simp only [← c32571, ← c32572, ← c32573] at e_511_15
  have hr := e_511_15
  linear_combination hr

theorem publicBatchWrapper86_f6483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 67) = a (.wire 24 27) * a (.virt 4449) := by
  have c32574 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32575 := (publicBatchWrapper86_copies1017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32576 := (publicBatchWrapper86_copies1018 a h).1
  have e_511_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_16
  simp only [← c32574, ← c32575, ← c32576] at e_511_16
  have hr := e_511_16
  linear_combination hr

theorem publicBatchWrapper86_f6484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 71) = a (.wire 24 27) * a (.virt 4450) := by
  have c32577 := (publicBatchWrapper86_copies1018 a h).2.1
  have c32578 := (publicBatchWrapper86_copies1018 a h).2.2.1
  have c32579 := (publicBatchWrapper86_copies1018 a h).2.2.2.1
  have e_511_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_17
  simp only [← c32577, ← c32578, ← c32579] at e_511_17
  have hr := e_511_17
  linear_combination hr

theorem publicBatchWrapper86_f6485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 75) = a (.wire 24 27) * a (.virt 4451) := by
  have c32580 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.1
  have c32581 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.1
  have c32582 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.1
  have e_511_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_18
  simp only [← c32580, ← c32581, ← c32582] at e_511_18
  have hr := e_511_18
  linear_combination hr

theorem publicBatchWrapper86_f6486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 511 79) = a (.wire 24 27) * a (.virt 4452) := by
  have c32583 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.1
  have c32584 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.1
  have c32585 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.1
  have e_511_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row511 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_511_19
  simp only [← c32583, ← c32584, ← c32585] at e_511_19
  have hr := e_511_19
  linear_combination hr

theorem publicBatchWrapper86_f6487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 3) = a (.wire 24 27) * a (.virt 4453) := by
  have c32586 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32587 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32588 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_0
  simp only [← c32586, ← c32587, ← c32588] at e_512_0
  have hr := e_512_0
  linear_combination hr

theorem publicBatchWrapper86_f6488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 7) = a (.wire 24 27) * a (.virt 4454) := by
  have c32589 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32590 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32591 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_1
  simp only [← c32589, ← c32590, ← c32591] at e_512_1
  have hr := e_512_1
  linear_combination hr

theorem publicBatchWrapper86_f6489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 11) = a (.wire 24 27) * a (.virt 4455) := by
  have c32592 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32593 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32594 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_2
  simp only [← c32592, ← c32593, ← c32594] at e_512_2
  have hr := e_512_2
  linear_combination hr

theorem publicBatchWrapper86_f6490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 15) = a (.wire 24 27) * a (.virt 4456) := by
  have c32595 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32596 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32597 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_3
  simp only [← c32595, ← c32596, ← c32597] at e_512_3
  have hr := e_512_3
  linear_combination hr

theorem publicBatchWrapper86_f6491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 19) = a (.wire 24 27) * a (.virt 4457) := by
  have c32598 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32599 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32600 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_4
  simp only [← c32598, ← c32599, ← c32600] at e_512_4
  have hr := e_512_4
  linear_combination hr

theorem publicBatchWrapper86_f6492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 23) = a (.wire 24 27) * a (.virt 4458) := by
  have c32601 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32602 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32603 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_5
  simp only [← c32601, ← c32602, ← c32603] at e_512_5
  have hr := e_512_5
  linear_combination hr

theorem publicBatchWrapper86_f6493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 27) = a (.wire 24 27) * a (.virt 4459) := by
  have c32604 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32605 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32606 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_6
  simp only [← c32604, ← c32605, ← c32606] at e_512_6
  have hr := e_512_6
  linear_combination hr

theorem publicBatchWrapper86_f6494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 31) = a (.wire 24 27) * a (.virt 4460) := by
  have c32607 := (publicBatchWrapper86_copies1018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32608 := (publicBatchWrapper86_copies1019 a h).1
  have c32609 := (publicBatchWrapper86_copies1019 a h).2.1
  have e_512_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_7
  simp only [← c32607, ← c32608, ← c32609] at e_512_7
  have hr := e_512_7
  linear_combination hr

theorem publicBatchWrapper86_f6495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 35) = a (.wire 24 27) * a (.virt 4461) := by
  have c32610 := (publicBatchWrapper86_copies1019 a h).2.2.1
  have c32611 := (publicBatchWrapper86_copies1019 a h).2.2.2.1
  have c32612 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.1
  have e_512_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_8
  simp only [← c32610, ← c32611, ← c32612] at e_512_8
  have hr := e_512_8
  linear_combination hr

theorem publicBatchWrapper86_f6496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 39) = a (.wire 24 27) * a (.virt 4462) := by
  have c32613 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.1
  have c32614 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.1
  have c32615 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.1
  have e_512_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_9
  simp only [← c32613, ← c32614, ← c32615] at e_512_9
  have hr := e_512_9
  linear_combination hr

theorem publicBatchWrapper86_f6497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 43) = a (.wire 24 27) * a (.virt 4463) := by
  have c32616 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.1
  have c32617 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.1
  have c32618 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_512_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_10
  simp only [← c32616, ← c32617, ← c32618] at e_512_10
  have hr := e_512_10
  linear_combination hr

theorem publicBatchWrapper86_f6498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 47) = a (.wire 24 27) * a (.virt 4464) := by
  have c32619 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32620 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32621 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_11
  simp only [← c32619, ← c32620, ← c32621] at e_512_11
  have hr := e_512_11
  linear_combination hr

theorem publicBatchWrapper86_f6499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 51) = a (.wire 24 27) * a (.virt 4465) := by
  have c32622 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32623 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32624 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_12
  simp only [← c32622, ← c32623, ← c32624] at e_512_12
  have hr := e_512_12
  linear_combination hr

theorem publicBatchWrapper86_f6500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 55) = a (.wire 24 27) * a (.virt 4466) := by
  have c32625 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32626 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32627 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_13
  simp only [← c32625, ← c32626, ← c32627] at e_512_13
  have hr := e_512_13
  linear_combination hr

theorem publicBatchWrapper86_f6501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 59) = a (.wire 24 27) * a (.virt 4467) := by
  have c32628 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32629 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32630 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_14
  simp only [← c32628, ← c32629, ← c32630] at e_512_14
  have hr := e_512_14
  linear_combination hr

theorem publicBatchWrapper86_f6502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 63) = a (.wire 24 27) * a (.virt 4468) := by
  have c32631 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32632 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32633 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_15
  simp only [← c32631, ← c32632, ← c32633] at e_512_15
  have hr := e_512_15
  linear_combination hr

theorem publicBatchWrapper86_f6503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 67) = a (.wire 24 27) * a (.virt 4469) := by
  have c32634 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32635 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32636 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_512_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_16
  simp only [← c32634, ← c32635, ← c32636] at e_512_16
  have hr := e_512_16
  linear_combination hr

theorem publicBatchWrapper86_f6504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 71) = a (.wire 24 27) * a (.virt 4470) := by
  have c32637 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32638 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32639 := (publicBatchWrapper86_copies1019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_512_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_17
  simp only [← c32637, ← c32638, ← c32639] at e_512_17
  have hr := e_512_17
  linear_combination hr

theorem publicBatchWrapper86_f6505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 75) = a (.wire 24 27) * a (.virt 4471) := by
  have c32640 := (publicBatchWrapper86_copies1020 a h).1
  have c32641 := (publicBatchWrapper86_copies1020 a h).2.1
  have c32642 := (publicBatchWrapper86_copies1020 a h).2.2.1
  have e_512_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_18
  simp only [← c32640, ← c32641, ← c32642] at e_512_18
  have hr := e_512_18
  linear_combination hr

theorem publicBatchWrapper86_f6506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 512 79) = a (.wire 24 27) * a (.virt 4472) := by
  have c32643 := (publicBatchWrapper86_copies1020 a h).2.2.2.1
  have c32644 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.1
  have c32645 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.1
  have e_512_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row512 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_512_19
  simp only [← c32643, ← c32644, ← c32645] at e_512_19
  have hr := e_512_19
  linear_combination hr

theorem publicBatchWrapper86_f6507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 3) = a (.wire 24 27) * a (.virt 4473) := by
  have c32646 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.1
  have c32647 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.1
  have c32648 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.1
  have e_513_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_0
  simp only [← c32646, ← c32647, ← c32648] at e_513_0
  have hr := e_513_0
  linear_combination hr

theorem publicBatchWrapper86_f6508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 7) = a (.wire 24 27) * a (.virt 4474) := by
  have c32649 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.1
  have c32650 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32651 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_1
  simp only [← c32649, ← c32650, ← c32651] at e_513_1
  have hr := e_513_1
  linear_combination hr

theorem publicBatchWrapper86_f6509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 11) = a (.wire 24 27) * a (.virt 4475) := by
  have c32652 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32653 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32654 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_2
  simp only [← c32652, ← c32653, ← c32654] at e_513_2
  have hr := e_513_2
  linear_combination hr

theorem publicBatchWrapper86_f6510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 15) = a (.wire 24 27) * a (.virt 4476) := by
  have c32655 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32656 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32657 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_3
  simp only [← c32655, ← c32656, ← c32657] at e_513_3
  have hr := e_513_3
  linear_combination hr

theorem publicBatchWrapper86_f6511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 19) = a (.wire 24 27) * a (.virt 4477) := by
  have c32658 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32659 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32660 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_4
  simp only [← c32658, ← c32659, ← c32660] at e_513_4
  have hr := e_513_4
  linear_combination hr

theorem publicBatchWrapper86_f6512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 23) = a (.wire 24 27) * a (.virt 4478) := by
  have c32661 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32662 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32663 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_5
  simp only [← c32661, ← c32662, ← c32663] at e_513_5
  have hr := e_513_5
  linear_combination hr

theorem publicBatchWrapper86_f6513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 27) = a (.wire 24 27) * a (.virt 4479) := by
  have c32664 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32665 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32666 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_6
  simp only [← c32664, ← c32665, ← c32666] at e_513_6
  have hr := e_513_6
  linear_combination hr

theorem publicBatchWrapper86_f6514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 31) = a (.wire 24 27) * a (.virt 4480) := by
  have c32667 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32668 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32669 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_7
  simp only [← c32667, ← c32668, ← c32669] at e_513_7
  have hr := e_513_7
  linear_combination hr

theorem publicBatchWrapper86_f6515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 35) = a (.wire 24 27) * a (.virt 4481) := by
  have c32670 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32671 := (publicBatchWrapper86_copies1020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32672 := (publicBatchWrapper86_copies1021 a h).1
  have e_513_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_8
  simp only [← c32670, ← c32671, ← c32672] at e_513_8
  have hr := e_513_8
  linear_combination hr

theorem publicBatchWrapper86_f6516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 39) = a (.wire 24 27) * a (.virt 4482) := by
  have c32673 := (publicBatchWrapper86_copies1021 a h).2.1
  have c32674 := (publicBatchWrapper86_copies1021 a h).2.2.1
  have c32675 := (publicBatchWrapper86_copies1021 a h).2.2.2.1
  have e_513_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_9
  simp only [← c32673, ← c32674, ← c32675] at e_513_9
  have hr := e_513_9
  linear_combination hr

theorem publicBatchWrapper86_f6517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 43) = a (.wire 24 27) * a (.virt 4483) := by
  have c32676 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.1
  have c32677 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.1
  have c32678 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.1
  have e_513_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_10
  simp only [← c32676, ← c32677, ← c32678] at e_513_10
  have hr := e_513_10
  linear_combination hr

theorem publicBatchWrapper86_f6518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 47) = a (.wire 24 27) * a (.virt 4484) := by
  have c32679 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.1
  have c32680 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.1
  have c32681 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.1
  have e_513_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_11
  simp only [← c32679, ← c32680, ← c32681] at e_513_11
  have hr := e_513_11
  linear_combination hr

theorem publicBatchWrapper86_f6519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 51) = a (.wire 24 27) * a (.virt 4485) := by
  have c32682 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32683 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32684 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_12
  simp only [← c32682, ← c32683, ← c32684] at e_513_12
  have hr := e_513_12
  linear_combination hr

theorem publicBatchWrapper86_f6520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 55) = a (.wire 24 27) * a (.virt 4486) := by
  have c32685 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32686 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32687 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_13
  simp only [← c32685, ← c32686, ← c32687] at e_513_13
  have hr := e_513_13
  linear_combination hr

theorem publicBatchWrapper86_f6521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 59) = a (.wire 24 27) * a (.virt 4487) := by
  have c32688 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32689 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32690 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_14
  simp only [← c32688, ← c32689, ← c32690] at e_513_14
  have hr := e_513_14
  linear_combination hr

theorem publicBatchWrapper86_f6522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 63) = a (.wire 24 27) * a (.virt 4488) := by
  have c32691 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32692 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32693 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_15
  simp only [← c32691, ← c32692, ← c32693] at e_513_15
  have hr := e_513_15
  linear_combination hr

theorem publicBatchWrapper86_f6523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 67) = a (.wire 24 27) * a (.virt 4489) := by
  have c32694 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32695 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32696 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_16
  simp only [← c32694, ← c32695, ← c32696] at e_513_16
  have hr := e_513_16
  linear_combination hr

theorem publicBatchWrapper86_f6524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 71) = a (.wire 24 27) * a (.virt 4490) := by
  have c32697 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32698 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32699 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_17
  simp only [← c32697, ← c32698, ← c32699] at e_513_17
  have hr := e_513_17
  linear_combination hr

theorem publicBatchWrapper86_f6525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 75) = a (.wire 24 27) * a (.virt 4491) := by
  have c32700 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32701 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32702 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_513_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_18
  simp only [← c32700, ← c32701, ← c32702] at e_513_18
  have hr := e_513_18
  linear_combination hr

theorem publicBatchWrapper86_f6526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 513 79) = a (.wire 24 27) * a (.virt 4492) := by
  have c32703 := (publicBatchWrapper86_copies1021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32704 := (publicBatchWrapper86_copies1022 a h).1
  have c32705 := (publicBatchWrapper86_copies1022 a h).2.1
  have e_513_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row513 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_513_19
  simp only [← c32703, ← c32704, ← c32705] at e_513_19
  have hr := e_513_19
  linear_combination hr

theorem publicBatchWrapper86_f6527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 3) = a (.wire 24 27) * a (.virt 4493) := by
  have c32706 := (publicBatchWrapper86_copies1022 a h).2.2.1
  have c32707 := (publicBatchWrapper86_copies1022 a h).2.2.2.1
  have c32708 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.1
  have e_514_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_0
  simp only [← c32706, ← c32707, ← c32708] at e_514_0
  have hr := e_514_0
  linear_combination hr

theorem publicBatchWrapper86_f6528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 7) = a (.wire 24 27) * a (.virt 4494) := by
  have c32709 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.1
  have c32710 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.1
  have c32711 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.1
  have e_514_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_1
  simp only [← c32709, ← c32710, ← c32711] at e_514_1
  have hr := e_514_1
  linear_combination hr

theorem publicBatchWrapper86_f6529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 11) = a (.wire 24 27) * a (.virt 4495) := by
  have c32712 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.1
  have c32713 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.1
  have c32714 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_514_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_2
  simp only [← c32712, ← c32713, ← c32714] at e_514_2
  have hr := e_514_2
  linear_combination hr

theorem publicBatchWrapper86_f6530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 15) = a (.wire 24 27) * a (.virt 4496) := by
  have c32715 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32716 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32717 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_3
  simp only [← c32715, ← c32716, ← c32717] at e_514_3
  have hr := e_514_3
  linear_combination hr

theorem publicBatchWrapper86_f6531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 19) = a (.wire 24 27) * a (.virt 4497) := by
  have c32718 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32719 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32720 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_4
  simp only [← c32718, ← c32719, ← c32720] at e_514_4
  have hr := e_514_4
  linear_combination hr

theorem publicBatchWrapper86_f6532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 23) = a (.wire 24 27) * a (.virt 4498) := by
  have c32721 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32722 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32723 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_5
  simp only [← c32721, ← c32722, ← c32723] at e_514_5
  have hr := e_514_5
  linear_combination hr

theorem publicBatchWrapper86_f6533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 27) = a (.wire 24 27) * a (.virt 4499) := by
  have c32724 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32725 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32726 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_6
  simp only [← c32724, ← c32725, ← c32726] at e_514_6
  have hr := e_514_6
  linear_combination hr

theorem publicBatchWrapper86_f6534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 31) = a (.wire 24 27) * a (.virt 4500) := by
  have c32727 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32728 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32729 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_7
  simp only [← c32727, ← c32728, ← c32729] at e_514_7
  have hr := e_514_7
  linear_combination hr

theorem publicBatchWrapper86_f6535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 35) = a (.wire 24 27) * a (.virt 4501) := by
  have c32730 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32731 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32732 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_8
  simp only [← c32730, ← c32731, ← c32732] at e_514_8
  have hr := e_514_8
  linear_combination hr

theorem publicBatchWrapper86_f6536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 39) = a (.wire 24 27) * a (.virt 4502) := by
  have c32733 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32734 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32735 := (publicBatchWrapper86_copies1022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_514_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_9
  simp only [← c32733, ← c32734, ← c32735] at e_514_9
  have hr := e_514_9
  linear_combination hr

theorem publicBatchWrapper86_f6537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 43) = a (.wire 24 27) * a (.virt 4503) := by
  have c32736 := (publicBatchWrapper86_copies1023 a h).1
  have c32737 := (publicBatchWrapper86_copies1023 a h).2.1
  have c32738 := (publicBatchWrapper86_copies1023 a h).2.2.1
  have e_514_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_10
  simp only [← c32736, ← c32737, ← c32738] at e_514_10
  have hr := e_514_10
  linear_combination hr

theorem publicBatchWrapper86_f6538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 47) = a (.wire 24 27) * a (.virt 4504) := by
  have c32739 := (publicBatchWrapper86_copies1023 a h).2.2.2.1
  have c32740 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.1
  have c32741 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.1
  have e_514_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_11
  simp only [← c32739, ← c32740, ← c32741] at e_514_11
  have hr := e_514_11
  linear_combination hr

theorem publicBatchWrapper86_f6539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 51) = a (.wire 24 27) * a (.virt 4505) := by
  have c32742 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.1
  have c32743 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.1
  have c32744 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.1
  have e_514_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_12
  simp only [← c32742, ← c32743, ← c32744] at e_514_12
  have hr := e_514_12
  linear_combination hr

theorem publicBatchWrapper86_f6540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 55) = a (.wire 24 27) * a (.virt 4506) := by
  have c32745 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.1
  have c32746 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32747 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_13
  simp only [← c32745, ← c32746, ← c32747] at e_514_13
  have hr := e_514_13
  linear_combination hr

theorem publicBatchWrapper86_f6541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 59) = a (.wire 24 27) * a (.virt 4507) := by
  have c32748 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32749 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32750 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_14
  simp only [← c32748, ← c32749, ← c32750] at e_514_14
  have hr := e_514_14
  linear_combination hr

theorem publicBatchWrapper86_f6542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 63) = a (.wire 24 27) * a (.virt 4508) := by
  have c32751 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32752 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32753 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_15
  simp only [← c32751, ← c32752, ← c32753] at e_514_15
  have hr := e_514_15
  linear_combination hr

theorem publicBatchWrapper86_f6543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 67) = a (.wire 24 27) * a (.virt 4509) := by
  have c32754 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32755 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32756 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_16
  simp only [← c32754, ← c32755, ← c32756] at e_514_16
  have hr := e_514_16
  linear_combination hr

theorem publicBatchWrapper86_f6544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 71) = a (.wire 24 27) * a (.virt 4510) := by
  have c32757 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32758 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32759 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_17
  simp only [← c32757, ← c32758, ← c32759] at e_514_17
  have hr := e_514_17
  linear_combination hr

theorem publicBatchWrapper86_f6545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 75) = a (.wire 24 27) * a (.virt 4511) := by
  have c32760 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32761 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32762 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_18
  simp only [← c32760, ← c32761, ← c32762] at e_514_18
  have hr := e_514_18
  linear_combination hr

theorem publicBatchWrapper86_f6546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 514 79) = a (.wire 24 27) * a (.virt 4512) := by
  have c32763 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32764 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32765 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_514_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row514 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_514_19
  simp only [← c32763, ← c32764, ← c32765] at e_514_19
  have hr := e_514_19
  linear_combination hr

theorem publicBatchWrapper86_f6547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 3) = a (.wire 24 27) * a (.virt 4513) := by
  have c32766 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32767 := (publicBatchWrapper86_copies1023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32768 := (publicBatchWrapper86_copies1024 a h).1
  have e_515_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_0
  simp only [← c32766, ← c32767, ← c32768] at e_515_0
  have hr := e_515_0
  linear_combination hr

theorem publicBatchWrapper86_f6548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 7) = a (.wire 24 27) * a (.virt 4514) := by
  have c32769 := (publicBatchWrapper86_copies1024 a h).2.1
  have c32770 := (publicBatchWrapper86_copies1024 a h).2.2.1
  have c32771 := (publicBatchWrapper86_copies1024 a h).2.2.2.1
  have e_515_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_1
  simp only [← c32769, ← c32770, ← c32771] at e_515_1
  have hr := e_515_1
  linear_combination hr

theorem publicBatchWrapper86_f6549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 11) = a (.wire 24 27) * a (.virt 4515) := by
  have c32772 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.1
  have c32773 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.1
  have c32774 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.1
  have e_515_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_2
  simp only [← c32772, ← c32773, ← c32774] at e_515_2
  have hr := e_515_2
  linear_combination hr

theorem publicBatchWrapper86_f6550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 15) = a (.wire 24 27) * a (.virt 4516) := by
  have c32775 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.1
  have c32776 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.1
  have c32777 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.1
  have e_515_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_3
  simp only [← c32775, ← c32776, ← c32777] at e_515_3
  have hr := e_515_3
  linear_combination hr

theorem publicBatchWrapper86_f6551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 19) = a (.wire 24 27) * a (.virt 4517) := by
  have c32778 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32779 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32780 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_4
  simp only [← c32778, ← c32779, ← c32780] at e_515_4
  have hr := e_515_4
  linear_combination hr

theorem publicBatchWrapper86_f6552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 23) = a (.wire 24 27) * a (.virt 4518) := by
  have c32781 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32782 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32783 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_5
  simp only [← c32781, ← c32782, ← c32783] at e_515_5
  have hr := e_515_5
  linear_combination hr

theorem publicBatchWrapper86_f6553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 27) = a (.wire 24 27) * a (.virt 4519) := by
  have c32784 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32785 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32786 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_6
  simp only [← c32784, ← c32785, ← c32786] at e_515_6
  have hr := e_515_6
  linear_combination hr

theorem publicBatchWrapper86_f6554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 31) = a (.wire 24 27) * a (.virt 4520) := by
  have c32787 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32788 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32789 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_7
  simp only [← c32787, ← c32788, ← c32789] at e_515_7
  have hr := e_515_7
  linear_combination hr

theorem publicBatchWrapper86_f6555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 35) = a (.wire 24 27) * a (.virt 4521) := by
  have c32790 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32791 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32792 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_8
  simp only [← c32790, ← c32791, ← c32792] at e_515_8
  have hr := e_515_8
  linear_combination hr

theorem publicBatchWrapper86_f6556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 39) = a (.wire 24 27) * a (.virt 4522) := by
  have c32793 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32794 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32795 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_9
  simp only [← c32793, ← c32794, ← c32795] at e_515_9
  have hr := e_515_9
  linear_combination hr

theorem publicBatchWrapper86_f6557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 43) = a (.wire 24 27) * a (.virt 4523) := by
  have c32796 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32797 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32798 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_10
  simp only [← c32796, ← c32797, ← c32798] at e_515_10
  have hr := e_515_10
  linear_combination hr

theorem publicBatchWrapper86_f6558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 47) = a (.wire 24 27) * a (.virt 4524) := by
  have c32799 := (publicBatchWrapper86_copies1024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32800 := (publicBatchWrapper86_copies1025 a h).1
  have c32801 := (publicBatchWrapper86_copies1025 a h).2.1
  have e_515_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_11
  simp only [← c32799, ← c32800, ← c32801] at e_515_11
  have hr := e_515_11
  linear_combination hr

theorem publicBatchWrapper86_f6559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 51) = a (.wire 24 27) * a (.virt 4525) := by
  have c32802 := (publicBatchWrapper86_copies1025 a h).2.2.1
  have c32803 := (publicBatchWrapper86_copies1025 a h).2.2.2.1
  have c32804 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.1
  have e_515_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_12
  simp only [← c32802, ← c32803, ← c32804] at e_515_12
  have hr := e_515_12
  linear_combination hr

theorem publicBatchWrapper86_f6560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 55) = a (.wire 24 27) * a (.virt 4526) := by
  have c32805 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.1
  have c32806 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.1
  have c32807 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.1
  have e_515_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_13
  simp only [← c32805, ← c32806, ← c32807] at e_515_13
  have hr := e_515_13
  linear_combination hr

theorem publicBatchWrapper86_f6561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 59) = a (.wire 24 27) * a (.virt 4527) := by
  have c32808 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.1
  have c32809 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.1
  have c32810 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_515_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_14
  simp only [← c32808, ← c32809, ← c32810] at e_515_14
  have hr := e_515_14
  linear_combination hr

theorem publicBatchWrapper86_f6562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 63) = a (.wire 24 27) * a (.virt 4528) := by
  have c32811 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32812 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32813 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_15
  simp only [← c32811, ← c32812, ← c32813] at e_515_15
  have hr := e_515_15
  linear_combination hr

theorem publicBatchWrapper86_f6563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 67) = a (.wire 24 27) * a (.virt 4529) := by
  have c32814 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32815 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32816 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_16
  simp only [← c32814, ← c32815, ← c32816] at e_515_16
  have hr := e_515_16
  linear_combination hr

theorem publicBatchWrapper86_f6564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 71) = a (.wire 24 27) * a (.virt 4530) := by
  have c32817 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32818 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32819 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_17
  simp only [← c32817, ← c32818, ← c32819] at e_515_17
  have hr := e_515_17
  linear_combination hr

theorem publicBatchWrapper86_f6565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 75) = a (.wire 24 27) * a (.virt 4531) := by
  have c32820 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32821 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32822 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_18
  simp only [← c32820, ← c32821, ← c32822] at e_515_18
  have hr := e_515_18
  linear_combination hr

theorem publicBatchWrapper86_f6566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 515 79) = a (.wire 24 27) * a (.virt 4532) := by
  have c32823 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32824 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32825 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_515_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row515 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_515_19
  simp only [← c32823, ← c32824, ← c32825] at e_515_19
  have hr := e_515_19
  linear_combination hr

theorem publicBatchWrapper86_f6567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 3) = a (.wire 24 27) * a (.virt 4533) := by
  have c32826 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32827 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32828 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_0
  simp only [← c32826, ← c32827, ← c32828] at e_516_0
  have hr := e_516_0
  linear_combination hr

theorem publicBatchWrapper86_f6568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 7) = a (.wire 24 27) * a (.virt 4534) := by
  have c32829 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32830 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32831 := (publicBatchWrapper86_copies1025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_516_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_1
  simp only [← c32829, ← c32830, ← c32831] at e_516_1
  have hr := e_516_1
  linear_combination hr

theorem publicBatchWrapper86_f6569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 11) = a (.wire 24 27) * a (.virt 4535) := by
  have c32832 := (publicBatchWrapper86_copies1026 a h).1
  have c32833 := (publicBatchWrapper86_copies1026 a h).2.1
  have c32834 := (publicBatchWrapper86_copies1026 a h).2.2.1
  have e_516_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_2
  simp only [← c32832, ← c32833, ← c32834] at e_516_2
  have hr := e_516_2
  linear_combination hr

theorem publicBatchWrapper86_f6570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 15) = a (.wire 24 27) * a (.virt 4536) := by
  have c32835 := (publicBatchWrapper86_copies1026 a h).2.2.2.1
  have c32836 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.1
  have c32837 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.1
  have e_516_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_3
  simp only [← c32835, ← c32836, ← c32837] at e_516_3
  have hr := e_516_3
  linear_combination hr

theorem publicBatchWrapper86_f6571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 19) = a (.wire 24 27) * a (.virt 4537) := by
  have c32838 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.1
  have c32839 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.1
  have c32840 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.1
  have e_516_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_4
  simp only [← c32838, ← c32839, ← c32840] at e_516_4
  have hr := e_516_4
  linear_combination hr

theorem publicBatchWrapper86_f6572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 23) = a (.wire 24 27) * a (.virt 4538) := by
  have c32841 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.1
  have c32842 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32843 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_5
  simp only [← c32841, ← c32842, ← c32843] at e_516_5
  have hr := e_516_5
  linear_combination hr

theorem publicBatchWrapper86_f6573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 27) = a (.wire 24 27) * a (.virt 4539) := by
  have c32844 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32845 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32846 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_6
  simp only [← c32844, ← c32845, ← c32846] at e_516_6
  have hr := e_516_6
  linear_combination hr

theorem publicBatchWrapper86_f6574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 31) = a (.wire 24 27) * a (.virt 4540) := by
  have c32847 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32848 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32849 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_7
  simp only [← c32847, ← c32848, ← c32849] at e_516_7
  have hr := e_516_7
  linear_combination hr

theorem publicBatchWrapper86_f6575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 35) = a (.wire 24 27) * a (.virt 4541) := by
  have c32850 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32851 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32852 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_8
  simp only [← c32850, ← c32851, ← c32852] at e_516_8
  have hr := e_516_8
  linear_combination hr

theorem publicBatchWrapper86_f6576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 39) = a (.wire 24 27) * a (.virt 4542) := by
  have c32853 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32854 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32855 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_9
  simp only [← c32853, ← c32854, ← c32855] at e_516_9
  have hr := e_516_9
  linear_combination hr

theorem publicBatchWrapper86_f6577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 43) = a (.wire 24 27) * a (.virt 4543) := by
  have c32856 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32857 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32858 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_10
  simp only [← c32856, ← c32857, ← c32858] at e_516_10
  have hr := e_516_10
  linear_combination hr

theorem publicBatchWrapper86_f6578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 47) = a (.wire 24 27) * a (.virt 4544) := by
  have c32859 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32860 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32861 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_11
  simp only [← c32859, ← c32860, ← c32861] at e_516_11
  have hr := e_516_11
  linear_combination hr

theorem publicBatchWrapper86_f6579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 51) = a (.wire 24 27) * a (.virt 4545) := by
  have c32862 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32863 := (publicBatchWrapper86_copies1026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32864 := (publicBatchWrapper86_copies1027 a h).1
  have e_516_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_12
  simp only [← c32862, ← c32863, ← c32864] at e_516_12
  have hr := e_516_12
  linear_combination hr

theorem publicBatchWrapper86_f6580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 55) = a (.wire 24 27) * a (.virt 4546) := by
  have c32865 := (publicBatchWrapper86_copies1027 a h).2.1
  have c32866 := (publicBatchWrapper86_copies1027 a h).2.2.1
  have c32867 := (publicBatchWrapper86_copies1027 a h).2.2.2.1
  have e_516_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_13
  simp only [← c32865, ← c32866, ← c32867] at e_516_13
  have hr := e_516_13
  linear_combination hr

theorem publicBatchWrapper86_f6581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 59) = a (.wire 24 27) * a (.virt 4547) := by
  have c32868 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.1
  have c32869 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.1
  have c32870 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.1
  have e_516_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_14
  simp only [← c32868, ← c32869, ← c32870] at e_516_14
  have hr := e_516_14
  linear_combination hr

theorem publicBatchWrapper86_f6582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 63) = a (.wire 24 27) * a (.virt 4548) := by
  have c32871 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.1
  have c32872 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.1
  have c32873 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.1
  have e_516_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_15
  simp only [← c32871, ← c32872, ← c32873] at e_516_15
  have hr := e_516_15
  linear_combination hr

theorem publicBatchWrapper86_f6583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 67) = a (.wire 24 27) * a (.virt 4549) := by
  have c32874 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32875 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32876 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_16
  simp only [← c32874, ← c32875, ← c32876] at e_516_16
  have hr := e_516_16
  linear_combination hr

theorem publicBatchWrapper86_f6584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 71) = a (.wire 24 27) * a (.virt 4550) := by
  have c32877 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32878 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32879 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_17
  simp only [← c32877, ← c32878, ← c32879] at e_516_17
  have hr := e_516_17
  linear_combination hr

theorem publicBatchWrapper86_f6585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 75) = a (.wire 24 27) * a (.virt 4551) := by
  have c32880 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32881 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32882 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_18
  simp only [← c32880, ← c32881, ← c32882] at e_516_18
  have hr := e_516_18
  linear_combination hr

theorem publicBatchWrapper86_f6586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 516 79) = a (.wire 24 27) * a (.virt 4552) := by
  have c32883 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32884 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32885 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_516_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row516 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_516_19
  simp only [← c32883, ← c32884, ← c32885] at e_516_19
  have hr := e_516_19
  linear_combination hr

theorem publicBatchWrapper86_f6587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 3) = a (.wire 24 27) * a (.virt 4553) := by
  have c32886 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32887 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32888 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_0
  simp only [← c32886, ← c32887, ← c32888] at e_517_0
  have hr := e_517_0
  linear_combination hr

theorem publicBatchWrapper86_f6588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 7) = a (.wire 24 27) * a (.virt 4554) := by
  have c32889 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32890 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32891 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_1
  simp only [← c32889, ← c32890, ← c32891] at e_517_1
  have hr := e_517_1
  linear_combination hr

theorem publicBatchWrapper86_f6589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 11) = a (.wire 24 27) * a (.virt 4555) := by
  have c32892 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32893 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32894 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_2
  simp only [← c32892, ← c32893, ← c32894] at e_517_2
  have hr := e_517_2
  linear_combination hr

theorem publicBatchWrapper86_f6590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 15) = a (.wire 24 27) * a (.virt 4556) := by
  have c32895 := (publicBatchWrapper86_copies1027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32896 := (publicBatchWrapper86_copies1028 a h).1
  have c32897 := (publicBatchWrapper86_copies1028 a h).2.1
  have e_517_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_3
  simp only [← c32895, ← c32896, ← c32897] at e_517_3
  have hr := e_517_3
  linear_combination hr

theorem publicBatchWrapper86_f6591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 19) = a (.wire 24 27) * a (.virt 4557) := by
  have c32898 := (publicBatchWrapper86_copies1028 a h).2.2.1
  have c32899 := (publicBatchWrapper86_copies1028 a h).2.2.2.1
  have c32900 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.1
  have e_517_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_4
  simp only [← c32898, ← c32899, ← c32900] at e_517_4
  have hr := e_517_4
  linear_combination hr

theorem publicBatchWrapper86_f6592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 23) = a (.wire 24 27) * a (.virt 4558) := by
  have c32901 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.1
  have c32902 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.1
  have c32903 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.1
  have e_517_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_5
  simp only [← c32901, ← c32902, ← c32903] at e_517_5
  have hr := e_517_5
  linear_combination hr

theorem publicBatchWrapper86_f6593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 27) = a (.wire 24 27) * a (.virt 4559) := by
  have c32904 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.1
  have c32905 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.1
  have c32906 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_517_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_6
  simp only [← c32904, ← c32905, ← c32906] at e_517_6
  have hr := e_517_6
  linear_combination hr

theorem publicBatchWrapper86_f6594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 31) = a (.wire 24 27) * a (.virt 4560) := by
  have c32907 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32908 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32909 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_7
  simp only [← c32907, ← c32908, ← c32909] at e_517_7
  have hr := e_517_7
  linear_combination hr

theorem publicBatchWrapper86_f6595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 35) = a (.wire 24 27) * a (.virt 4561) := by
  have c32910 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32911 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32912 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_8
  simp only [← c32910, ← c32911, ← c32912] at e_517_8
  have hr := e_517_8
  linear_combination hr

theorem publicBatchWrapper86_f6596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 39) = a (.wire 24 27) * a (.virt 4562) := by
  have c32913 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32914 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32915 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_9
  simp only [← c32913, ← c32914, ← c32915] at e_517_9
  have hr := e_517_9
  linear_combination hr

theorem publicBatchWrapper86_f6597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 43) = a (.wire 24 27) * a (.virt 4563) := by
  have c32916 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32917 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32918 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_10
  simp only [← c32916, ← c32917, ← c32918] at e_517_10
  have hr := e_517_10
  linear_combination hr

theorem publicBatchWrapper86_f6598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 47) = a (.wire 24 27) * a (.virt 4564) := by
  have c32919 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32920 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32921 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_11
  simp only [← c32919, ← c32920, ← c32921] at e_517_11
  have hr := e_517_11
  linear_combination hr

theorem publicBatchWrapper86_f6599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 51) = a (.wire 24 27) * a (.virt 4565) := by
  have c32922 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32923 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32924 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_12
  simp only [← c32922, ← c32923, ← c32924] at e_517_12
  have hr := e_517_12
  linear_combination hr

theorem publicBatchWrapper86_f6600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 55) = a (.wire 24 27) * a (.virt 4566) := by
  have c32925 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32926 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32927 := (publicBatchWrapper86_copies1028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_517_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_13
  simp only [← c32925, ← c32926, ← c32927] at e_517_13
  have hr := e_517_13
  linear_combination hr

theorem publicBatchWrapper86_f6601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 59) = a (.wire 24 27) * a (.virt 4567) := by
  have c32928 := (publicBatchWrapper86_copies1029 a h).1
  have c32929 := (publicBatchWrapper86_copies1029 a h).2.1
  have c32930 := (publicBatchWrapper86_copies1029 a h).2.2.1
  have e_517_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_14
  simp only [← c32928, ← c32929, ← c32930] at e_517_14
  have hr := e_517_14
  linear_combination hr

theorem publicBatchWrapper86_f6602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 63) = a (.wire 24 27) * a (.virt 4568) := by
  have c32931 := (publicBatchWrapper86_copies1029 a h).2.2.2.1
  have c32932 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.1
  have c32933 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.1
  have e_517_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_15
  simp only [← c32931, ← c32932, ← c32933] at e_517_15
  have hr := e_517_15
  linear_combination hr

theorem publicBatchWrapper86_f6603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 67) = a (.wire 24 27) * a (.virt 4569) := by
  have c32934 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.1
  have c32935 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.1
  have c32936 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.1
  have e_517_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_16
  simp only [← c32934, ← c32935, ← c32936] at e_517_16
  have hr := e_517_16
  linear_combination hr

theorem publicBatchWrapper86_f6604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 71) = a (.wire 24 63) * a (.virt 4610) := by
  have c32937 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.1
  have c32938 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32939 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_17
  simp only [← c32937, ← c32938, ← c32939] at e_517_17
  have hr := e_517_17
  linear_combination hr

theorem publicBatchWrapper86_f6605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 75) = a (.wire 24 63) * a (.virt 4611) := by
  have c32940 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32941 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32942 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_18
  simp only [← c32940, ← c32941, ← c32942] at e_517_18
  have hr := e_517_18
  linear_combination hr

theorem publicBatchWrapper86_f6606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 517 79) = a (.wire 24 63) * a (.virt 4612) := by
  have c32943 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32944 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32945 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_517_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row517 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_517_19
  simp only [← c32943, ← c32944, ← c32945] at e_517_19
  have hr := e_517_19
  linear_combination hr

theorem publicBatchWrapper86_f6607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 3) = a (.wire 24 63) * a (.virt 4613) := by
  have c32946 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32947 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32948 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_0
  simp only [← c32946, ← c32947, ← c32948] at e_518_0
  have hr := e_518_0
  linear_combination hr

theorem publicBatchWrapper86_f6608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 7) = a (.wire 24 63) * a (.virt 4614) := by
  have c32949 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32950 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32951 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_1
  simp only [← c32949, ← c32950, ← c32951] at e_518_1
  have hr := e_518_1
  linear_combination hr

theorem publicBatchWrapper86_f6609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 11) = a (.wire 24 63) * a (.virt 4615) := by
  have c32952 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32953 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32954 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_2
  simp only [← c32952, ← c32953, ← c32954] at e_518_2
  have hr := e_518_2
  linear_combination hr

theorem publicBatchWrapper86_f6610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 15) = a (.wire 24 63) * a (.virt 4616) := by
  have c32955 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32956 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32957 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_3
  simp only [← c32955, ← c32956, ← c32957] at e_518_3
  have hr := e_518_3
  linear_combination hr

theorem publicBatchWrapper86_f6611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 19) = a (.wire 24 63) * a (.virt 4617) := by
  have c32958 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32959 := (publicBatchWrapper86_copies1029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32960 := (publicBatchWrapper86_copies1030 a h).1
  have e_518_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_4
  simp only [← c32958, ← c32959, ← c32960] at e_518_4
  have hr := e_518_4
  linear_combination hr

theorem publicBatchWrapper86_f6612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 23) = a (.wire 24 63) * a (.virt 4618) := by
  have c32961 := (publicBatchWrapper86_copies1030 a h).2.1
  have c32962 := (publicBatchWrapper86_copies1030 a h).2.2.1
  have c32963 := (publicBatchWrapper86_copies1030 a h).2.2.2.1
  have e_518_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_5
  simp only [← c32961, ← c32962, ← c32963] at e_518_5
  have hr := e_518_5
  linear_combination hr

theorem publicBatchWrapper86_f6613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 27) = a (.wire 24 63) * a (.virt 4619) := by
  have c32964 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.1
  have c32965 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.1
  have c32966 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.1
  have e_518_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_6
  simp only [← c32964, ← c32965, ← c32966] at e_518_6
  have hr := e_518_6
  linear_combination hr

theorem publicBatchWrapper86_f6614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 31) = a (.wire 24 63) * a (.virt 4620) := by
  have c32967 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.1
  have c32968 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.1
  have c32969 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.1
  have e_518_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_7
  simp only [← c32967, ← c32968, ← c32969] at e_518_7
  have hr := e_518_7
  linear_combination hr

theorem publicBatchWrapper86_f6615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 35) = a (.wire 24 63) * a (.virt 4621) := by
  have c32970 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.1
  have c32971 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c32972 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_8
  simp only [← c32970, ← c32971, ← c32972] at e_518_8
  have hr := e_518_8
  linear_combination hr

theorem publicBatchWrapper86_f6616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 39) = a (.wire 24 63) * a (.virt 4622) := by
  have c32973 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32974 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32975 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_9
  simp only [← c32973, ← c32974, ← c32975] at e_518_9
  have hr := e_518_9
  linear_combination hr

theorem publicBatchWrapper86_f6617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 43) = a (.wire 24 63) * a (.virt 4623) := by
  have c32976 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32977 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32978 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_10
  simp only [← c32976, ← c32977, ← c32978] at e_518_10
  have hr := e_518_10
  linear_combination hr

theorem publicBatchWrapper86_f6618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 47) = a (.wire 24 63) * a (.virt 4624) := by
  have c32979 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32980 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32981 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_11
  simp only [← c32979, ← c32980, ← c32981] at e_518_11
  have hr := e_518_11
  linear_combination hr

theorem publicBatchWrapper86_f6619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 51) = a (.wire 24 63) * a (.virt 4625) := by
  have c32982 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32983 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32984 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_12
  simp only [← c32982, ← c32983, ← c32984] at e_518_12
  have hr := e_518_12
  linear_combination hr

theorem publicBatchWrapper86_f6620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 55) = a (.wire 24 63) * a (.virt 4626) := by
  have c32985 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32986 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32987 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_13
  simp only [← c32985, ← c32986, ← c32987] at e_518_13
  have hr := e_518_13
  linear_combination hr

theorem publicBatchWrapper86_f6621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 59) = a (.wire 24 63) * a (.virt 4627) := by
  have c32988 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32989 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c32990 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_14
  simp only [← c32988, ← c32989, ← c32990] at e_518_14
  have hr := e_518_14
  linear_combination hr

theorem publicBatchWrapper86_f6622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 63) = a (.wire 24 63) * a (.virt 4628) := by
  have c32991 := (publicBatchWrapper86_copies1030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c32992 := (publicBatchWrapper86_copies1031 a h).1
  have c32993 := (publicBatchWrapper86_copies1031 a h).2.1
  have e_518_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_15
  simp only [← c32991, ← c32992, ← c32993] at e_518_15
  have hr := e_518_15
  linear_combination hr

theorem publicBatchWrapper86_f6623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 67) = a (.wire 24 63) * a (.virt 4629) := by
  have c32994 := (publicBatchWrapper86_copies1031 a h).2.2.1
  have c32995 := (publicBatchWrapper86_copies1031 a h).2.2.2.1
  have c32996 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.1
  have e_518_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_16
  simp only [← c32994, ← c32995, ← c32996] at e_518_16
  have hr := e_518_16
  linear_combination hr

theorem publicBatchWrapper86_f6624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 71) = a (.wire 24 63) * a (.virt 4630) := by
  have c32997 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.1
  have c32998 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.1
  have c32999 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.1
  have e_518_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_17
  simp only [← c32997, ← c32998, ← c32999] at e_518_17
  have hr := e_518_17
  linear_combination hr

theorem publicBatchWrapper86_f6625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 75) = a (.wire 24 63) * a (.virt 4631) := by
  have c33000 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.1
  have c33001 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.1
  have c33002 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_518_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_18
  simp only [← c33000, ← c33001, ← c33002] at e_518_18
  have hr := e_518_18
  linear_combination hr

theorem publicBatchWrapper86_f6626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 518 79) = a (.wire 24 63) * a (.virt 4632) := by
  have c33003 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33004 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33005 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_518_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row518 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_518_19
  simp only [← c33003, ← c33004, ← c33005] at e_518_19
  have hr := e_518_19
  linear_combination hr

theorem publicBatchWrapper86_f6627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 3) = a (.wire 24 63) * a (.virt 4633) := by
  have c33006 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33007 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33008 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_0
  simp only [← c33006, ← c33007, ← c33008] at e_519_0
  have hr := e_519_0
  linear_combination hr

theorem publicBatchWrapper86_f6628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 7) = a (.wire 24 63) * a (.virt 4634) := by
  have c33009 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33010 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33011 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_1
  simp only [← c33009, ← c33010, ← c33011] at e_519_1
  have hr := e_519_1
  linear_combination hr

theorem publicBatchWrapper86_f6629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 11) = a (.wire 24 63) * a (.virt 4635) := by
  have c33012 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33013 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33014 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_2
  simp only [← c33012, ← c33013, ← c33014] at e_519_2
  have hr := e_519_2
  linear_combination hr

theorem publicBatchWrapper86_f6630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 15) = a (.wire 24 63) * a (.virt 4636) := by
  have c33015 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33016 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33017 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_3
  simp only [← c33015, ← c33016, ← c33017] at e_519_3
  have hr := e_519_3
  linear_combination hr

theorem publicBatchWrapper86_f6631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 19) = a (.wire 24 63) * a (.virt 4637) := by
  have c33018 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33019 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33020 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_4
  simp only [← c33018, ← c33019, ← c33020] at e_519_4
  have hr := e_519_4
  linear_combination hr

theorem publicBatchWrapper86_f6632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 23) = a (.wire 24 63) * a (.virt 4638) := by
  have c33021 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33022 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33023 := (publicBatchWrapper86_copies1031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_519_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_5
  simp only [← c33021, ← c33022, ← c33023] at e_519_5
  have hr := e_519_5
  linear_combination hr

theorem publicBatchWrapper86_f6633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 27) = a (.wire 24 63) * a (.virt 4639) := by
  have c33024 := (publicBatchWrapper86_copies1032 a h).1
  have c33025 := (publicBatchWrapper86_copies1032 a h).2.1
  have c33026 := (publicBatchWrapper86_copies1032 a h).2.2.1
  have e_519_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_6
  simp only [← c33024, ← c33025, ← c33026] at e_519_6
  have hr := e_519_6
  linear_combination hr

theorem publicBatchWrapper86_f6634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 31) = a (.wire 24 63) * a (.virt 4640) := by
  have c33027 := (publicBatchWrapper86_copies1032 a h).2.2.2.1
  have c33028 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.1
  have c33029 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.1
  have e_519_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_7
  simp only [← c33027, ← c33028, ← c33029] at e_519_7
  have hr := e_519_7
  linear_combination hr

theorem publicBatchWrapper86_f6635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 35) = a (.wire 24 63) * a (.virt 4641) := by
  have c33030 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.1
  have c33031 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.1
  have c33032 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.1
  have e_519_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_8
  simp only [← c33030, ← c33031, ← c33032] at e_519_8
  have hr := e_519_8
  linear_combination hr

theorem publicBatchWrapper86_f6636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 39) = a (.wire 24 63) * a (.virt 4642) := by
  have c33033 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.1
  have c33034 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33035 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_9
  simp only [← c33033, ← c33034, ← c33035] at e_519_9
  have hr := e_519_9
  linear_combination hr

theorem publicBatchWrapper86_f6637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 43) = a (.wire 24 63) * a (.virt 4643) := by
  have c33036 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33037 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33038 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_10
  simp only [← c33036, ← c33037, ← c33038] at e_519_10
  have hr := e_519_10
  linear_combination hr

theorem publicBatchWrapper86_f6638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 47) = a (.wire 24 63) * a (.virt 4644) := by
  have c33039 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33040 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33041 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_11
  simp only [← c33039, ← c33040, ← c33041] at e_519_11
  have hr := e_519_11
  linear_combination hr

theorem publicBatchWrapper86_f6639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 51) = a (.wire 24 63) * a (.virt 4645) := by
  have c33042 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33043 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33044 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_12
  simp only [← c33042, ← c33043, ← c33044] at e_519_12
  have hr := e_519_12
  linear_combination hr

theorem publicBatchWrapper86_f6640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 55) = a (.wire 24 63) * a (.virt 4646) := by
  have c33045 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33046 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33047 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_13
  simp only [← c33045, ← c33046, ← c33047] at e_519_13
  have hr := e_519_13
  linear_combination hr

theorem publicBatchWrapper86_f6641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 59) = a (.wire 24 63) * a (.virt 4647) := by
  have c33048 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33049 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33050 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_14
  simp only [← c33048, ← c33049, ← c33050] at e_519_14
  have hr := e_519_14
  linear_combination hr

theorem publicBatchWrapper86_f6642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 63) = a (.wire 24 63) * a (.virt 4648) := by
  have c33051 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33052 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33053 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_519_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_15
  simp only [← c33051, ← c33052, ← c33053] at e_519_15
  have hr := e_519_15
  linear_combination hr

theorem publicBatchWrapper86_f6643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 67) = a (.wire 24 63) * a (.virt 4649) := by
  have c33054 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33055 := (publicBatchWrapper86_copies1032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33056 := (publicBatchWrapper86_copies1033 a h).1
  have e_519_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_16
  simp only [← c33054, ← c33055, ← c33056] at e_519_16
  have hr := e_519_16
  linear_combination hr

theorem publicBatchWrapper86_f6644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 71) = a (.wire 24 63) * a (.virt 4650) := by
  have c33057 := (publicBatchWrapper86_copies1033 a h).2.1
  have c33058 := (publicBatchWrapper86_copies1033 a h).2.2.1
  have c33059 := (publicBatchWrapper86_copies1033 a h).2.2.2.1
  have e_519_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_17
  simp only [← c33057, ← c33058, ← c33059] at e_519_17
  have hr := e_519_17
  linear_combination hr

theorem publicBatchWrapper86_f6645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 75) = a (.wire 24 63) * a (.virt 4651) := by
  have c33060 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.1
  have c33061 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.1
  have c33062 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.1
  have e_519_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_18
  simp only [← c33060, ← c33061, ← c33062] at e_519_18
  have hr := e_519_18
  linear_combination hr

theorem publicBatchWrapper86_f6646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 519 79) = a (.wire 24 63) * a (.virt 4652) := by
  have c33063 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.1
  have c33064 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.1
  have c33065 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.1
  have e_519_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row519 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_519_19
  simp only [← c33063, ← c33064, ← c33065] at e_519_19
  have hr := e_519_19
  linear_combination hr

theorem publicBatchWrapper86_f6647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 3) = a (.wire 24 63) * a (.virt 4653) := by
  have c33066 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33067 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33068 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_0
  simp only [← c33066, ← c33067, ← c33068] at e_520_0
  have hr := e_520_0
  linear_combination hr

theorem publicBatchWrapper86_f6648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 7) = a (.wire 24 63) * a (.virt 4654) := by
  have c33069 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33070 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33071 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_1
  simp only [← c33069, ← c33070, ← c33071] at e_520_1
  have hr := e_520_1
  linear_combination hr

theorem publicBatchWrapper86_f6649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 11) = a (.wire 24 63) * a (.virt 4655) := by
  have c33072 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33073 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33074 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_2
  simp only [← c33072, ← c33073, ← c33074] at e_520_2
  have hr := e_520_2
  linear_combination hr

theorem publicBatchWrapper86_f6650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 15) = a (.wire 24 63) * a (.virt 4656) := by
  have c33075 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33076 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33077 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_3
  simp only [← c33075, ← c33076, ← c33077] at e_520_3
  have hr := e_520_3
  linear_combination hr

theorem publicBatchWrapper86_f6651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 19) = a (.wire 24 63) * a (.virt 4657) := by
  have c33078 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33079 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33080 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_4
  simp only [← c33078, ← c33079, ← c33080] at e_520_4
  have hr := e_520_4
  linear_combination hr

theorem publicBatchWrapper86_f6652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 23) = a (.wire 24 63) * a (.virt 4658) := by
  have c33081 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33082 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33083 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_5
  simp only [← c33081, ← c33082, ← c33083] at e_520_5
  have hr := e_520_5
  linear_combination hr

theorem publicBatchWrapper86_f6653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 27) = a (.wire 24 63) * a (.virt 4659) := by
  have c33084 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33085 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33086 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_6
  simp only [← c33084, ← c33085, ← c33086] at e_520_6
  have hr := e_520_6
  linear_combination hr

theorem publicBatchWrapper86_f6654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 31) = a (.wire 24 63) * a (.virt 4660) := by
  have c33087 := (publicBatchWrapper86_copies1033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33088 := (publicBatchWrapper86_copies1034 a h).1
  have c33089 := (publicBatchWrapper86_copies1034 a h).2.1
  have e_520_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_7
  simp only [← c33087, ← c33088, ← c33089] at e_520_7
  have hr := e_520_7
  linear_combination hr

theorem publicBatchWrapper86_f6655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 35) = a (.wire 24 63) * a (.virt 4661) := by
  have c33090 := (publicBatchWrapper86_copies1034 a h).2.2.1
  have c33091 := (publicBatchWrapper86_copies1034 a h).2.2.2.1
  have c33092 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.1
  have e_520_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_8
  simp only [← c33090, ← c33091, ← c33092] at e_520_8
  have hr := e_520_8
  linear_combination hr

theorem publicBatchWrapper86_f6656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 39) = a (.wire 24 63) * a (.virt 4662) := by
  have c33093 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.1
  have c33094 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.1
  have c33095 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.1
  have e_520_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_9
  simp only [← c33093, ← c33094, ← c33095] at e_520_9
  have hr := e_520_9
  linear_combination hr

theorem publicBatchWrapper86_f6657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 43) = a (.wire 24 63) * a (.virt 4663) := by
  have c33096 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.1
  have c33097 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.1
  have c33098 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_520_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_10
  simp only [← c33096, ← c33097, ← c33098] at e_520_10
  have hr := e_520_10
  linear_combination hr

theorem publicBatchWrapper86_f6658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 47) = a (.wire 24 63) * a (.virt 4664) := by
  have c33099 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33100 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33101 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_11
  simp only [← c33099, ← c33100, ← c33101] at e_520_11
  have hr := e_520_11
  linear_combination hr

theorem publicBatchWrapper86_f6659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 51) = a (.wire 24 63) * a (.virt 4665) := by
  have c33102 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33103 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33104 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_12
  simp only [← c33102, ← c33103, ← c33104] at e_520_12
  have hr := e_520_12
  linear_combination hr

theorem publicBatchWrapper86_f6660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 55) = a (.wire 24 63) * a (.virt 4666) := by
  have c33105 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33106 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33107 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_13
  simp only [← c33105, ← c33106, ← c33107] at e_520_13
  have hr := e_520_13
  linear_combination hr

theorem publicBatchWrapper86_f6661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 59) = a (.wire 24 63) * a (.virt 4667) := by
  have c33108 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33109 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33110 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_14
  simp only [← c33108, ← c33109, ← c33110] at e_520_14
  have hr := e_520_14
  linear_combination hr

theorem publicBatchWrapper86_f6662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 63) = a (.wire 24 63) * a (.virt 4668) := by
  have c33111 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33112 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33113 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_15
  simp only [← c33111, ← c33112, ← c33113] at e_520_15
  have hr := e_520_15
  linear_combination hr

theorem publicBatchWrapper86_f6663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 67) = a (.wire 24 63) * a (.virt 4669) := by
  have c33114 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33115 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33116 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_520_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_16
  simp only [← c33114, ← c33115, ← c33116] at e_520_16
  have hr := e_520_16
  linear_combination hr

theorem publicBatchWrapper86_f6664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 71) = a (.wire 24 63) * a (.virt 4670) := by
  have c33117 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33118 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33119 := (publicBatchWrapper86_copies1034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_520_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_17
  simp only [← c33117, ← c33118, ← c33119] at e_520_17
  have hr := e_520_17
  linear_combination hr

theorem publicBatchWrapper86_f6665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 75) = a (.wire 24 63) * a (.virt 4671) := by
  have c33120 := (publicBatchWrapper86_copies1035 a h).1
  have c33121 := (publicBatchWrapper86_copies1035 a h).2.1
  have c33122 := (publicBatchWrapper86_copies1035 a h).2.2.1
  have e_520_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_18
  simp only [← c33120, ← c33121, ← c33122] at e_520_18
  have hr := e_520_18
  linear_combination hr

theorem publicBatchWrapper86_f6666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 520 79) = a (.wire 24 63) * a (.virt 4672) := by
  have c33123 := (publicBatchWrapper86_copies1035 a h).2.2.2.1
  have c33124 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.1
  have c33125 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.1
  have e_520_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row520 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_520_19
  simp only [← c33123, ← c33124, ← c33125] at e_520_19
  have hr := e_520_19
  linear_combination hr

theorem publicBatchWrapper86_f6667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 3) = a (.wire 24 63) * a (.virt 4673) := by
  have c33126 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.1
  have c33127 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.1
  have c33128 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.1
  have e_521_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_0
  simp only [← c33126, ← c33127, ← c33128] at e_521_0
  have hr := e_521_0
  linear_combination hr

theorem publicBatchWrapper86_f6668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 7) = a (.wire 24 63) * a (.virt 4674) := by
  have c33129 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.1
  have c33130 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33131 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_1
  simp only [← c33129, ← c33130, ← c33131] at e_521_1
  have hr := e_521_1
  linear_combination hr

theorem publicBatchWrapper86_f6669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 11) = a (.wire 24 63) * a (.virt 4675) := by
  have c33132 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33133 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33134 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_2
  simp only [← c33132, ← c33133, ← c33134] at e_521_2
  have hr := e_521_2
  linear_combination hr

theorem publicBatchWrapper86_f6670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 15) = a (.wire 24 63) * a (.virt 4676) := by
  have c33135 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33136 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33137 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_3
  simp only [← c33135, ← c33136, ← c33137] at e_521_3
  have hr := e_521_3
  linear_combination hr

theorem publicBatchWrapper86_f6671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 19) = a (.wire 24 63) * a (.virt 4677) := by
  have c33138 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33139 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33140 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_4
  simp only [← c33138, ← c33139, ← c33140] at e_521_4
  have hr := e_521_4
  linear_combination hr

theorem publicBatchWrapper86_f6672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 23) = a (.wire 24 63) * a (.virt 4678) := by
  have c33141 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33142 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33143 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_5
  simp only [← c33141, ← c33142, ← c33143] at e_521_5
  have hr := e_521_5
  linear_combination hr

theorem publicBatchWrapper86_f6673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 27) = a (.wire 24 63) * a (.virt 4679) := by
  have c33144 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33145 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33146 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_6
  simp only [← c33144, ← c33145, ← c33146] at e_521_6
  have hr := e_521_6
  linear_combination hr

theorem publicBatchWrapper86_f6674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 31) = a (.wire 24 63) * a (.virt 4680) := by
  have c33147 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33148 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33149 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_7
  simp only [← c33147, ← c33148, ← c33149] at e_521_7
  have hr := e_521_7
  linear_combination hr

theorem publicBatchWrapper86_f6675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 35) = a (.wire 24 63) * a (.virt 4681) := by
  have c33150 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33151 := (publicBatchWrapper86_copies1035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33152 := (publicBatchWrapper86_copies1036 a h).1
  have e_521_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_8
  simp only [← c33150, ← c33151, ← c33152] at e_521_8
  have hr := e_521_8
  linear_combination hr

theorem publicBatchWrapper86_f6676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 39) = a (.wire 24 63) * a (.virt 4682) := by
  have c33153 := (publicBatchWrapper86_copies1036 a h).2.1
  have c33154 := (publicBatchWrapper86_copies1036 a h).2.2.1
  have c33155 := (publicBatchWrapper86_copies1036 a h).2.2.2.1
  have e_521_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_9
  simp only [← c33153, ← c33154, ← c33155] at e_521_9
  have hr := e_521_9
  linear_combination hr

theorem publicBatchWrapper86_f6677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 43) = a (.wire 24 63) * a (.virt 4683) := by
  have c33156 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.1
  have c33157 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.1
  have c33158 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.1
  have e_521_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_10
  simp only [← c33156, ← c33157, ← c33158] at e_521_10
  have hr := e_521_10
  linear_combination hr

theorem publicBatchWrapper86_f6678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 47) = a (.wire 24 63) * a (.virt 4684) := by
  have c33159 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.1
  have c33160 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.1
  have c33161 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.1
  have e_521_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_11
  simp only [← c33159, ← c33160, ← c33161] at e_521_11
  have hr := e_521_11
  linear_combination hr

theorem publicBatchWrapper86_f6679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 51) = a (.wire 24 63) * a (.virt 4685) := by
  have c33162 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33163 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33164 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_12
  simp only [← c33162, ← c33163, ← c33164] at e_521_12
  have hr := e_521_12
  linear_combination hr

theorem publicBatchWrapper86_f6680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 55) = a (.wire 24 63) * a (.virt 4686) := by
  have c33165 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33166 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33167 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_13
  simp only [← c33165, ← c33166, ← c33167] at e_521_13
  have hr := e_521_13
  linear_combination hr

theorem publicBatchWrapper86_f6681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 59) = a (.wire 24 63) * a (.virt 4687) := by
  have c33168 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33169 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33170 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_14
  simp only [← c33168, ← c33169, ← c33170] at e_521_14
  have hr := e_521_14
  linear_combination hr

theorem publicBatchWrapper86_f6682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 63) = a (.wire 24 63) * a (.virt 4688) := by
  have c33171 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33172 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33173 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_15
  simp only [← c33171, ← c33172, ← c33173] at e_521_15
  have hr := e_521_15
  linear_combination hr

theorem publicBatchWrapper86_f6683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 67) = a (.wire 24 63) * a (.virt 4689) := by
  have c33174 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33175 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33176 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_16
  simp only [← c33174, ← c33175, ← c33176] at e_521_16
  have hr := e_521_16
  linear_combination hr

theorem publicBatchWrapper86_f6684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 71) = a (.wire 24 63) * a (.virt 4690) := by
  have c33177 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33178 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33179 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_17
  simp only [← c33177, ← c33178, ← c33179] at e_521_17
  have hr := e_521_17
  linear_combination hr

theorem publicBatchWrapper86_f6685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 75) = a (.wire 24 63) * a (.virt 4691) := by
  have c33180 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33181 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33182 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_521_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_18
  simp only [← c33180, ← c33181, ← c33182] at e_521_18
  have hr := e_521_18
  linear_combination hr

theorem publicBatchWrapper86_f6686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 521 79) = a (.wire 24 63) * a (.virt 4692) := by
  have c33183 := (publicBatchWrapper86_copies1036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33184 := (publicBatchWrapper86_copies1037 a h).1
  have c33185 := (publicBatchWrapper86_copies1037 a h).2.1
  have e_521_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row521 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_521_19
  simp only [← c33183, ← c33184, ← c33185] at e_521_19
  have hr := e_521_19
  linear_combination hr

theorem publicBatchWrapper86_f6687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 3) = a (.wire 24 63) * a (.virt 4693) := by
  have c33186 := (publicBatchWrapper86_copies1037 a h).2.2.1
  have c33187 := (publicBatchWrapper86_copies1037 a h).2.2.2.1
  have c33188 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.1
  have e_522_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_0
  simp only [← c33186, ← c33187, ← c33188] at e_522_0
  have hr := e_522_0
  linear_combination hr

theorem publicBatchWrapper86_f6688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 7) = a (.wire 24 63) * a (.virt 4694) := by
  have c33189 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.1
  have c33190 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.1
  have c33191 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.1
  have e_522_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_1
  simp only [← c33189, ← c33190, ← c33191] at e_522_1
  have hr := e_522_1
  linear_combination hr

theorem publicBatchWrapper86_f6689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 11) = a (.wire 24 63) * a (.virt 4695) := by
  have c33192 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.1
  have c33193 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.1
  have c33194 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_522_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_2
  simp only [← c33192, ← c33193, ← c33194] at e_522_2
  have hr := e_522_2
  linear_combination hr

theorem publicBatchWrapper86_f6690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 15) = a (.wire 24 63) * a (.virt 4696) := by
  have c33195 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33196 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33197 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_3
  simp only [← c33195, ← c33196, ← c33197] at e_522_3
  have hr := e_522_3
  linear_combination hr

theorem publicBatchWrapper86_f6691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 19) = a (.wire 24 63) * a (.virt 4697) := by
  have c33198 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33199 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33200 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_4
  simp only [← c33198, ← c33199, ← c33200] at e_522_4
  have hr := e_522_4
  linear_combination hr

theorem publicBatchWrapper86_f6692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 23) = a (.wire 24 63) * a (.virt 4698) := by
  have c33201 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33202 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33203 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_5
  simp only [← c33201, ← c33202, ← c33203] at e_522_5
  have hr := e_522_5
  linear_combination hr

theorem publicBatchWrapper86_f6693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 27) = a (.wire 24 63) * a (.virt 4699) := by
  have c33204 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33205 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33206 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_6
  simp only [← c33204, ← c33205, ← c33206] at e_522_6
  have hr := e_522_6
  linear_combination hr

theorem publicBatchWrapper86_f6694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 31) = a (.wire 24 63) * a (.virt 4700) := by
  have c33207 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33208 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33209 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_7
  simp only [← c33207, ← c33208, ← c33209] at e_522_7
  have hr := e_522_7
  linear_combination hr

theorem publicBatchWrapper86_f6695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 35) = a (.wire 24 63) * a (.virt 4701) := by
  have c33210 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33211 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33212 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_8
  simp only [← c33210, ← c33211, ← c33212] at e_522_8
  have hr := e_522_8
  linear_combination hr

theorem publicBatchWrapper86_f6696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 39) = a (.wire 24 63) * a (.virt 4702) := by
  have c33213 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33214 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33215 := (publicBatchWrapper86_copies1037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_522_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_9
  simp only [← c33213, ← c33214, ← c33215] at e_522_9
  have hr := e_522_9
  linear_combination hr

theorem publicBatchWrapper86_f6697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 43) = a (.wire 24 63) * a (.virt 4703) := by
  have c33216 := (publicBatchWrapper86_copies1038 a h).1
  have c33217 := (publicBatchWrapper86_copies1038 a h).2.1
  have c33218 := (publicBatchWrapper86_copies1038 a h).2.2.1
  have e_522_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_10
  simp only [← c33216, ← c33217, ← c33218] at e_522_10
  have hr := e_522_10
  linear_combination hr

theorem publicBatchWrapper86_f6698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 47) = a (.wire 24 63) * a (.virt 4704) := by
  have c33219 := (publicBatchWrapper86_copies1038 a h).2.2.2.1
  have c33220 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.1
  have c33221 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.1
  have e_522_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_11
  simp only [← c33219, ← c33220, ← c33221] at e_522_11
  have hr := e_522_11
  linear_combination hr

theorem publicBatchWrapper86_f6699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 51) = a (.wire 24 63) * a (.virt 4705) := by
  have c33222 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.1
  have c33223 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.1
  have c33224 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.1
  have e_522_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_12
  simp only [← c33222, ← c33223, ← c33224] at e_522_12
  have hr := e_522_12
  linear_combination hr

theorem publicBatchWrapper86_f6700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 55) = a (.wire 24 63) * a (.virt 4706) := by
  have c33225 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.1
  have c33226 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33227 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_13
  simp only [← c33225, ← c33226, ← c33227] at e_522_13
  have hr := e_522_13
  linear_combination hr

theorem publicBatchWrapper86_f6701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 59) = a (.wire 24 63) * a (.virt 4707) := by
  have c33228 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33229 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33230 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_14
  simp only [← c33228, ← c33229, ← c33230] at e_522_14
  have hr := e_522_14
  linear_combination hr

theorem publicBatchWrapper86_f6702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 63) = a (.wire 24 63) * a (.virt 4708) := by
  have c33231 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33232 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33233 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_15
  simp only [← c33231, ← c33232, ← c33233] at e_522_15
  have hr := e_522_15
  linear_combination hr

theorem publicBatchWrapper86_f6703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 67) = a (.wire 24 63) * a (.virt 4709) := by
  have c33234 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33235 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33236 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_16
  simp only [← c33234, ← c33235, ← c33236] at e_522_16
  have hr := e_522_16
  linear_combination hr

theorem publicBatchWrapper86_f6704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 71) = a (.wire 24 63) * a (.virt 4710) := by
  have c33237 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33238 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33239 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_17
  simp only [← c33237, ← c33238, ← c33239] at e_522_17
  have hr := e_522_17
  linear_combination hr

theorem publicBatchWrapper86_f6705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 75) = a (.wire 24 63) * a (.virt 4711) := by
  have c33240 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33241 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33242 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_18
  simp only [← c33240, ← c33241, ← c33242] at e_522_18
  have hr := e_522_18
  linear_combination hr

theorem publicBatchWrapper86_f6706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 522 79) = a (.wire 24 63) * a (.virt 4712) := by
  have c33243 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33244 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33245 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_522_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row522 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_522_19
  simp only [← c33243, ← c33244, ← c33245] at e_522_19
  have hr := e_522_19
  linear_combination hr

theorem publicBatchWrapper86_f6707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 3) = a (.wire 24 63) * a (.virt 4713) := by
  have c33246 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33247 := (publicBatchWrapper86_copies1038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33248 := (publicBatchWrapper86_copies1039 a h).1
  have e_523_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_0
  simp only [← c33246, ← c33247, ← c33248] at e_523_0
  have hr := e_523_0
  linear_combination hr

theorem publicBatchWrapper86_f6708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 7) = a (.wire 24 63) * a (.virt 4714) := by
  have c33249 := (publicBatchWrapper86_copies1039 a h).2.1
  have c33250 := (publicBatchWrapper86_copies1039 a h).2.2.1
  have c33251 := (publicBatchWrapper86_copies1039 a h).2.2.2.1
  have e_523_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_1
  simp only [← c33249, ← c33250, ← c33251] at e_523_1
  have hr := e_523_1
  linear_combination hr

theorem publicBatchWrapper86_f6709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 11) = a (.wire 24 63) * a (.virt 4715) := by
  have c33252 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.1
  have c33253 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.1
  have c33254 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.1
  have e_523_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_2
  simp only [← c33252, ← c33253, ← c33254] at e_523_2
  have hr := e_523_2
  linear_combination hr

theorem publicBatchWrapper86_f6710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 15) = a (.wire 24 63) * a (.virt 4716) := by
  have c33255 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.1
  have c33256 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.1
  have c33257 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.1
  have e_523_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_3
  simp only [← c33255, ← c33256, ← c33257] at e_523_3
  have hr := e_523_3
  linear_combination hr

theorem publicBatchWrapper86_f6711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 19) = a (.wire 24 63) * a (.virt 4717) := by
  have c33258 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33259 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33260 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_4
  simp only [← c33258, ← c33259, ← c33260] at e_523_4
  have hr := e_523_4
  linear_combination hr

theorem publicBatchWrapper86_f6712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 23) = a (.wire 24 63) * a (.virt 4718) := by
  have c33261 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33262 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33263 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_5
  simp only [← c33261, ← c33262, ← c33263] at e_523_5
  have hr := e_523_5
  linear_combination hr

theorem publicBatchWrapper86_f6713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 27) = a (.wire 24 63) * a (.virt 4719) := by
  have c33264 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33265 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33266 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_6
  simp only [← c33264, ← c33265, ← c33266] at e_523_6
  have hr := e_523_6
  linear_combination hr

theorem publicBatchWrapper86_f6714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 31) = a (.wire 24 63) * a (.virt 4720) := by
  have c33267 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33268 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33269 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_7
  simp only [← c33267, ← c33268, ← c33269] at e_523_7
  have hr := e_523_7
  linear_combination hr

theorem publicBatchWrapper86_f6715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 35) = a (.wire 24 63) * a (.virt 4721) := by
  have c33270 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33271 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33272 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_8
  simp only [← c33270, ← c33271, ← c33272] at e_523_8
  have hr := e_523_8
  linear_combination hr

theorem publicBatchWrapper86_f6716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 39) = a (.wire 24 63) * a (.virt 4722) := by
  have c33273 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33274 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33275 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_9
  simp only [← c33273, ← c33274, ← c33275] at e_523_9
  have hr := e_523_9
  linear_combination hr

theorem publicBatchWrapper86_f6717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 43) = a (.wire 24 63) * a (.virt 4723) := by
  have c33276 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33277 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33278 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_10
  simp only [← c33276, ← c33277, ← c33278] at e_523_10
  have hr := e_523_10
  linear_combination hr

theorem publicBatchWrapper86_f6718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 47) = a (.wire 24 63) * a (.virt 4724) := by
  have c33279 := (publicBatchWrapper86_copies1039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33280 := (publicBatchWrapper86_copies1040 a h).1
  have c33281 := (publicBatchWrapper86_copies1040 a h).2.1
  have e_523_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_11
  simp only [← c33279, ← c33280, ← c33281] at e_523_11
  have hr := e_523_11
  linear_combination hr

theorem publicBatchWrapper86_f6719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 51) = a (.wire 24 63) * a (.virt 4725) := by
  have c33282 := (publicBatchWrapper86_copies1040 a h).2.2.1
  have c33283 := (publicBatchWrapper86_copies1040 a h).2.2.2.1
  have c33284 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.1
  have e_523_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_12
  simp only [← c33282, ← c33283, ← c33284] at e_523_12
  have hr := e_523_12
  linear_combination hr

theorem publicBatchWrapper86_f6720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 55) = a (.wire 24 63) * a (.virt 4726) := by
  have c33285 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.1
  have c33286 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.1
  have c33287 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.1
  have e_523_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_13
  simp only [← c33285, ← c33286, ← c33287] at e_523_13
  have hr := e_523_13
  linear_combination hr

theorem publicBatchWrapper86_f6721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 59) = a (.wire 24 63) * a (.virt 4727) := by
  have c33288 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.1
  have c33289 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.1
  have c33290 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_523_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_14
  simp only [← c33288, ← c33289, ← c33290] at e_523_14
  have hr := e_523_14
  linear_combination hr

theorem publicBatchWrapper86_f6722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 63) = a (.wire 24 63) * a (.virt 4728) := by
  have c33291 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33292 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33293 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_15
  simp only [← c33291, ← c33292, ← c33293] at e_523_15
  have hr := e_523_15
  linear_combination hr

theorem publicBatchWrapper86_f6723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 67) = a (.wire 24 63) * a (.virt 4729) := by
  have c33294 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33295 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33296 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_16
  simp only [← c33294, ← c33295, ← c33296] at e_523_16
  have hr := e_523_16
  linear_combination hr

theorem publicBatchWrapper86_f6724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 71) = a (.wire 24 63) * a (.virt 4730) := by
  have c33297 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33298 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33299 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_17
  simp only [← c33297, ← c33298, ← c33299] at e_523_17
  have hr := e_523_17
  linear_combination hr

theorem publicBatchWrapper86_f6725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 75) = a (.wire 24 63) * a (.virt 4731) := by
  have c33300 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33301 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33302 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_18
  simp only [← c33300, ← c33301, ← c33302] at e_523_18
  have hr := e_523_18
  linear_combination hr

theorem publicBatchWrapper86_f6726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 523 79) = a (.wire 24 63) * a (.virt 4732) := by
  have c33303 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33304 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33305 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_523_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row523 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_523_19
  simp only [← c33303, ← c33304, ← c33305] at e_523_19
  have hr := e_523_19
  linear_combination hr

theorem publicBatchWrapper86_f6727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 3) = a (.wire 24 63) * a (.virt 4733) := by
  have c33306 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33307 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33308 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_0
  simp only [← c33306, ← c33307, ← c33308] at e_524_0
  have hr := e_524_0
  linear_combination hr

theorem publicBatchWrapper86_f6728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 7) = a (.wire 24 63) * a (.virt 4734) := by
  have c33309 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33310 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33311 := (publicBatchWrapper86_copies1040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_524_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_1
  simp only [← c33309, ← c33310, ← c33311] at e_524_1
  have hr := e_524_1
  linear_combination hr

theorem publicBatchWrapper86_f6729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 11) = a (.wire 24 63) * a (.virt 4735) := by
  have c33312 := (publicBatchWrapper86_copies1041 a h).1
  have c33313 := (publicBatchWrapper86_copies1041 a h).2.1
  have c33314 := (publicBatchWrapper86_copies1041 a h).2.2.1
  have e_524_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_2
  simp only [← c33312, ← c33313, ← c33314] at e_524_2
  have hr := e_524_2
  linear_combination hr

theorem publicBatchWrapper86_f6730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 15) = a (.wire 24 63) * a (.virt 4736) := by
  have c33315 := (publicBatchWrapper86_copies1041 a h).2.2.2.1
  have c33316 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.1
  have c33317 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.1
  have e_524_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_3
  simp only [← c33315, ← c33316, ← c33317] at e_524_3
  have hr := e_524_3
  linear_combination hr

theorem publicBatchWrapper86_f6731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 19) = a (.wire 24 63) * a (.virt 4737) := by
  have c33318 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.1
  have c33319 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.1
  have c33320 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.1
  have e_524_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_4
  simp only [← c33318, ← c33319, ← c33320] at e_524_4
  have hr := e_524_4
  linear_combination hr

theorem publicBatchWrapper86_f6732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 23) = a (.wire 24 63) * a (.virt 4738) := by
  have c33321 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.1
  have c33322 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33323 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_5
  simp only [← c33321, ← c33322, ← c33323] at e_524_5
  have hr := e_524_5
  linear_combination hr

theorem publicBatchWrapper86_f6733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 27) = a (.wire 24 63) * a (.virt 4739) := by
  have c33324 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33325 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33326 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_6
  simp only [← c33324, ← c33325, ← c33326] at e_524_6
  have hr := e_524_6
  linear_combination hr

theorem publicBatchWrapper86_f6734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 31) = a (.wire 24 63) * a (.virt 4740) := by
  have c33327 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33328 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33329 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_7
  simp only [← c33327, ← c33328, ← c33329] at e_524_7
  have hr := e_524_7
  linear_combination hr

theorem publicBatchWrapper86_f6735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 35) = a (.wire 24 63) * a (.virt 4741) := by
  have c33330 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33331 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33332 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_8
  simp only [← c33330, ← c33331, ← c33332] at e_524_8
  have hr := e_524_8
  linear_combination hr

theorem publicBatchWrapper86_f6736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 39) = a (.wire 24 63) * a (.virt 4742) := by
  have c33333 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33334 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33335 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_9
  simp only [← c33333, ← c33334, ← c33335] at e_524_9
  have hr := e_524_9
  linear_combination hr

theorem publicBatchWrapper86_f6737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 43) = a (.wire 24 63) * a (.virt 4743) := by
  have c33336 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33337 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33338 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_10
  simp only [← c33336, ← c33337, ← c33338] at e_524_10
  have hr := e_524_10
  linear_combination hr

theorem publicBatchWrapper86_f6738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 47) = a (.wire 24 63) * a (.virt 4744) := by
  have c33339 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33340 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33341 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_11
  simp only [← c33339, ← c33340, ← c33341] at e_524_11
  have hr := e_524_11
  linear_combination hr

theorem publicBatchWrapper86_f6739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 51) = a (.wire 24 63) * a (.virt 4745) := by
  have c33342 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33343 := (publicBatchWrapper86_copies1041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33344 := (publicBatchWrapper86_copies1042 a h).1
  have e_524_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_12
  simp only [← c33342, ← c33343, ← c33344] at e_524_12
  have hr := e_524_12
  linear_combination hr

theorem publicBatchWrapper86_f6740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 55) = a (.wire 24 63) * a (.virt 4746) := by
  have c33345 := (publicBatchWrapper86_copies1042 a h).2.1
  have c33346 := (publicBatchWrapper86_copies1042 a h).2.2.1
  have c33347 := (publicBatchWrapper86_copies1042 a h).2.2.2.1
  have e_524_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_13
  simp only [← c33345, ← c33346, ← c33347] at e_524_13
  have hr := e_524_13
  linear_combination hr

theorem publicBatchWrapper86_f6741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 59) = a (.wire 24 63) * a (.virt 4747) := by
  have c33348 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.1
  have c33349 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.1
  have c33350 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.1
  have e_524_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_14
  simp only [← c33348, ← c33349, ← c33350] at e_524_14
  have hr := e_524_14
  linear_combination hr

theorem publicBatchWrapper86_f6742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 63) = a (.wire 24 63) * a (.virt 4748) := by
  have c33351 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.1
  have c33352 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.1
  have c33353 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.1
  have e_524_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_15
  simp only [← c33351, ← c33352, ← c33353] at e_524_15
  have hr := e_524_15
  linear_combination hr

theorem publicBatchWrapper86_f6743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 67) = a (.wire 24 63) * a (.virt 4749) := by
  have c33354 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33355 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33356 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_16
  simp only [← c33354, ← c33355, ← c33356] at e_524_16
  have hr := e_524_16
  linear_combination hr

theorem publicBatchWrapper86_f6744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 71) = a (.wire 24 63) * a (.virt 4750) := by
  have c33357 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33358 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33359 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_17
  simp only [← c33357, ← c33358, ← c33359] at e_524_17
  have hr := e_524_17
  linear_combination hr

theorem publicBatchWrapper86_f6745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 75) = a (.wire 24 63) * a (.virt 4751) := by
  have c33360 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33361 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33362 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_18
  simp only [← c33360, ← c33361, ← c33362] at e_524_18
  have hr := e_524_18
  linear_combination hr

theorem publicBatchWrapper86_f6746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 524 79) = a (.wire 24 63) * a (.virt 4752) := by
  have c33363 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33364 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33365 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_524_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row524 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_524_19
  simp only [← c33363, ← c33364, ← c33365] at e_524_19
  have hr := e_524_19
  linear_combination hr

theorem publicBatchWrapper86_f6747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 3) = a (.wire 24 63) * a (.virt 4753) := by
  have c33366 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33367 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33368 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_0
  simp only [← c33366, ← c33367, ← c33368] at e_525_0
  have hr := e_525_0
  linear_combination hr

theorem publicBatchWrapper86_f6748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 7) = a (.wire 24 63) * a (.virt 4754) := by
  have c33369 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33370 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33371 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_1
  simp only [← c33369, ← c33370, ← c33371] at e_525_1
  have hr := e_525_1
  linear_combination hr

theorem publicBatchWrapper86_f6749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 11) = a (.wire 24 63) * a (.virt 4755) := by
  have c33372 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33373 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33374 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_2
  simp only [← c33372, ← c33373, ← c33374] at e_525_2
  have hr := e_525_2
  linear_combination hr

theorem publicBatchWrapper86_f6750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 15) = a (.wire 24 63) * a (.virt 4756) := by
  have c33375 := (publicBatchWrapper86_copies1042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33376 := (publicBatchWrapper86_copies1043 a h).1
  have c33377 := (publicBatchWrapper86_copies1043 a h).2.1
  have e_525_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_3
  simp only [← c33375, ← c33376, ← c33377] at e_525_3
  have hr := e_525_3
  linear_combination hr

theorem publicBatchWrapper86_f6751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 19) = a (.wire 24 63) * a (.virt 4757) := by
  have c33378 := (publicBatchWrapper86_copies1043 a h).2.2.1
  have c33379 := (publicBatchWrapper86_copies1043 a h).2.2.2.1
  have c33380 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.1
  have e_525_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_4
  simp only [← c33378, ← c33379, ← c33380] at e_525_4
  have hr := e_525_4
  linear_combination hr

theorem publicBatchWrapper86_f6752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 23) = a (.wire 24 63) * a (.virt 4758) := by
  have c33381 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.1
  have c33382 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.1
  have c33383 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.1
  have e_525_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_5
  simp only [← c33381, ← c33382, ← c33383] at e_525_5
  have hr := e_525_5
  linear_combination hr

theorem publicBatchWrapper86_f6753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 27) = a (.wire 24 63) * a (.virt 4759) := by
  have c33384 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.1
  have c33385 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.1
  have c33386 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_525_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_6
  simp only [← c33384, ← c33385, ← c33386] at e_525_6
  have hr := e_525_6
  linear_combination hr

theorem publicBatchWrapper86_f6754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 31) = a (.wire 24 63) * a (.virt 4760) := by
  have c33387 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33388 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33389 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_7
  simp only [← c33387, ← c33388, ← c33389] at e_525_7
  have hr := e_525_7
  linear_combination hr

theorem publicBatchWrapper86_f6755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 35) = a (.wire 24 63) * a (.virt 4761) := by
  have c33390 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33391 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33392 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_8
  simp only [← c33390, ← c33391, ← c33392] at e_525_8
  have hr := e_525_8
  linear_combination hr

theorem publicBatchWrapper86_f6756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 39) = a (.wire 24 63) * a (.virt 4762) := by
  have c33393 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33394 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33395 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_9
  simp only [← c33393, ← c33394, ← c33395] at e_525_9
  have hr := e_525_9
  linear_combination hr

theorem publicBatchWrapper86_f6757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 43) = a (.wire 24 63) * a (.virt 4763) := by
  have c33396 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33397 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33398 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_10
  simp only [← c33396, ← c33397, ← c33398] at e_525_10
  have hr := e_525_10
  linear_combination hr

theorem publicBatchWrapper86_f6758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 47) = a (.wire 24 63) * a (.virt 4764) := by
  have c33399 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33400 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33401 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_11
  simp only [← c33399, ← c33400, ← c33401] at e_525_11
  have hr := e_525_11
  linear_combination hr

theorem publicBatchWrapper86_f6759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 51) = a (.wire 24 63) * a (.virt 4765) := by
  have c33402 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33403 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33404 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_12
  simp only [← c33402, ← c33403, ← c33404] at e_525_12
  have hr := e_525_12
  linear_combination hr

theorem publicBatchWrapper86_f6760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 55) = a (.wire 24 63) * a (.virt 4766) := by
  have c33405 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33406 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33407 := (publicBatchWrapper86_copies1043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_525_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_13
  simp only [← c33405, ← c33406, ← c33407] at e_525_13
  have hr := e_525_13
  linear_combination hr

theorem publicBatchWrapper86_f6761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 59) = a (.wire 24 63) * a (.virt 4767) := by
  have c33408 := (publicBatchWrapper86_copies1044 a h).1
  have c33409 := (publicBatchWrapper86_copies1044 a h).2.1
  have c33410 := (publicBatchWrapper86_copies1044 a h).2.2.1
  have e_525_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_14
  simp only [← c33408, ← c33409, ← c33410] at e_525_14
  have hr := e_525_14
  linear_combination hr

theorem publicBatchWrapper86_f6762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 63) = a (.wire 24 63) * a (.virt 4768) := by
  have c33411 := (publicBatchWrapper86_copies1044 a h).2.2.2.1
  have c33412 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.1
  have c33413 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.1
  have e_525_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_15
  simp only [← c33411, ← c33412, ← c33413] at e_525_15
  have hr := e_525_15
  linear_combination hr

theorem publicBatchWrapper86_f6763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 67) = a (.wire 24 63) * a (.virt 4769) := by
  have c33414 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.1
  have c33415 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.1
  have c33416 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.1
  have e_525_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_16
  simp only [← c33414, ← c33415, ← c33416] at e_525_16
  have hr := e_525_16
  linear_combination hr

theorem publicBatchWrapper86_f6764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 71) = a (.wire 27 19) * a (.virt 4810) := by
  have c33417 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.1
  have c33418 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33419 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_17
  simp only [← c33417, ← c33418, ← c33419] at e_525_17
  have hr := e_525_17
  linear_combination hr

theorem publicBatchWrapper86_f6765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 75) = a (.wire 27 19) * a (.virt 4811) := by
  have c33420 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33421 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33422 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_18
  simp only [← c33420, ← c33421, ← c33422] at e_525_18
  have hr := e_525_18
  linear_combination hr

theorem publicBatchWrapper86_f6766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 525 79) = a (.wire 27 19) * a (.virt 4812) := by
  have c33423 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33424 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33425 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_525_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row525 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_525_19
  simp only [← c33423, ← c33424, ← c33425] at e_525_19
  have hr := e_525_19
  linear_combination hr

theorem publicBatchWrapper86_f6767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 3) = a (.wire 27 19) * a (.virt 4813) := by
  have c33426 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33427 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33428 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_0
  simp only [← c33426, ← c33427, ← c33428] at e_526_0
  have hr := e_526_0
  linear_combination hr

theorem publicBatchWrapper86_f6768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 7) = a (.wire 27 19) * a (.virt 4814) := by
  have c33429 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33430 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33431 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_1
  simp only [← c33429, ← c33430, ← c33431] at e_526_1
  have hr := e_526_1
  linear_combination hr

theorem publicBatchWrapper86_f6769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 11) = a (.wire 27 19) * a (.virt 4815) := by
  have c33432 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33433 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33434 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_2
  simp only [← c33432, ← c33433, ← c33434] at e_526_2
  have hr := e_526_2
  linear_combination hr

theorem publicBatchWrapper86_f6770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 15) = a (.wire 27 19) * a (.virt 4816) := by
  have c33435 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33436 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33437 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_3
  simp only [← c33435, ← c33436, ← c33437] at e_526_3
  have hr := e_526_3
  linear_combination hr

theorem publicBatchWrapper86_f6771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 19) = a (.wire 27 19) * a (.virt 4817) := by
  have c33438 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33439 := (publicBatchWrapper86_copies1044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33440 := (publicBatchWrapper86_copies1045 a h).1
  have e_526_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_4
  simp only [← c33438, ← c33439, ← c33440] at e_526_4
  have hr := e_526_4
  linear_combination hr

theorem publicBatchWrapper86_f6772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 23) = a (.wire 27 19) * a (.virt 4818) := by
  have c33441 := (publicBatchWrapper86_copies1045 a h).2.1
  have c33442 := (publicBatchWrapper86_copies1045 a h).2.2.1
  have c33443 := (publicBatchWrapper86_copies1045 a h).2.2.2.1
  have e_526_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_5
  simp only [← c33441, ← c33442, ← c33443] at e_526_5
  have hr := e_526_5
  linear_combination hr

theorem publicBatchWrapper86_f6773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 27) = a (.wire 27 19) * a (.virt 4819) := by
  have c33444 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.1
  have c33445 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.1
  have c33446 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.1
  have e_526_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_6
  simp only [← c33444, ← c33445, ← c33446] at e_526_6
  have hr := e_526_6
  linear_combination hr

theorem publicBatchWrapper86_f6774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 31) = a (.wire 27 19) * a (.virt 4820) := by
  have c33447 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.1
  have c33448 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.1
  have c33449 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.1
  have e_526_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_7
  simp only [← c33447, ← c33448, ← c33449] at e_526_7
  have hr := e_526_7
  linear_combination hr

theorem publicBatchWrapper86_f6775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 35) = a (.wire 27 19) * a (.virt 4821) := by
  have c33450 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33451 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33452 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_8
  simp only [← c33450, ← c33451, ← c33452] at e_526_8
  have hr := e_526_8
  linear_combination hr

theorem publicBatchWrapper86_f6776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 39) = a (.wire 27 19) * a (.virt 4822) := by
  have c33453 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33454 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33455 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_9
  simp only [← c33453, ← c33454, ← c33455] at e_526_9
  have hr := e_526_9
  linear_combination hr

theorem publicBatchWrapper86_f6777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 43) = a (.wire 27 19) * a (.virt 4823) := by
  have c33456 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33457 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33458 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_10
  simp only [← c33456, ← c33457, ← c33458] at e_526_10
  have hr := e_526_10
  linear_combination hr

theorem publicBatchWrapper86_f6778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 47) = a (.wire 27 19) * a (.virt 4824) := by
  have c33459 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33460 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33461 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_11
  simp only [← c33459, ← c33460, ← c33461] at e_526_11
  have hr := e_526_11
  linear_combination hr

theorem publicBatchWrapper86_f6779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 51) = a (.wire 27 19) * a (.virt 4825) := by
  have c33462 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33463 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33464 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_12
  simp only [← c33462, ← c33463, ← c33464] at e_526_12
  have hr := e_526_12
  linear_combination hr

theorem publicBatchWrapper86_f6780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 55) = a (.wire 27 19) * a (.virt 4826) := by
  have c33465 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33466 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33467 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_13
  simp only [← c33465, ← c33466, ← c33467] at e_526_13
  have hr := e_526_13
  linear_combination hr

theorem publicBatchWrapper86_f6781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 59) = a (.wire 27 19) * a (.virt 4827) := by
  have c33468 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33469 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33470 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_14
  simp only [← c33468, ← c33469, ← c33470] at e_526_14
  have hr := e_526_14
  linear_combination hr

theorem publicBatchWrapper86_f6782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 63) = a (.wire 27 19) * a (.virt 4828) := by
  have c33471 := (publicBatchWrapper86_copies1045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33472 := (publicBatchWrapper86_copies1046 a h).1
  have c33473 := (publicBatchWrapper86_copies1046 a h).2.1
  have e_526_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_15
  simp only [← c33471, ← c33472, ← c33473] at e_526_15
  have hr := e_526_15
  linear_combination hr

theorem publicBatchWrapper86_f6783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 67) = a (.wire 27 19) * a (.virt 4829) := by
  have c33474 := (publicBatchWrapper86_copies1046 a h).2.2.1
  have c33475 := (publicBatchWrapper86_copies1046 a h).2.2.2.1
  have c33476 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.1
  have e_526_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_16
  simp only [← c33474, ← c33475, ← c33476] at e_526_16
  have hr := e_526_16
  linear_combination hr

theorem publicBatchWrapper86_f6784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 71) = a (.wire 27 19) * a (.virt 4830) := by
  have c33477 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.1
  have c33478 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.1
  have c33479 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.1
  have e_526_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_17
  simp only [← c33477, ← c33478, ← c33479] at e_526_17
  have hr := e_526_17
  linear_combination hr

theorem publicBatchWrapper86_f6785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 75) = a (.wire 27 19) * a (.virt 4831) := by
  have c33480 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.1
  have c33481 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.1
  have c33482 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_526_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_18
  simp only [← c33480, ← c33481, ← c33482] at e_526_18
  have hr := e_526_18
  linear_combination hr

theorem publicBatchWrapper86_f6786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 526 79) = a (.wire 27 19) * a (.virt 4832) := by
  have c33483 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33484 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33485 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_526_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row526 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_526_19
  simp only [← c33483, ← c33484, ← c33485] at e_526_19
  have hr := e_526_19
  linear_combination hr

theorem publicBatchWrapper86_f6787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 3) = a (.wire 27 19) * a (.virt 4833) := by
  have c33486 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33487 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33488 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_0
  simp only [← c33486, ← c33487, ← c33488] at e_527_0
  have hr := e_527_0
  linear_combination hr

theorem publicBatchWrapper86_f6788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 7) = a (.wire 27 19) * a (.virt 4834) := by
  have c33489 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33490 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33491 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_1
  simp only [← c33489, ← c33490, ← c33491] at e_527_1
  have hr := e_527_1
  linear_combination hr

theorem publicBatchWrapper86_f6789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 11) = a (.wire 27 19) * a (.virt 4835) := by
  have c33492 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33493 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33494 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_2
  simp only [← c33492, ← c33493, ← c33494] at e_527_2
  have hr := e_527_2
  linear_combination hr

theorem publicBatchWrapper86_f6790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 15) = a (.wire 27 19) * a (.virt 4836) := by
  have c33495 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33496 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33497 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_3
  simp only [← c33495, ← c33496, ← c33497] at e_527_3
  have hr := e_527_3
  linear_combination hr

theorem publicBatchWrapper86_f6791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 19) = a (.wire 27 19) * a (.virt 4837) := by
  have c33498 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33499 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33500 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_4
  simp only [← c33498, ← c33499, ← c33500] at e_527_4
  have hr := e_527_4
  linear_combination hr

theorem publicBatchWrapper86_f6792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 23) = a (.wire 27 19) * a (.virt 4838) := by
  have c33501 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33502 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33503 := (publicBatchWrapper86_copies1046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_527_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_5
  simp only [← c33501, ← c33502, ← c33503] at e_527_5
  have hr := e_527_5
  linear_combination hr

theorem publicBatchWrapper86_f6793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 27) = a (.wire 27 19) * a (.virt 4839) := by
  have c33504 := (publicBatchWrapper86_copies1047 a h).1
  have c33505 := (publicBatchWrapper86_copies1047 a h).2.1
  have c33506 := (publicBatchWrapper86_copies1047 a h).2.2.1
  have e_527_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_6
  simp only [← c33504, ← c33505, ← c33506] at e_527_6
  have hr := e_527_6
  linear_combination hr

theorem publicBatchWrapper86_f6794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 31) = a (.wire 27 19) * a (.virt 4840) := by
  have c33507 := (publicBatchWrapper86_copies1047 a h).2.2.2.1
  have c33508 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.1
  have c33509 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.1
  have e_527_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_7
  simp only [← c33507, ← c33508, ← c33509] at e_527_7
  have hr := e_527_7
  linear_combination hr

theorem publicBatchWrapper86_f6795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 35) = a (.wire 27 19) * a (.virt 4841) := by
  have c33510 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.1
  have c33511 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.1
  have c33512 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.1
  have e_527_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_8
  simp only [← c33510, ← c33511, ← c33512] at e_527_8
  have hr := e_527_8
  linear_combination hr

theorem publicBatchWrapper86_f6796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 39) = a (.wire 27 19) * a (.virt 4842) := by
  have c33513 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.1
  have c33514 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33515 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_9
  simp only [← c33513, ← c33514, ← c33515] at e_527_9
  have hr := e_527_9
  linear_combination hr

theorem publicBatchWrapper86_f6797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 43) = a (.wire 27 19) * a (.virt 4843) := by
  have c33516 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33517 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33518 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_10
  simp only [← c33516, ← c33517, ← c33518] at e_527_10
  have hr := e_527_10
  linear_combination hr

theorem publicBatchWrapper86_f6798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 47) = a (.wire 27 19) * a (.virt 4844) := by
  have c33519 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33520 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33521 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_11
  simp only [← c33519, ← c33520, ← c33521] at e_527_11
  have hr := e_527_11
  linear_combination hr

theorem publicBatchWrapper86_f6799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 51) = a (.wire 27 19) * a (.virt 4845) := by
  have c33522 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33523 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33524 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_12
  simp only [← c33522, ← c33523, ← c33524] at e_527_12
  have hr := e_527_12
  linear_combination hr

theorem publicBatchWrapper86_f6800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 55) = a (.wire 27 19) * a (.virt 4846) := by
  have c33525 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33526 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33527 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_13
  simp only [← c33525, ← c33526, ← c33527] at e_527_13
  have hr := e_527_13
  linear_combination hr

theorem publicBatchWrapper86_f6801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 59) = a (.wire 27 19) * a (.virt 4847) := by
  have c33528 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33529 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33530 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_14
  simp only [← c33528, ← c33529, ← c33530] at e_527_14
  have hr := e_527_14
  linear_combination hr

theorem publicBatchWrapper86_f6802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 63) = a (.wire 27 19) * a (.virt 4848) := by
  have c33531 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33532 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33533 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_527_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_15
  simp only [← c33531, ← c33532, ← c33533] at e_527_15
  have hr := e_527_15
  linear_combination hr

theorem publicBatchWrapper86_f6803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 67) = a (.wire 27 19) * a (.virt 4849) := by
  have c33534 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33535 := (publicBatchWrapper86_copies1047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33536 := (publicBatchWrapper86_copies1048 a h).1
  have e_527_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_16
  simp only [← c33534, ← c33535, ← c33536] at e_527_16
  have hr := e_527_16
  linear_combination hr

theorem publicBatchWrapper86_f6804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 71) = a (.wire 27 19) * a (.virt 4850) := by
  have c33537 := (publicBatchWrapper86_copies1048 a h).2.1
  have c33538 := (publicBatchWrapper86_copies1048 a h).2.2.1
  have c33539 := (publicBatchWrapper86_copies1048 a h).2.2.2.1
  have e_527_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_17
  simp only [← c33537, ← c33538, ← c33539] at e_527_17
  have hr := e_527_17
  linear_combination hr

theorem publicBatchWrapper86_f6805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 75) = a (.wire 27 19) * a (.virt 4851) := by
  have c33540 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.1
  have c33541 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.1
  have c33542 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.1
  have e_527_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_18
  simp only [← c33540, ← c33541, ← c33542] at e_527_18
  have hr := e_527_18
  linear_combination hr

theorem publicBatchWrapper86_f6806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 527 79) = a (.wire 27 19) * a (.virt 4852) := by
  have c33543 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.1
  have c33544 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.1
  have c33545 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.1
  have e_527_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row527 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_527_19
  simp only [← c33543, ← c33544, ← c33545] at e_527_19
  have hr := e_527_19
  linear_combination hr

theorem publicBatchWrapper86_f6807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 3) = a (.wire 27 19) * a (.virt 4853) := by
  have c33546 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33547 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33548 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_0
  simp only [← c33546, ← c33547, ← c33548] at e_528_0
  have hr := e_528_0
  linear_combination hr

theorem publicBatchWrapper86_f6808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 7) = a (.wire 27 19) * a (.virt 4854) := by
  have c33549 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33550 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33551 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_1
  simp only [← c33549, ← c33550, ← c33551] at e_528_1
  have hr := e_528_1
  linear_combination hr

theorem publicBatchWrapper86_f6809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 11) = a (.wire 27 19) * a (.virt 4855) := by
  have c33552 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33553 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33554 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_2
  simp only [← c33552, ← c33553, ← c33554] at e_528_2
  have hr := e_528_2
  linear_combination hr

theorem publicBatchWrapper86_f6810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 15) = a (.wire 27 19) * a (.virt 4856) := by
  have c33555 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33556 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33557 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_3
  simp only [← c33555, ← c33556, ← c33557] at e_528_3
  have hr := e_528_3
  linear_combination hr

theorem publicBatchWrapper86_f6811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 19) = a (.wire 27 19) * a (.virt 4857) := by
  have c33558 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33559 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33560 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_4
  simp only [← c33558, ← c33559, ← c33560] at e_528_4
  have hr := e_528_4
  linear_combination hr

theorem publicBatchWrapper86_f6812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 23) = a (.wire 27 19) * a (.virt 4858) := by
  have c33561 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33562 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33563 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_5
  simp only [← c33561, ← c33562, ← c33563] at e_528_5
  have hr := e_528_5
  linear_combination hr

theorem publicBatchWrapper86_f6813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 27) = a (.wire 27 19) * a (.virt 4859) := by
  have c33564 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33565 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33566 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_6
  simp only [← c33564, ← c33565, ← c33566] at e_528_6
  have hr := e_528_6
  linear_combination hr

theorem publicBatchWrapper86_f6814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 31) = a (.wire 27 19) * a (.virt 4860) := by
  have c33567 := (publicBatchWrapper86_copies1048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33568 := (publicBatchWrapper86_copies1049 a h).1
  have c33569 := (publicBatchWrapper86_copies1049 a h).2.1
  have e_528_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_7
  simp only [← c33567, ← c33568, ← c33569] at e_528_7
  have hr := e_528_7
  linear_combination hr

theorem publicBatchWrapper86_f6815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 35) = a (.wire 27 19) * a (.virt 4861) := by
  have c33570 := (publicBatchWrapper86_copies1049 a h).2.2.1
  have c33571 := (publicBatchWrapper86_copies1049 a h).2.2.2.1
  have c33572 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.1
  have e_528_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_8
  simp only [← c33570, ← c33571, ← c33572] at e_528_8
  have hr := e_528_8
  linear_combination hr

theorem publicBatchWrapper86_f6816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 39) = a (.wire 27 19) * a (.virt 4862) := by
  have c33573 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.1
  have c33574 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.1
  have c33575 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.1
  have e_528_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_9
  simp only [← c33573, ← c33574, ← c33575] at e_528_9
  have hr := e_528_9
  linear_combination hr

theorem publicBatchWrapper86_f6817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 43) = a (.wire 27 19) * a (.virt 4863) := by
  have c33576 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.1
  have c33577 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.1
  have c33578 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_528_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_10
  simp only [← c33576, ← c33577, ← c33578] at e_528_10
  have hr := e_528_10
  linear_combination hr

theorem publicBatchWrapper86_f6818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 47) = a (.wire 27 19) * a (.virt 4864) := by
  have c33579 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33580 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33581 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_11
  simp only [← c33579, ← c33580, ← c33581] at e_528_11
  have hr := e_528_11
  linear_combination hr

theorem publicBatchWrapper86_f6819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 51) = a (.wire 27 19) * a (.virt 4865) := by
  have c33582 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33583 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33584 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_12
  simp only [← c33582, ← c33583, ← c33584] at e_528_12
  have hr := e_528_12
  linear_combination hr

theorem publicBatchWrapper86_f6820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 55) = a (.wire 27 19) * a (.virt 4866) := by
  have c33585 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33586 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33587 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_13
  simp only [← c33585, ← c33586, ← c33587] at e_528_13
  have hr := e_528_13
  linear_combination hr

theorem publicBatchWrapper86_f6821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 59) = a (.wire 27 19) * a (.virt 4867) := by
  have c33588 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33589 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33590 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_14
  simp only [← c33588, ← c33589, ← c33590] at e_528_14
  have hr := e_528_14
  linear_combination hr

theorem publicBatchWrapper86_f6822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 63) = a (.wire 27 19) * a (.virt 4868) := by
  have c33591 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33592 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33593 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_15
  simp only [← c33591, ← c33592, ← c33593] at e_528_15
  have hr := e_528_15
  linear_combination hr

theorem publicBatchWrapper86_f6823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 67) = a (.wire 27 19) * a (.virt 4869) := by
  have c33594 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33595 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33596 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_528_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_16
  simp only [← c33594, ← c33595, ← c33596] at e_528_16
  have hr := e_528_16
  linear_combination hr

theorem publicBatchWrapper86_f6824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 71) = a (.wire 27 19) * a (.virt 4870) := by
  have c33597 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33598 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33599 := (publicBatchWrapper86_copies1049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_528_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_17
  simp only [← c33597, ← c33598, ← c33599] at e_528_17
  have hr := e_528_17
  linear_combination hr

theorem publicBatchWrapper86_f6825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 75) = a (.wire 27 19) * a (.virt 4871) := by
  have c33600 := (publicBatchWrapper86_copies1050 a h).1
  have c33601 := (publicBatchWrapper86_copies1050 a h).2.1
  have c33602 := (publicBatchWrapper86_copies1050 a h).2.2.1
  have e_528_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_18
  simp only [← c33600, ← c33601, ← c33602] at e_528_18
  have hr := e_528_18
  linear_combination hr

end Plonky2Spec.Generated
