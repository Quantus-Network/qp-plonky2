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

theorem publicBatchWrapper86_f10826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 79) = a (.wire 51 39) * a (.virt 9872) := by
  have c45603 := (publicBatchWrapper86_copies1425 a h).2.2.2.1
  have c45604 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.1
  have c45605 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.1
  have e_728_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_19
  simp only [← c45603, ← c45604, ← c45605] at e_728_19
  have hr := e_728_19
  linear_combination hr

theorem publicBatchWrapper86_f10827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 3) = a (.wire 51 39) * a (.virt 9873) := by
  have c45606 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.1
  have c45607 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.1
  have c45608 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.1
  have e_729_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_0
  simp only [← c45606, ← c45607, ← c45608] at e_729_0
  have hr := e_729_0
  linear_combination hr

theorem publicBatchWrapper86_f10828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 7) = a (.wire 51 39) * a (.virt 9874) := by
  have c45609 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.1
  have c45610 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45611 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_1
  simp only [← c45609, ← c45610, ← c45611] at e_729_1
  have hr := e_729_1
  linear_combination hr

theorem publicBatchWrapper86_f10829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 11) = a (.wire 51 39) * a (.virt 9875) := by
  have c45612 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45613 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45614 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_2
  simp only [← c45612, ← c45613, ← c45614] at e_729_2
  have hr := e_729_2
  linear_combination hr

theorem publicBatchWrapper86_f10830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 15) = a (.wire 51 39) * a (.virt 9876) := by
  have c45615 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45616 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45617 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_3
  simp only [← c45615, ← c45616, ← c45617] at e_729_3
  have hr := e_729_3
  linear_combination hr

theorem publicBatchWrapper86_f10831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 19) = a (.wire 51 39) * a (.virt 9877) := by
  have c45618 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45619 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45620 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_4
  simp only [← c45618, ← c45619, ← c45620] at e_729_4
  have hr := e_729_4
  linear_combination hr

theorem publicBatchWrapper86_f10832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 23) = a (.wire 51 39) * a (.virt 9878) := by
  have c45621 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45622 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45623 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_5
  simp only [← c45621, ← c45622, ← c45623] at e_729_5
  have hr := e_729_5
  linear_combination hr

theorem publicBatchWrapper86_f10833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 27) = a (.wire 51 39) * a (.virt 9879) := by
  have c45624 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45625 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45626 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_6
  simp only [← c45624, ← c45625, ← c45626] at e_729_6
  have hr := e_729_6
  linear_combination hr

theorem publicBatchWrapper86_f10834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 31) = a (.wire 51 39) * a (.virt 9880) := by
  have c45627 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45628 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45629 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_7
  simp only [← c45627, ← c45628, ← c45629] at e_729_7
  have hr := e_729_7
  linear_combination hr

theorem publicBatchWrapper86_f10835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 35) = a (.wire 51 39) * a (.virt 9881) := by
  have c45630 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45631 := (publicBatchWrapper86_copies1425 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45632 := (publicBatchWrapper86_copies1426 a h).1
  have e_729_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_8
  simp only [← c45630, ← c45631, ← c45632] at e_729_8
  have hr := e_729_8
  linear_combination hr

theorem publicBatchWrapper86_f10836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 39) = a (.wire 51 39) * a (.virt 9882) := by
  have c45633 := (publicBatchWrapper86_copies1426 a h).2.1
  have c45634 := (publicBatchWrapper86_copies1426 a h).2.2.1
  have c45635 := (publicBatchWrapper86_copies1426 a h).2.2.2.1
  have e_729_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_9
  simp only [← c45633, ← c45634, ← c45635] at e_729_9
  have hr := e_729_9
  linear_combination hr

theorem publicBatchWrapper86_f10837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 43) = a (.wire 51 39) * a (.virt 9883) := by
  have c45636 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.1
  have c45637 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.1
  have c45638 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.1
  have e_729_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_10
  simp only [← c45636, ← c45637, ← c45638] at e_729_10
  have hr := e_729_10
  linear_combination hr

theorem publicBatchWrapper86_f10838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 47) = a (.wire 51 39) * a (.virt 9884) := by
  have c45639 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.1
  have c45640 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.1
  have c45641 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.1
  have e_729_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_11
  simp only [← c45639, ← c45640, ← c45641] at e_729_11
  have hr := e_729_11
  linear_combination hr

theorem publicBatchWrapper86_f10839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 51) = a (.wire 51 39) * a (.virt 9885) := by
  have c45642 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45643 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45644 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_12
  simp only [← c45642, ← c45643, ← c45644] at e_729_12
  have hr := e_729_12
  linear_combination hr

theorem publicBatchWrapper86_f10840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 55) = a (.wire 51 39) * a (.virt 9886) := by
  have c45645 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45646 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45647 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_13
  simp only [← c45645, ← c45646, ← c45647] at e_729_13
  have hr := e_729_13
  linear_combination hr

theorem publicBatchWrapper86_f10841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 59) = a (.wire 51 39) * a (.virt 9887) := by
  have c45648 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45649 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45650 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_14
  simp only [← c45648, ← c45649, ← c45650] at e_729_14
  have hr := e_729_14
  linear_combination hr

theorem publicBatchWrapper86_f10842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 63) = a (.wire 51 39) * a (.virt 9888) := by
  have c45651 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45652 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45653 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_15
  simp only [← c45651, ← c45652, ← c45653] at e_729_15
  have hr := e_729_15
  linear_combination hr

theorem publicBatchWrapper86_f10843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 67) = a (.wire 51 39) * a (.virt 9889) := by
  have c45654 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45655 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45656 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_16
  simp only [← c45654, ← c45655, ← c45656] at e_729_16
  have hr := e_729_16
  linear_combination hr

theorem publicBatchWrapper86_f10844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 71) = a (.wire 51 39) * a (.virt 9890) := by
  have c45657 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45658 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45659 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_17
  simp only [← c45657, ← c45658, ← c45659] at e_729_17
  have hr := e_729_17
  linear_combination hr

theorem publicBatchWrapper86_f10845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 75) = a (.wire 51 39) * a (.virt 9891) := by
  have c45660 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45661 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45662 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_729_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_18
  simp only [← c45660, ← c45661, ← c45662] at e_729_18
  have hr := e_729_18
  linear_combination hr

theorem publicBatchWrapper86_f10846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 729 79) = a (.wire 51 39) * a (.virt 9892) := by
  have c45663 := (publicBatchWrapper86_copies1426 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45664 := (publicBatchWrapper86_copies1427 a h).1
  have c45665 := (publicBatchWrapper86_copies1427 a h).2.1
  have e_729_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row729 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_729_19
  simp only [← c45663, ← c45664, ← c45665] at e_729_19
  have hr := e_729_19
  linear_combination hr

theorem publicBatchWrapper86_f10847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 3) = a (.wire 51 39) * a (.virt 9893) := by
  have c45666 := (publicBatchWrapper86_copies1427 a h).2.2.1
  have c45667 := (publicBatchWrapper86_copies1427 a h).2.2.2.1
  have c45668 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.1
  have e_730_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_0
  simp only [← c45666, ← c45667, ← c45668] at e_730_0
  have hr := e_730_0
  linear_combination hr

theorem publicBatchWrapper86_f10848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 7) = a (.wire 51 39) * a (.virt 9894) := by
  have c45669 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.1
  have c45670 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.1
  have c45671 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.1
  have e_730_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_1
  simp only [← c45669, ← c45670, ← c45671] at e_730_1
  have hr := e_730_1
  linear_combination hr

theorem publicBatchWrapper86_f10849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 11) = a (.wire 51 39) * a (.virt 9895) := by
  have c45672 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.1
  have c45673 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.1
  have c45674 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_730_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_2
  simp only [← c45672, ← c45673, ← c45674] at e_730_2
  have hr := e_730_2
  linear_combination hr

theorem publicBatchWrapper86_f10850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 15) = a (.wire 51 39) * a (.virt 9896) := by
  have c45675 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45676 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45677 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_3
  simp only [← c45675, ← c45676, ← c45677] at e_730_3
  have hr := e_730_3
  linear_combination hr

theorem publicBatchWrapper86_f10851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 19) = a (.wire 51 39) * a (.virt 9897) := by
  have c45678 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45679 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45680 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_4
  simp only [← c45678, ← c45679, ← c45680] at e_730_4
  have hr := e_730_4
  linear_combination hr

theorem publicBatchWrapper86_f10852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 23) = a (.wire 51 39) * a (.virt 9898) := by
  have c45681 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45682 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45683 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_5
  simp only [← c45681, ← c45682, ← c45683] at e_730_5
  have hr := e_730_5
  linear_combination hr

theorem publicBatchWrapper86_f10853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 27) = a (.wire 51 39) * a (.virt 9899) := by
  have c45684 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45685 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45686 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_6
  simp only [← c45684, ← c45685, ← c45686] at e_730_6
  have hr := e_730_6
  linear_combination hr

theorem publicBatchWrapper86_f10854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 31) = a (.wire 51 39) * a (.virt 9900) := by
  have c45687 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45688 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45689 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_7
  simp only [← c45687, ← c45688, ← c45689] at e_730_7
  have hr := e_730_7
  linear_combination hr

theorem publicBatchWrapper86_f10855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 35) = a (.wire 51 39) * a (.virt 9901) := by
  have c45690 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45691 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45692 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_8
  simp only [← c45690, ← c45691, ← c45692] at e_730_8
  have hr := e_730_8
  linear_combination hr

theorem publicBatchWrapper86_f10856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 39) = a (.wire 51 39) * a (.virt 9902) := by
  have c45693 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45694 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45695 := (publicBatchWrapper86_copies1427 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_730_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_9
  simp only [← c45693, ← c45694, ← c45695] at e_730_9
  have hr := e_730_9
  linear_combination hr

theorem publicBatchWrapper86_f10857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 43) = a (.wire 51 39) * a (.virt 9903) := by
  have c45696 := (publicBatchWrapper86_copies1428 a h).1
  have c45697 := (publicBatchWrapper86_copies1428 a h).2.1
  have c45698 := (publicBatchWrapper86_copies1428 a h).2.2.1
  have e_730_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_10
  simp only [← c45696, ← c45697, ← c45698] at e_730_10
  have hr := e_730_10
  linear_combination hr

theorem publicBatchWrapper86_f10858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 47) = a (.wire 51 39) * a (.virt 9904) := by
  have c45699 := (publicBatchWrapper86_copies1428 a h).2.2.2.1
  have c45700 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.1
  have c45701 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.1
  have e_730_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_11
  simp only [← c45699, ← c45700, ← c45701] at e_730_11
  have hr := e_730_11
  linear_combination hr

theorem publicBatchWrapper86_f10859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 51) = a (.wire 51 39) * a (.virt 9905) := by
  have c45702 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.1
  have c45703 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.1
  have c45704 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.1
  have e_730_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_12
  simp only [← c45702, ← c45703, ← c45704] at e_730_12
  have hr := e_730_12
  linear_combination hr

theorem publicBatchWrapper86_f10860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 55) = a (.wire 51 39) * a (.virt 9906) := by
  have c45705 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.1
  have c45706 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45707 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_13
  simp only [← c45705, ← c45706, ← c45707] at e_730_13
  have hr := e_730_13
  linear_combination hr

theorem publicBatchWrapper86_f10861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 59) = a (.wire 51 39) * a (.virt 9907) := by
  have c45708 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45709 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45710 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_14
  simp only [← c45708, ← c45709, ← c45710] at e_730_14
  have hr := e_730_14
  linear_combination hr

theorem publicBatchWrapper86_f10862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 63) = a (.wire 51 39) * a (.virt 9908) := by
  have c45711 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45712 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45713 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_15
  simp only [← c45711, ← c45712, ← c45713] at e_730_15
  have hr := e_730_15
  linear_combination hr

theorem publicBatchWrapper86_f10863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 67) = a (.wire 51 39) * a (.virt 9909) := by
  have c45714 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45715 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45716 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_16
  simp only [← c45714, ← c45715, ← c45716] at e_730_16
  have hr := e_730_16
  linear_combination hr

theorem publicBatchWrapper86_f10864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 71) = a (.wire 51 39) * a (.virt 9910) := by
  have c45717 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45718 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45719 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_17
  simp only [← c45717, ← c45718, ← c45719] at e_730_17
  have hr := e_730_17
  linear_combination hr

theorem publicBatchWrapper86_f10865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 75) = a (.wire 51 39) * a (.virt 9911) := by
  have c45720 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45721 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45722 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_18
  simp only [← c45720, ← c45721, ← c45722] at e_730_18
  have hr := e_730_18
  linear_combination hr

theorem publicBatchWrapper86_f10866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 730 79) = a (.wire 51 39) * a (.virt 9912) := by
  have c45723 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45724 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45725 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_730_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row730 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_730_19
  simp only [← c45723, ← c45724, ← c45725] at e_730_19
  have hr := e_730_19
  linear_combination hr

theorem publicBatchWrapper86_f10867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 3) = a (.wire 51 39) * a (.virt 9913) := by
  have c45726 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45727 := (publicBatchWrapper86_copies1428 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45728 := (publicBatchWrapper86_copies1429 a h).1
  have e_731_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_0
  simp only [← c45726, ← c45727, ← c45728] at e_731_0
  have hr := e_731_0
  linear_combination hr

theorem publicBatchWrapper86_f10868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 7) = a (.wire 51 39) * a (.virt 9914) := by
  have c45729 := (publicBatchWrapper86_copies1429 a h).2.1
  have c45730 := (publicBatchWrapper86_copies1429 a h).2.2.1
  have c45731 := (publicBatchWrapper86_copies1429 a h).2.2.2.1
  have e_731_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_1
  simp only [← c45729, ← c45730, ← c45731] at e_731_1
  have hr := e_731_1
  linear_combination hr

theorem publicBatchWrapper86_f10869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 11) = a (.wire 51 39) * a (.virt 9915) := by
  have c45732 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.1
  have c45733 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.1
  have c45734 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.1
  have e_731_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_2
  simp only [← c45732, ← c45733, ← c45734] at e_731_2
  have hr := e_731_2
  linear_combination hr

theorem publicBatchWrapper86_f10870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 15) = a (.wire 51 39) * a (.virt 9916) := by
  have c45735 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.1
  have c45736 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.1
  have c45737 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.1
  have e_731_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_3
  simp only [← c45735, ← c45736, ← c45737] at e_731_3
  have hr := e_731_3
  linear_combination hr

theorem publicBatchWrapper86_f10871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 19) = a (.wire 51 39) * a (.virt 9917) := by
  have c45738 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45739 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45740 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_4
  simp only [← c45738, ← c45739, ← c45740] at e_731_4
  have hr := e_731_4
  linear_combination hr

theorem publicBatchWrapper86_f10872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 23) = a (.wire 51 39) * a (.virt 9918) := by
  have c45741 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45742 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45743 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_5
  simp only [← c45741, ← c45742, ← c45743] at e_731_5
  have hr := e_731_5
  linear_combination hr

theorem publicBatchWrapper86_f10873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 27) = a (.wire 51 39) * a (.virt 9919) := by
  have c45744 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45745 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45746 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_6
  simp only [← c45744, ← c45745, ← c45746] at e_731_6
  have hr := e_731_6
  linear_combination hr

theorem publicBatchWrapper86_f10874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 31) = a (.wire 51 39) * a (.virt 9920) := by
  have c45747 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45748 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45749 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_7
  simp only [← c45747, ← c45748, ← c45749] at e_731_7
  have hr := e_731_7
  linear_combination hr

theorem publicBatchWrapper86_f10875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 35) = a (.wire 51 39) * a (.virt 9921) := by
  have c45750 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45751 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45752 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_8
  simp only [← c45750, ← c45751, ← c45752] at e_731_8
  have hr := e_731_8
  linear_combination hr

theorem publicBatchWrapper86_f10876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 39) = a (.wire 51 39) * a (.virt 9922) := by
  have c45753 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45754 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45755 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_9
  simp only [← c45753, ← c45754, ← c45755] at e_731_9
  have hr := e_731_9
  linear_combination hr

theorem publicBatchWrapper86_f10877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 43) = a (.wire 51 39) * a (.virt 9923) := by
  have c45756 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45757 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45758 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_10
  simp only [← c45756, ← c45757, ← c45758] at e_731_10
  have hr := e_731_10
  linear_combination hr

theorem publicBatchWrapper86_f10878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 47) = a (.wire 51 39) * a (.virt 9924) := by
  have c45759 := (publicBatchWrapper86_copies1429 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45760 := (publicBatchWrapper86_copies1430 a h).1
  have c45761 := (publicBatchWrapper86_copies1430 a h).2.1
  have e_731_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_11
  simp only [← c45759, ← c45760, ← c45761] at e_731_11
  have hr := e_731_11
  linear_combination hr

theorem publicBatchWrapper86_f10879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 51) = a (.wire 51 39) * a (.virt 9925) := by
  have c45762 := (publicBatchWrapper86_copies1430 a h).2.2.1
  have c45763 := (publicBatchWrapper86_copies1430 a h).2.2.2.1
  have c45764 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.1
  have e_731_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_12
  simp only [← c45762, ← c45763, ← c45764] at e_731_12
  have hr := e_731_12
  linear_combination hr

theorem publicBatchWrapper86_f10880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 55) = a (.wire 51 39) * a (.virt 9926) := by
  have c45765 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.1
  have c45766 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.1
  have c45767 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.1
  have e_731_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_13
  simp only [← c45765, ← c45766, ← c45767] at e_731_13
  have hr := e_731_13
  linear_combination hr

theorem publicBatchWrapper86_f10881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 59) = a (.wire 51 39) * a (.virt 9927) := by
  have c45768 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.1
  have c45769 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.1
  have c45770 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_731_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_14
  simp only [← c45768, ← c45769, ← c45770] at e_731_14
  have hr := e_731_14
  linear_combination hr

theorem publicBatchWrapper86_f10882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 63) = a (.wire 51 39) * a (.virt 9928) := by
  have c45771 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45772 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45773 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_15
  simp only [← c45771, ← c45772, ← c45773] at e_731_15
  have hr := e_731_15
  linear_combination hr

theorem publicBatchWrapper86_f10883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 67) = a (.wire 51 39) * a (.virt 9929) := by
  have c45774 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45775 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45776 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_16
  simp only [← c45774, ← c45775, ← c45776] at e_731_16
  have hr := e_731_16
  linear_combination hr

theorem publicBatchWrapper86_f10884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 71) = a (.wire 51 39) * a (.virt 9930) := by
  have c45777 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45778 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45779 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_17
  simp only [← c45777, ← c45778, ← c45779] at e_731_17
  have hr := e_731_17
  linear_combination hr

theorem publicBatchWrapper86_f10885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 75) = a (.wire 51 39) * a (.virt 9931) := by
  have c45780 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45781 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45782 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_18
  simp only [← c45780, ← c45781, ← c45782] at e_731_18
  have hr := e_731_18
  linear_combination hr

theorem publicBatchWrapper86_f10886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 731 79) = a (.wire 51 39) * a (.virt 9932) := by
  have c45783 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45784 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45785 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_731_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row731 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_731_19
  simp only [← c45783, ← c45784, ← c45785] at e_731_19
  have hr := e_731_19
  linear_combination hr

theorem publicBatchWrapper86_f10887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 3) = a (.wire 51 39) * a (.virt 9933) := by
  have c45786 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45787 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45788 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_0
  simp only [← c45786, ← c45787, ← c45788] at e_732_0
  have hr := e_732_0
  linear_combination hr

theorem publicBatchWrapper86_f10888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 7) = a (.wire 51 39) * a (.virt 9934) := by
  have c45789 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45790 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45791 := (publicBatchWrapper86_copies1430 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_732_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_1
  simp only [← c45789, ← c45790, ← c45791] at e_732_1
  have hr := e_732_1
  linear_combination hr

theorem publicBatchWrapper86_f10889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 11) = a (.wire 51 39) * a (.virt 9935) := by
  have c45792 := (publicBatchWrapper86_copies1431 a h).1
  have c45793 := (publicBatchWrapper86_copies1431 a h).2.1
  have c45794 := (publicBatchWrapper86_copies1431 a h).2.2.1
  have e_732_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_2
  simp only [← c45792, ← c45793, ← c45794] at e_732_2
  have hr := e_732_2
  linear_combination hr

theorem publicBatchWrapper86_f10890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 15) = a (.wire 51 39) * a (.virt 9936) := by
  have c45795 := (publicBatchWrapper86_copies1431 a h).2.2.2.1
  have c45796 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.1
  have c45797 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.1
  have e_732_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_3
  simp only [← c45795, ← c45796, ← c45797] at e_732_3
  have hr := e_732_3
  linear_combination hr

theorem publicBatchWrapper86_f10891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 19) = a (.wire 51 39) * a (.virt 9937) := by
  have c45798 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.1
  have c45799 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.1
  have c45800 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.1
  have e_732_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_4
  simp only [← c45798, ← c45799, ← c45800] at e_732_4
  have hr := e_732_4
  linear_combination hr

theorem publicBatchWrapper86_f10892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 23) = a (.wire 51 39) * a (.virt 9938) := by
  have c45801 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.1
  have c45802 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45803 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_5
  simp only [← c45801, ← c45802, ← c45803] at e_732_5
  have hr := e_732_5
  linear_combination hr

theorem publicBatchWrapper86_f10893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 27) = a (.wire 51 39) * a (.virt 9939) := by
  have c45804 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45805 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45806 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_6
  simp only [← c45804, ← c45805, ← c45806] at e_732_6
  have hr := e_732_6
  linear_combination hr

theorem publicBatchWrapper86_f10894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 31) = a (.wire 51 39) * a (.virt 9940) := by
  have c45807 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45808 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45809 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_7
  simp only [← c45807, ← c45808, ← c45809] at e_732_7
  have hr := e_732_7
  linear_combination hr

theorem publicBatchWrapper86_f10895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 35) = a (.wire 51 39) * a (.virt 9941) := by
  have c45810 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45811 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45812 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_8
  simp only [← c45810, ← c45811, ← c45812] at e_732_8
  have hr := e_732_8
  linear_combination hr

theorem publicBatchWrapper86_f10896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 39) = a (.wire 51 39) * a (.virt 9942) := by
  have c45813 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45814 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45815 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_9
  simp only [← c45813, ← c45814, ← c45815] at e_732_9
  have hr := e_732_9
  linear_combination hr

theorem publicBatchWrapper86_f10897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 43) = a (.wire 51 39) * a (.virt 9943) := by
  have c45816 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45817 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45818 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_10
  simp only [← c45816, ← c45817, ← c45818] at e_732_10
  have hr := e_732_10
  linear_combination hr

theorem publicBatchWrapper86_f10898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 47) = a (.wire 51 39) * a (.virt 9944) := by
  have c45819 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45820 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45821 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_11
  simp only [← c45819, ← c45820, ← c45821] at e_732_11
  have hr := e_732_11
  linear_combination hr

theorem publicBatchWrapper86_f10899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 51) = a (.wire 51 39) * a (.virt 9945) := by
  have c45822 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45823 := (publicBatchWrapper86_copies1431 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45824 := (publicBatchWrapper86_copies1432 a h).1
  have e_732_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_12
  simp only [← c45822, ← c45823, ← c45824] at e_732_12
  have hr := e_732_12
  linear_combination hr

theorem publicBatchWrapper86_f10900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 55) = a (.wire 51 39) * a (.virt 9946) := by
  have c45825 := (publicBatchWrapper86_copies1432 a h).2.1
  have c45826 := (publicBatchWrapper86_copies1432 a h).2.2.1
  have c45827 := (publicBatchWrapper86_copies1432 a h).2.2.2.1
  have e_732_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_13
  simp only [← c45825, ← c45826, ← c45827] at e_732_13
  have hr := e_732_13
  linear_combination hr

theorem publicBatchWrapper86_f10901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 59) = a (.wire 51 39) * a (.virt 9947) := by
  have c45828 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.1
  have c45829 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.1
  have c45830 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.1
  have e_732_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_14
  simp only [← c45828, ← c45829, ← c45830] at e_732_14
  have hr := e_732_14
  linear_combination hr

theorem publicBatchWrapper86_f10902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 63) = a (.wire 51 39) * a (.virt 9948) := by
  have c45831 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.1
  have c45832 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.1
  have c45833 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.1
  have e_732_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_15
  simp only [← c45831, ← c45832, ← c45833] at e_732_15
  have hr := e_732_15
  linear_combination hr

theorem publicBatchWrapper86_f10903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 67) = a (.wire 51 39) * a (.virt 9949) := by
  have c45834 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45835 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45836 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_16
  simp only [← c45834, ← c45835, ← c45836] at e_732_16
  have hr := e_732_16
  linear_combination hr

theorem publicBatchWrapper86_f10904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 71) = a (.wire 51 39) * a (.virt 9950) := by
  have c45837 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45838 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45839 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_17
  simp only [← c45837, ← c45838, ← c45839] at e_732_17
  have hr := e_732_17
  linear_combination hr

theorem publicBatchWrapper86_f10905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 75) = a (.wire 51 39) * a (.virt 9951) := by
  have c45840 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45841 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45842 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_18
  simp only [← c45840, ← c45841, ← c45842] at e_732_18
  have hr := e_732_18
  linear_combination hr

theorem publicBatchWrapper86_f10906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 732 79) = a (.wire 51 39) * a (.virt 9952) := by
  have c45843 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45844 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45845 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_732_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row732 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_732_19
  simp only [← c45843, ← c45844, ← c45845] at e_732_19
  have hr := e_732_19
  linear_combination hr

theorem publicBatchWrapper86_f10907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 3) = a (.wire 51 39) * a (.virt 9953) := by
  have c45846 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45847 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45848 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_0
  simp only [← c45846, ← c45847, ← c45848] at e_733_0
  have hr := e_733_0
  linear_combination hr

theorem publicBatchWrapper86_f10908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 7) = a (.wire 51 39) * a (.virt 9954) := by
  have c45849 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45850 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45851 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_1
  simp only [← c45849, ← c45850, ← c45851] at e_733_1
  have hr := e_733_1
  linear_combination hr

theorem publicBatchWrapper86_f10909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 11) = a (.wire 51 39) * a (.virt 9955) := by
  have c45852 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45853 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45854 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_2
  simp only [← c45852, ← c45853, ← c45854] at e_733_2
  have hr := e_733_2
  linear_combination hr

theorem publicBatchWrapper86_f10910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 15) = a (.wire 51 39) * a (.virt 9956) := by
  have c45855 := (publicBatchWrapper86_copies1432 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45856 := (publicBatchWrapper86_copies1433 a h).1
  have c45857 := (publicBatchWrapper86_copies1433 a h).2.1
  have e_733_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_3
  simp only [← c45855, ← c45856, ← c45857] at e_733_3
  have hr := e_733_3
  linear_combination hr

theorem publicBatchWrapper86_f10911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 19) = a (.wire 51 39) * a (.virt 9957) := by
  have c45858 := (publicBatchWrapper86_copies1433 a h).2.2.1
  have c45859 := (publicBatchWrapper86_copies1433 a h).2.2.2.1
  have c45860 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.1
  have e_733_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_4
  simp only [← c45858, ← c45859, ← c45860] at e_733_4
  have hr := e_733_4
  linear_combination hr

theorem publicBatchWrapper86_f10912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 23) = a (.wire 51 39) * a (.virt 9958) := by
  have c45861 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.1
  have c45862 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.1
  have c45863 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.1
  have e_733_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_5
  simp only [← c45861, ← c45862, ← c45863] at e_733_5
  have hr := e_733_5
  linear_combination hr

theorem publicBatchWrapper86_f10913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 27) = a (.wire 51 39) * a (.virt 9959) := by
  have c45864 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.1
  have c45865 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.1
  have c45866 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_733_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_6
  simp only [← c45864, ← c45865, ← c45866] at e_733_6
  have hr := e_733_6
  linear_combination hr

theorem publicBatchWrapper86_f10914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 31) = a (.wire 51 39) * a (.virt 9960) := by
  have c45867 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45868 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45869 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_7
  simp only [← c45867, ← c45868, ← c45869] at e_733_7
  have hr := e_733_7
  linear_combination hr

theorem publicBatchWrapper86_f10915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 35) = a (.wire 51 39) * a (.virt 9961) := by
  have c45870 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45871 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45872 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_8
  simp only [← c45870, ← c45871, ← c45872] at e_733_8
  have hr := e_733_8
  linear_combination hr

theorem publicBatchWrapper86_f10916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 39) = a (.wire 51 39) * a (.virt 9962) := by
  have c45873 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45874 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45875 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_9
  simp only [← c45873, ← c45874, ← c45875] at e_733_9
  have hr := e_733_9
  linear_combination hr

theorem publicBatchWrapper86_f10917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 43) = a (.wire 51 39) * a (.virt 9963) := by
  have c45876 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45877 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45878 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_10
  simp only [← c45876, ← c45877, ← c45878] at e_733_10
  have hr := e_733_10
  linear_combination hr

theorem publicBatchWrapper86_f10918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 47) = a (.wire 51 39) * a (.virt 9964) := by
  have c45879 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45880 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45881 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_11
  simp only [← c45879, ← c45880, ← c45881] at e_733_11
  have hr := e_733_11
  linear_combination hr

theorem publicBatchWrapper86_f10919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 51) = a (.wire 51 39) * a (.virt 9965) := by
  have c45882 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45883 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45884 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_12
  simp only [← c45882, ← c45883, ← c45884] at e_733_12
  have hr := e_733_12
  linear_combination hr

theorem publicBatchWrapper86_f10920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 55) = a (.wire 51 39) * a (.virt 9966) := by
  have c45885 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45886 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45887 := (publicBatchWrapper86_copies1433 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_733_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_13
  simp only [← c45885, ← c45886, ← c45887] at e_733_13
  have hr := e_733_13
  linear_combination hr

theorem publicBatchWrapper86_f10921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 59) = a (.wire 51 39) * a (.virt 9967) := by
  have c45888 := (publicBatchWrapper86_copies1434 a h).1
  have c45889 := (publicBatchWrapper86_copies1434 a h).2.1
  have c45890 := (publicBatchWrapper86_copies1434 a h).2.2.1
  have e_733_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_14
  simp only [← c45888, ← c45889, ← c45890] at e_733_14
  have hr := e_733_14
  linear_combination hr

theorem publicBatchWrapper86_f10922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 63) = a (.wire 51 39) * a (.virt 9968) := by
  have c45891 := (publicBatchWrapper86_copies1434 a h).2.2.2.1
  have c45892 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.1
  have c45893 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.1
  have e_733_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_15
  simp only [← c45891, ← c45892, ← c45893] at e_733_15
  have hr := e_733_15
  linear_combination hr

theorem publicBatchWrapper86_f10923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 67) = a (.wire 51 39) * a (.virt 9969) := by
  have c45894 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.1
  have c45895 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.1
  have c45896 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.1
  have e_733_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_16
  simp only [← c45894, ← c45895, ← c45896] at e_733_16
  have hr := e_733_16
  linear_combination hr

theorem publicBatchWrapper86_f10924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 71) = a (.wire 51 75) * a (.virt 10010) := by
  have c45897 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.1
  have c45898 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45899 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_17
  simp only [← c45897, ← c45898, ← c45899] at e_733_17
  have hr := e_733_17
  linear_combination hr

theorem publicBatchWrapper86_f10925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 75) = a (.wire 51 75) * a (.virt 10011) := by
  have c45900 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45901 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45902 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_18
  simp only [← c45900, ← c45901, ← c45902] at e_733_18
  have hr := e_733_18
  linear_combination hr

theorem publicBatchWrapper86_f10926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 733 79) = a (.wire 51 75) * a (.virt 10012) := by
  have c45903 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45904 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45905 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_733_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row733 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_733_19
  simp only [← c45903, ← c45904, ← c45905] at e_733_19
  have hr := e_733_19
  linear_combination hr

theorem publicBatchWrapper86_f10927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 3) = a (.wire 51 75) * a (.virt 10013) := by
  have c45906 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45907 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45908 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_0
  simp only [← c45906, ← c45907, ← c45908] at e_734_0
  have hr := e_734_0
  linear_combination hr

theorem publicBatchWrapper86_f10928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 7) = a (.wire 51 75) * a (.virt 10014) := by
  have c45909 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45910 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45911 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_1
  simp only [← c45909, ← c45910, ← c45911] at e_734_1
  have hr := e_734_1
  linear_combination hr

theorem publicBatchWrapper86_f10929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 11) = a (.wire 51 75) * a (.virt 10015) := by
  have c45912 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45913 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45914 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_2
  simp only [← c45912, ← c45913, ← c45914] at e_734_2
  have hr := e_734_2
  linear_combination hr

theorem publicBatchWrapper86_f10930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 15) = a (.wire 51 75) * a (.virt 10016) := by
  have c45915 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45916 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45917 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_3
  simp only [← c45915, ← c45916, ← c45917] at e_734_3
  have hr := e_734_3
  linear_combination hr

theorem publicBatchWrapper86_f10931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 19) = a (.wire 51 75) * a (.virt 10017) := by
  have c45918 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45919 := (publicBatchWrapper86_copies1434 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45920 := (publicBatchWrapper86_copies1435 a h).1
  have e_734_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_4
  simp only [← c45918, ← c45919, ← c45920] at e_734_4
  have hr := e_734_4
  linear_combination hr

theorem publicBatchWrapper86_f10932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 23) = a (.wire 51 75) * a (.virt 10018) := by
  have c45921 := (publicBatchWrapper86_copies1435 a h).2.1
  have c45922 := (publicBatchWrapper86_copies1435 a h).2.2.1
  have c45923 := (publicBatchWrapper86_copies1435 a h).2.2.2.1
  have e_734_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_5
  simp only [← c45921, ← c45922, ← c45923] at e_734_5
  have hr := e_734_5
  linear_combination hr

theorem publicBatchWrapper86_f10933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 27) = a (.wire 51 75) * a (.virt 10019) := by
  have c45924 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.1
  have c45925 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.1
  have c45926 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.1
  have e_734_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_6
  simp only [← c45924, ← c45925, ← c45926] at e_734_6
  have hr := e_734_6
  linear_combination hr

theorem publicBatchWrapper86_f10934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 31) = a (.wire 51 75) * a (.virt 10020) := by
  have c45927 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.1
  have c45928 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.1
  have c45929 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.1
  have e_734_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_7
  simp only [← c45927, ← c45928, ← c45929] at e_734_7
  have hr := e_734_7
  linear_combination hr

theorem publicBatchWrapper86_f10935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 35) = a (.wire 51 75) * a (.virt 10021) := by
  have c45930 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45931 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45932 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_8
  simp only [← c45930, ← c45931, ← c45932] at e_734_8
  have hr := e_734_8
  linear_combination hr

theorem publicBatchWrapper86_f10936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 39) = a (.wire 51 75) * a (.virt 10022) := by
  have c45933 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45934 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45935 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_9
  simp only [← c45933, ← c45934, ← c45935] at e_734_9
  have hr := e_734_9
  linear_combination hr

theorem publicBatchWrapper86_f10937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 43) = a (.wire 51 75) * a (.virt 10023) := by
  have c45936 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45937 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45938 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_10
  simp only [← c45936, ← c45937, ← c45938] at e_734_10
  have hr := e_734_10
  linear_combination hr

theorem publicBatchWrapper86_f10938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 47) = a (.wire 51 75) * a (.virt 10024) := by
  have c45939 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45940 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45941 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_11
  simp only [← c45939, ← c45940, ← c45941] at e_734_11
  have hr := e_734_11
  linear_combination hr

theorem publicBatchWrapper86_f10939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 51) = a (.wire 51 75) * a (.virt 10025) := by
  have c45942 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45943 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45944 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_12
  simp only [← c45942, ← c45943, ← c45944] at e_734_12
  have hr := e_734_12
  linear_combination hr

theorem publicBatchWrapper86_f10940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 55) = a (.wire 51 75) * a (.virt 10026) := by
  have c45945 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45946 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45947 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_13
  simp only [← c45945, ← c45946, ← c45947] at e_734_13
  have hr := e_734_13
  linear_combination hr

theorem publicBatchWrapper86_f10941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 59) = a (.wire 51 75) * a (.virt 10027) := by
  have c45948 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45949 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45950 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_14
  simp only [← c45948, ← c45949, ← c45950] at e_734_14
  have hr := e_734_14
  linear_combination hr

theorem publicBatchWrapper86_f10942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 63) = a (.wire 51 75) * a (.virt 10028) := by
  have c45951 := (publicBatchWrapper86_copies1435 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45952 := (publicBatchWrapper86_copies1436 a h).1
  have c45953 := (publicBatchWrapper86_copies1436 a h).2.1
  have e_734_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_15
  simp only [← c45951, ← c45952, ← c45953] at e_734_15
  have hr := e_734_15
  linear_combination hr

theorem publicBatchWrapper86_f10943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 67) = a (.wire 51 75) * a (.virt 10029) := by
  have c45954 := (publicBatchWrapper86_copies1436 a h).2.2.1
  have c45955 := (publicBatchWrapper86_copies1436 a h).2.2.2.1
  have c45956 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.1
  have e_734_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_16
  simp only [← c45954, ← c45955, ← c45956] at e_734_16
  have hr := e_734_16
  linear_combination hr

theorem publicBatchWrapper86_f10944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 71) = a (.wire 51 75) * a (.virt 10030) := by
  have c45957 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.1
  have c45958 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.1
  have c45959 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.1
  have e_734_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_17
  simp only [← c45957, ← c45958, ← c45959] at e_734_17
  have hr := e_734_17
  linear_combination hr

theorem publicBatchWrapper86_f10945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 75) = a (.wire 51 75) * a (.virt 10031) := by
  have c45960 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.1
  have c45961 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.1
  have c45962 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_734_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_18
  simp only [← c45960, ← c45961, ← c45962] at e_734_18
  have hr := e_734_18
  linear_combination hr

theorem publicBatchWrapper86_f10946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 734 79) = a (.wire 51 75) * a (.virt 10032) := by
  have c45963 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45964 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45965 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_734_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row734 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_734_19
  simp only [← c45963, ← c45964, ← c45965] at e_734_19
  have hr := e_734_19
  linear_combination hr

theorem publicBatchWrapper86_f10947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 3) = a (.wire 51 75) * a (.virt 10033) := by
  have c45966 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45967 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45968 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_0
  simp only [← c45966, ← c45967, ← c45968] at e_735_0
  have hr := e_735_0
  linear_combination hr

theorem publicBatchWrapper86_f10948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 7) = a (.wire 51 75) * a (.virt 10034) := by
  have c45969 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45970 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45971 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_1
  simp only [← c45969, ← c45970, ← c45971] at e_735_1
  have hr := e_735_1
  linear_combination hr

theorem publicBatchWrapper86_f10949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 11) = a (.wire 51 75) * a (.virt 10035) := by
  have c45972 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45973 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45974 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_2
  simp only [← c45972, ← c45973, ← c45974] at e_735_2
  have hr := e_735_2
  linear_combination hr

theorem publicBatchWrapper86_f10950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 15) = a (.wire 51 75) * a (.virt 10036) := by
  have c45975 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45976 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45977 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_3
  simp only [← c45975, ← c45976, ← c45977] at e_735_3
  have hr := e_735_3
  linear_combination hr

theorem publicBatchWrapper86_f10951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 19) = a (.wire 51 75) * a (.virt 10037) := by
  have c45978 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45979 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45980 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_4
  simp only [← c45978, ← c45979, ← c45980] at e_735_4
  have hr := e_735_4
  linear_combination hr

theorem publicBatchWrapper86_f10952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 23) = a (.wire 51 75) * a (.virt 10038) := by
  have c45981 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45982 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45983 := (publicBatchWrapper86_copies1436 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_735_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_5
  simp only [← c45981, ← c45982, ← c45983] at e_735_5
  have hr := e_735_5
  linear_combination hr

theorem publicBatchWrapper86_f10953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 27) = a (.wire 51 75) * a (.virt 10039) := by
  have c45984 := (publicBatchWrapper86_copies1437 a h).1
  have c45985 := (publicBatchWrapper86_copies1437 a h).2.1
  have c45986 := (publicBatchWrapper86_copies1437 a h).2.2.1
  have e_735_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_6
  simp only [← c45984, ← c45985, ← c45986] at e_735_6
  have hr := e_735_6
  linear_combination hr

theorem publicBatchWrapper86_f10954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 31) = a (.wire 51 75) * a (.virt 10040) := by
  have c45987 := (publicBatchWrapper86_copies1437 a h).2.2.2.1
  have c45988 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.1
  have c45989 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.1
  have e_735_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_7
  simp only [← c45987, ← c45988, ← c45989] at e_735_7
  have hr := e_735_7
  linear_combination hr

theorem publicBatchWrapper86_f10955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 35) = a (.wire 51 75) * a (.virt 10041) := by
  have c45990 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.1
  have c45991 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.1
  have c45992 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.1
  have e_735_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_8
  simp only [← c45990, ← c45991, ← c45992] at e_735_8
  have hr := e_735_8
  linear_combination hr

theorem publicBatchWrapper86_f10956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 39) = a (.wire 51 75) * a (.virt 10042) := by
  have c45993 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.1
  have c45994 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45995 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_9
  simp only [← c45993, ← c45994, ← c45995] at e_735_9
  have hr := e_735_9
  linear_combination hr

theorem publicBatchWrapper86_f10957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 43) = a (.wire 51 75) * a (.virt 10043) := by
  have c45996 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45997 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45998 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_10
  simp only [← c45996, ← c45997, ← c45998] at e_735_10
  have hr := e_735_10
  linear_combination hr

theorem publicBatchWrapper86_f10958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 47) = a (.wire 51 75) * a (.virt 10044) := by
  have c45999 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46000 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46001 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_11
  simp only [← c45999, ← c46000, ← c46001] at e_735_11
  have hr := e_735_11
  linear_combination hr

theorem publicBatchWrapper86_f10959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 51) = a (.wire 51 75) * a (.virt 10045) := by
  have c46002 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46003 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46004 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_12
  simp only [← c46002, ← c46003, ← c46004] at e_735_12
  have hr := e_735_12
  linear_combination hr

theorem publicBatchWrapper86_f10960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 55) = a (.wire 51 75) * a (.virt 10046) := by
  have c46005 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46006 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46007 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_13
  simp only [← c46005, ← c46006, ← c46007] at e_735_13
  have hr := e_735_13
  linear_combination hr

theorem publicBatchWrapper86_f10961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 59) = a (.wire 51 75) * a (.virt 10047) := by
  have c46008 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46009 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46010 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_14
  simp only [← c46008, ← c46009, ← c46010] at e_735_14
  have hr := e_735_14
  linear_combination hr

theorem publicBatchWrapper86_f10962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 63) = a (.wire 51 75) * a (.virt 10048) := by
  have c46011 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46012 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46013 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_735_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_15
  simp only [← c46011, ← c46012, ← c46013] at e_735_15
  have hr := e_735_15
  linear_combination hr

theorem publicBatchWrapper86_f10963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 67) = a (.wire 51 75) * a (.virt 10049) := by
  have c46014 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46015 := (publicBatchWrapper86_copies1437 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46016 := (publicBatchWrapper86_copies1438 a h).1
  have e_735_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_16
  simp only [← c46014, ← c46015, ← c46016] at e_735_16
  have hr := e_735_16
  linear_combination hr

theorem publicBatchWrapper86_f10964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 71) = a (.wire 51 75) * a (.virt 10050) := by
  have c46017 := (publicBatchWrapper86_copies1438 a h).2.1
  have c46018 := (publicBatchWrapper86_copies1438 a h).2.2.1
  have c46019 := (publicBatchWrapper86_copies1438 a h).2.2.2.1
  have e_735_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_17
  simp only [← c46017, ← c46018, ← c46019] at e_735_17
  have hr := e_735_17
  linear_combination hr

theorem publicBatchWrapper86_f10965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 75) = a (.wire 51 75) * a (.virt 10051) := by
  have c46020 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.1
  have c46021 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.1
  have c46022 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.1
  have e_735_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_18
  simp only [← c46020, ← c46021, ← c46022] at e_735_18
  have hr := e_735_18
  linear_combination hr

theorem publicBatchWrapper86_f10966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 735 79) = a (.wire 51 75) * a (.virt 10052) := by
  have c46023 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.1
  have c46024 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.1
  have c46025 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.1
  have e_735_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row735 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_735_19
  simp only [← c46023, ← c46024, ← c46025] at e_735_19
  have hr := e_735_19
  linear_combination hr

theorem publicBatchWrapper86_f10967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 3) = a (.wire 51 75) * a (.virt 10053) := by
  have c46026 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46027 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46028 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_0
  simp only [← c46026, ← c46027, ← c46028] at e_736_0
  have hr := e_736_0
  linear_combination hr

theorem publicBatchWrapper86_f10968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 7) = a (.wire 51 75) * a (.virt 10054) := by
  have c46029 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46030 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46031 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_1
  simp only [← c46029, ← c46030, ← c46031] at e_736_1
  have hr := e_736_1
  linear_combination hr

theorem publicBatchWrapper86_f10969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 11) = a (.wire 51 75) * a (.virt 10055) := by
  have c46032 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46033 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46034 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_2
  simp only [← c46032, ← c46033, ← c46034] at e_736_2
  have hr := e_736_2
  linear_combination hr

theorem publicBatchWrapper86_f10970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 15) = a (.wire 51 75) * a (.virt 10056) := by
  have c46035 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46036 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46037 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_3
  simp only [← c46035, ← c46036, ← c46037] at e_736_3
  have hr := e_736_3
  linear_combination hr

theorem publicBatchWrapper86_f10971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 19) = a (.wire 51 75) * a (.virt 10057) := by
  have c46038 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46039 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46040 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_4
  simp only [← c46038, ← c46039, ← c46040] at e_736_4
  have hr := e_736_4
  linear_combination hr

theorem publicBatchWrapper86_f10972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 23) = a (.wire 51 75) * a (.virt 10058) := by
  have c46041 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46042 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46043 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_5
  simp only [← c46041, ← c46042, ← c46043] at e_736_5
  have hr := e_736_5
  linear_combination hr

theorem publicBatchWrapper86_f10973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 27) = a (.wire 51 75) * a (.virt 10059) := by
  have c46044 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46045 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46046 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_6
  simp only [← c46044, ← c46045, ← c46046] at e_736_6
  have hr := e_736_6
  linear_combination hr

theorem publicBatchWrapper86_f10974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 31) = a (.wire 51 75) * a (.virt 10060) := by
  have c46047 := (publicBatchWrapper86_copies1438 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46048 := (publicBatchWrapper86_copies1439 a h).1
  have c46049 := (publicBatchWrapper86_copies1439 a h).2.1
  have e_736_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_7
  simp only [← c46047, ← c46048, ← c46049] at e_736_7
  have hr := e_736_7
  linear_combination hr

theorem publicBatchWrapper86_f10975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 35) = a (.wire 51 75) * a (.virt 10061) := by
  have c46050 := (publicBatchWrapper86_copies1439 a h).2.2.1
  have c46051 := (publicBatchWrapper86_copies1439 a h).2.2.2.1
  have c46052 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.1
  have e_736_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_8
  simp only [← c46050, ← c46051, ← c46052] at e_736_8
  have hr := e_736_8
  linear_combination hr

theorem publicBatchWrapper86_f10976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 39) = a (.wire 51 75) * a (.virt 10062) := by
  have c46053 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.1
  have c46054 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.1
  have c46055 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.1
  have e_736_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_9
  simp only [← c46053, ← c46054, ← c46055] at e_736_9
  have hr := e_736_9
  linear_combination hr

theorem publicBatchWrapper86_f10977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 43) = a (.wire 51 75) * a (.virt 10063) := by
  have c46056 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.1
  have c46057 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.1
  have c46058 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_736_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_10
  simp only [← c46056, ← c46057, ← c46058] at e_736_10
  have hr := e_736_10
  linear_combination hr

theorem publicBatchWrapper86_f10978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 47) = a (.wire 51 75) * a (.virt 10064) := by
  have c46059 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46060 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46061 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_11
  simp only [← c46059, ← c46060, ← c46061] at e_736_11
  have hr := e_736_11
  linear_combination hr

theorem publicBatchWrapper86_f10979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 51) = a (.wire 51 75) * a (.virt 10065) := by
  have c46062 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46063 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46064 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_12
  simp only [← c46062, ← c46063, ← c46064] at e_736_12
  have hr := e_736_12
  linear_combination hr

theorem publicBatchWrapper86_f10980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 55) = a (.wire 51 75) * a (.virt 10066) := by
  have c46065 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46066 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46067 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_13
  simp only [← c46065, ← c46066, ← c46067] at e_736_13
  have hr := e_736_13
  linear_combination hr

theorem publicBatchWrapper86_f10981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 59) = a (.wire 51 75) * a (.virt 10067) := by
  have c46068 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46069 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46070 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_14
  simp only [← c46068, ← c46069, ← c46070] at e_736_14
  have hr := e_736_14
  linear_combination hr

theorem publicBatchWrapper86_f10982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 63) = a (.wire 51 75) * a (.virt 10068) := by
  have c46071 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46072 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46073 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_15
  simp only [← c46071, ← c46072, ← c46073] at e_736_15
  have hr := e_736_15
  linear_combination hr

theorem publicBatchWrapper86_f10983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 67) = a (.wire 51 75) * a (.virt 10069) := by
  have c46074 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46075 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46076 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_736_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_16
  simp only [← c46074, ← c46075, ← c46076] at e_736_16
  have hr := e_736_16
  linear_combination hr

theorem publicBatchWrapper86_f10984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 71) = a (.wire 51 75) * a (.virt 10070) := by
  have c46077 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46078 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46079 := (publicBatchWrapper86_copies1439 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_736_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_17
  simp only [← c46077, ← c46078, ← c46079] at e_736_17
  have hr := e_736_17
  linear_combination hr

theorem publicBatchWrapper86_f10985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 75) = a (.wire 51 75) * a (.virt 10071) := by
  have c46080 := (publicBatchWrapper86_copies1440 a h).1
  have c46081 := (publicBatchWrapper86_copies1440 a h).2.1
  have c46082 := (publicBatchWrapper86_copies1440 a h).2.2.1
  have e_736_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_18
  simp only [← c46080, ← c46081, ← c46082] at e_736_18
  have hr := e_736_18
  linear_combination hr

theorem publicBatchWrapper86_f10986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 736 79) = a (.wire 51 75) * a (.virt 10072) := by
  have c46083 := (publicBatchWrapper86_copies1440 a h).2.2.2.1
  have c46084 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.1
  have c46085 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.1
  have e_736_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row736 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_736_19
  simp only [← c46083, ← c46084, ← c46085] at e_736_19
  have hr := e_736_19
  linear_combination hr

theorem publicBatchWrapper86_f10987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 3) = a (.wire 51 75) * a (.virt 10073) := by
  have c46086 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.1
  have c46087 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.1
  have c46088 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.1
  have e_737_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_0
  simp only [← c46086, ← c46087, ← c46088] at e_737_0
  have hr := e_737_0
  linear_combination hr

theorem publicBatchWrapper86_f10988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 7) = a (.wire 51 75) * a (.virt 10074) := by
  have c46089 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.1
  have c46090 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46091 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_1
  simp only [← c46089, ← c46090, ← c46091] at e_737_1
  have hr := e_737_1
  linear_combination hr

theorem publicBatchWrapper86_f10989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 11) = a (.wire 51 75) * a (.virt 10075) := by
  have c46092 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46093 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46094 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_2
  simp only [← c46092, ← c46093, ← c46094] at e_737_2
  have hr := e_737_2
  linear_combination hr

theorem publicBatchWrapper86_f10990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 15) = a (.wire 51 75) * a (.virt 10076) := by
  have c46095 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46096 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46097 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_3
  simp only [← c46095, ← c46096, ← c46097] at e_737_3
  have hr := e_737_3
  linear_combination hr

theorem publicBatchWrapper86_f10991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 19) = a (.wire 51 75) * a (.virt 10077) := by
  have c46098 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46099 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46100 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_4
  simp only [← c46098, ← c46099, ← c46100] at e_737_4
  have hr := e_737_4
  linear_combination hr

theorem publicBatchWrapper86_f10992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 23) = a (.wire 51 75) * a (.virt 10078) := by
  have c46101 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46102 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46103 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_5
  simp only [← c46101, ← c46102, ← c46103] at e_737_5
  have hr := e_737_5
  linear_combination hr

theorem publicBatchWrapper86_f10993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 27) = a (.wire 51 75) * a (.virt 10079) := by
  have c46104 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46105 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46106 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_6
  simp only [← c46104, ← c46105, ← c46106] at e_737_6
  have hr := e_737_6
  linear_combination hr

theorem publicBatchWrapper86_f10994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 31) = a (.wire 51 75) * a (.virt 10080) := by
  have c46107 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46108 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46109 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_7
  simp only [← c46107, ← c46108, ← c46109] at e_737_7
  have hr := e_737_7
  linear_combination hr

theorem publicBatchWrapper86_f10995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 35) = a (.wire 51 75) * a (.virt 10081) := by
  have c46110 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46111 := (publicBatchWrapper86_copies1440 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46112 := (publicBatchWrapper86_copies1441 a h).1
  have e_737_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_8
  simp only [← c46110, ← c46111, ← c46112] at e_737_8
  have hr := e_737_8
  linear_combination hr

theorem publicBatchWrapper86_f10996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 39) = a (.wire 51 75) * a (.virt 10082) := by
  have c46113 := (publicBatchWrapper86_copies1441 a h).2.1
  have c46114 := (publicBatchWrapper86_copies1441 a h).2.2.1
  have c46115 := (publicBatchWrapper86_copies1441 a h).2.2.2.1
  have e_737_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_9
  simp only [← c46113, ← c46114, ← c46115] at e_737_9
  have hr := e_737_9
  linear_combination hr

theorem publicBatchWrapper86_f10997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 43) = a (.wire 51 75) * a (.virt 10083) := by
  have c46116 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.1
  have c46117 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.1
  have c46118 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.1
  have e_737_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_10
  simp only [← c46116, ← c46117, ← c46118] at e_737_10
  have hr := e_737_10
  linear_combination hr

theorem publicBatchWrapper86_f10998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 47) = a (.wire 51 75) * a (.virt 10084) := by
  have c46119 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.1
  have c46120 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.1
  have c46121 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.1
  have e_737_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_11
  simp only [← c46119, ← c46120, ← c46121] at e_737_11
  have hr := e_737_11
  linear_combination hr

theorem publicBatchWrapper86_f10999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 51) = a (.wire 51 75) * a (.virt 10085) := by
  have c46122 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46123 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46124 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_12
  simp only [← c46122, ← c46123, ← c46124] at e_737_12
  have hr := e_737_12
  linear_combination hr

theorem publicBatchWrapper86_f11000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 55) = a (.wire 51 75) * a (.virt 10086) := by
  have c46125 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46126 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46127 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_13
  simp only [← c46125, ← c46126, ← c46127] at e_737_13
  have hr := e_737_13
  linear_combination hr

theorem publicBatchWrapper86_f11001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 59) = a (.wire 51 75) * a (.virt 10087) := by
  have c46128 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46129 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46130 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_14
  simp only [← c46128, ← c46129, ← c46130] at e_737_14
  have hr := e_737_14
  linear_combination hr

theorem publicBatchWrapper86_f11002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 63) = a (.wire 51 75) * a (.virt 10088) := by
  have c46131 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46132 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46133 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_15
  simp only [← c46131, ← c46132, ← c46133] at e_737_15
  have hr := e_737_15
  linear_combination hr

theorem publicBatchWrapper86_f11003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 67) = a (.wire 51 75) * a (.virt 10089) := by
  have c46134 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46135 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46136 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_16
  simp only [← c46134, ← c46135, ← c46136] at e_737_16
  have hr := e_737_16
  linear_combination hr

theorem publicBatchWrapper86_f11004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 71) = a (.wire 51 75) * a (.virt 10090) := by
  have c46137 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46138 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46139 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_17
  simp only [← c46137, ← c46138, ← c46139] at e_737_17
  have hr := e_737_17
  linear_combination hr

theorem publicBatchWrapper86_f11005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 75) = a (.wire 51 75) * a (.virt 10091) := by
  have c46140 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46141 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46142 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_737_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_18
  simp only [← c46140, ← c46141, ← c46142] at e_737_18
  have hr := e_737_18
  linear_combination hr

theorem publicBatchWrapper86_f11006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 737 79) = a (.wire 51 75) * a (.virt 10092) := by
  have c46143 := (publicBatchWrapper86_copies1441 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46144 := (publicBatchWrapper86_copies1442 a h).1
  have c46145 := (publicBatchWrapper86_copies1442 a h).2.1
  have e_737_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row737 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_737_19
  simp only [← c46143, ← c46144, ← c46145] at e_737_19
  have hr := e_737_19
  linear_combination hr

theorem publicBatchWrapper86_f11007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 3) = a (.wire 51 75) * a (.virt 10093) := by
  have c46146 := (publicBatchWrapper86_copies1442 a h).2.2.1
  have c46147 := (publicBatchWrapper86_copies1442 a h).2.2.2.1
  have c46148 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.1
  have e_738_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_0
  simp only [← c46146, ← c46147, ← c46148] at e_738_0
  have hr := e_738_0
  linear_combination hr

theorem publicBatchWrapper86_f11008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 7) = a (.wire 51 75) * a (.virt 10094) := by
  have c46149 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.1
  have c46150 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.1
  have c46151 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.1
  have e_738_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_1
  simp only [← c46149, ← c46150, ← c46151] at e_738_1
  have hr := e_738_1
  linear_combination hr

theorem publicBatchWrapper86_f11009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 11) = a (.wire 51 75) * a (.virt 10095) := by
  have c46152 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.1
  have c46153 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.1
  have c46154 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_738_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_2
  simp only [← c46152, ← c46153, ← c46154] at e_738_2
  have hr := e_738_2
  linear_combination hr

theorem publicBatchWrapper86_f11010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 15) = a (.wire 51 75) * a (.virt 10096) := by
  have c46155 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46156 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46157 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_3
  simp only [← c46155, ← c46156, ← c46157] at e_738_3
  have hr := e_738_3
  linear_combination hr

theorem publicBatchWrapper86_f11011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 19) = a (.wire 51 75) * a (.virt 10097) := by
  have c46158 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46159 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46160 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_4
  simp only [← c46158, ← c46159, ← c46160] at e_738_4
  have hr := e_738_4
  linear_combination hr

theorem publicBatchWrapper86_f11012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 23) = a (.wire 51 75) * a (.virt 10098) := by
  have c46161 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46162 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46163 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_5
  simp only [← c46161, ← c46162, ← c46163] at e_738_5
  have hr := e_738_5
  linear_combination hr

theorem publicBatchWrapper86_f11013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 27) = a (.wire 51 75) * a (.virt 10099) := by
  have c46164 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46165 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46166 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_6
  simp only [← c46164, ← c46165, ← c46166] at e_738_6
  have hr := e_738_6
  linear_combination hr

theorem publicBatchWrapper86_f11014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 31) = a (.wire 51 75) * a (.virt 10100) := by
  have c46167 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46168 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46169 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_7
  simp only [← c46167, ← c46168, ← c46169] at e_738_7
  have hr := e_738_7
  linear_combination hr

theorem publicBatchWrapper86_f11015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 35) = a (.wire 51 75) * a (.virt 10101) := by
  have c46170 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46171 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46172 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_8
  simp only [← c46170, ← c46171, ← c46172] at e_738_8
  have hr := e_738_8
  linear_combination hr

theorem publicBatchWrapper86_f11016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 39) = a (.wire 51 75) * a (.virt 10102) := by
  have c46173 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46174 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46175 := (publicBatchWrapper86_copies1442 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_738_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_9
  simp only [← c46173, ← c46174, ← c46175] at e_738_9
  have hr := e_738_9
  linear_combination hr

theorem publicBatchWrapper86_f11017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 43) = a (.wire 51 75) * a (.virt 10103) := by
  have c46176 := (publicBatchWrapper86_copies1443 a h).1
  have c46177 := (publicBatchWrapper86_copies1443 a h).2.1
  have c46178 := (publicBatchWrapper86_copies1443 a h).2.2.1
  have e_738_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_10
  simp only [← c46176, ← c46177, ← c46178] at e_738_10
  have hr := e_738_10
  linear_combination hr

theorem publicBatchWrapper86_f11018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 47) = a (.wire 51 75) * a (.virt 10104) := by
  have c46179 := (publicBatchWrapper86_copies1443 a h).2.2.2.1
  have c46180 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.1
  have c46181 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.1
  have e_738_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_11
  simp only [← c46179, ← c46180, ← c46181] at e_738_11
  have hr := e_738_11
  linear_combination hr

theorem publicBatchWrapper86_f11019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 51) = a (.wire 51 75) * a (.virt 10105) := by
  have c46182 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.1
  have c46183 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.1
  have c46184 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.1
  have e_738_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_12
  simp only [← c46182, ← c46183, ← c46184] at e_738_12
  have hr := e_738_12
  linear_combination hr

theorem publicBatchWrapper86_f11020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 55) = a (.wire 51 75) * a (.virt 10106) := by
  have c46185 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.1
  have c46186 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46187 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_13
  simp only [← c46185, ← c46186, ← c46187] at e_738_13
  have hr := e_738_13
  linear_combination hr

theorem publicBatchWrapper86_f11021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 59) = a (.wire 51 75) * a (.virt 10107) := by
  have c46188 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46189 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46190 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_14
  simp only [← c46188, ← c46189, ← c46190] at e_738_14
  have hr := e_738_14
  linear_combination hr

theorem publicBatchWrapper86_f11022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 63) = a (.wire 51 75) * a (.virt 10108) := by
  have c46191 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46192 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46193 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_15
  simp only [← c46191, ← c46192, ← c46193] at e_738_15
  have hr := e_738_15
  linear_combination hr

theorem publicBatchWrapper86_f11023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 67) = a (.wire 51 75) * a (.virt 10109) := by
  have c46194 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46195 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46196 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_16
  simp only [← c46194, ← c46195, ← c46196] at e_738_16
  have hr := e_738_16
  linear_combination hr

theorem publicBatchWrapper86_f11024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 71) = a (.wire 51 75) * a (.virt 10110) := by
  have c46197 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46198 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46199 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_17
  simp only [← c46197, ← c46198, ← c46199] at e_738_17
  have hr := e_738_17
  linear_combination hr

theorem publicBatchWrapper86_f11025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 75) = a (.wire 51 75) * a (.virt 10111) := by
  have c46200 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46201 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46202 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_18
  simp only [← c46200, ← c46201, ← c46202] at e_738_18
  have hr := e_738_18
  linear_combination hr

theorem publicBatchWrapper86_f11026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 738 79) = a (.wire 51 75) * a (.virt 10112) := by
  have c46203 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46204 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46205 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_738_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row738 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_738_19
  simp only [← c46203, ← c46204, ← c46205] at e_738_19
  have hr := e_738_19
  linear_combination hr

theorem publicBatchWrapper86_f11027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 3) = a (.wire 51 75) * a (.virt 10113) := by
  have c46206 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46207 := (publicBatchWrapper86_copies1443 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46208 := (publicBatchWrapper86_copies1444 a h).1
  have e_739_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_0
  simp only [← c46206, ← c46207, ← c46208] at e_739_0
  have hr := e_739_0
  linear_combination hr

theorem publicBatchWrapper86_f11028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 7) = a (.wire 51 75) * a (.virt 10114) := by
  have c46209 := (publicBatchWrapper86_copies1444 a h).2.1
  have c46210 := (publicBatchWrapper86_copies1444 a h).2.2.1
  have c46211 := (publicBatchWrapper86_copies1444 a h).2.2.2.1
  have e_739_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_1
  simp only [← c46209, ← c46210, ← c46211] at e_739_1
  have hr := e_739_1
  linear_combination hr

theorem publicBatchWrapper86_f11029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 11) = a (.wire 51 75) * a (.virt 10115) := by
  have c46212 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.1
  have c46213 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.1
  have c46214 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.1
  have e_739_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_2
  simp only [← c46212, ← c46213, ← c46214] at e_739_2
  have hr := e_739_2
  linear_combination hr

theorem publicBatchWrapper86_f11030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 15) = a (.wire 51 75) * a (.virt 10116) := by
  have c46215 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.1
  have c46216 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.1
  have c46217 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.1
  have e_739_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_3
  simp only [← c46215, ← c46216, ← c46217] at e_739_3
  have hr := e_739_3
  linear_combination hr

theorem publicBatchWrapper86_f11031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 19) = a (.wire 51 75) * a (.virt 10117) := by
  have c46218 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46219 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46220 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_4
  simp only [← c46218, ← c46219, ← c46220] at e_739_4
  have hr := e_739_4
  linear_combination hr

theorem publicBatchWrapper86_f11032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 23) = a (.wire 51 75) * a (.virt 10118) := by
  have c46221 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46222 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46223 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_5
  simp only [← c46221, ← c46222, ← c46223] at e_739_5
  have hr := e_739_5
  linear_combination hr

theorem publicBatchWrapper86_f11033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 27) = a (.wire 51 75) * a (.virt 10119) := by
  have c46224 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46225 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46226 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_6
  simp only [← c46224, ← c46225, ← c46226] at e_739_6
  have hr := e_739_6
  linear_combination hr

theorem publicBatchWrapper86_f11034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 31) = a (.wire 51 75) * a (.virt 10120) := by
  have c46227 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46228 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46229 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_7
  simp only [← c46227, ← c46228, ← c46229] at e_739_7
  have hr := e_739_7
  linear_combination hr

theorem publicBatchWrapper86_f11035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 35) = a (.wire 51 75) * a (.virt 10121) := by
  have c46230 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46231 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46232 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_8
  simp only [← c46230, ← c46231, ← c46232] at e_739_8
  have hr := e_739_8
  linear_combination hr

theorem publicBatchWrapper86_f11036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 39) = a (.wire 51 75) * a (.virt 10122) := by
  have c46233 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46234 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46235 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_9
  simp only [← c46233, ← c46234, ← c46235] at e_739_9
  have hr := e_739_9
  linear_combination hr

theorem publicBatchWrapper86_f11037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 43) = a (.wire 51 75) * a (.virt 10123) := by
  have c46236 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46237 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46238 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_10
  simp only [← c46236, ← c46237, ← c46238] at e_739_10
  have hr := e_739_10
  linear_combination hr

theorem publicBatchWrapper86_f11038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 47) = a (.wire 51 75) * a (.virt 10124) := by
  have c46239 := (publicBatchWrapper86_copies1444 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46240 := (publicBatchWrapper86_copies1445 a h).1
  have c46241 := (publicBatchWrapper86_copies1445 a h).2.1
  have e_739_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_11
  simp only [← c46239, ← c46240, ← c46241] at e_739_11
  have hr := e_739_11
  linear_combination hr

theorem publicBatchWrapper86_f11039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 51) = a (.wire 51 75) * a (.virt 10125) := by
  have c46242 := (publicBatchWrapper86_copies1445 a h).2.2.1
  have c46243 := (publicBatchWrapper86_copies1445 a h).2.2.2.1
  have c46244 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.1
  have e_739_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_12
  simp only [← c46242, ← c46243, ← c46244] at e_739_12
  have hr := e_739_12
  linear_combination hr

theorem publicBatchWrapper86_f11040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 55) = a (.wire 51 75) * a (.virt 10126) := by
  have c46245 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.1
  have c46246 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.1
  have c46247 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.1
  have e_739_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_13
  simp only [← c46245, ← c46246, ← c46247] at e_739_13
  have hr := e_739_13
  linear_combination hr

theorem publicBatchWrapper86_f11041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 59) = a (.wire 51 75) * a (.virt 10127) := by
  have c46248 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.1
  have c46249 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.1
  have c46250 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_739_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_14
  simp only [← c46248, ← c46249, ← c46250] at e_739_14
  have hr := e_739_14
  linear_combination hr

theorem publicBatchWrapper86_f11042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 63) = a (.wire 51 75) * a (.virt 10128) := by
  have c46251 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46252 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46253 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_15
  simp only [← c46251, ← c46252, ← c46253] at e_739_15
  have hr := e_739_15
  linear_combination hr

theorem publicBatchWrapper86_f11043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 67) = a (.wire 51 75) * a (.virt 10129) := by
  have c46254 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46255 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46256 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_16
  simp only [← c46254, ← c46255, ← c46256] at e_739_16
  have hr := e_739_16
  linear_combination hr

theorem publicBatchWrapper86_f11044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 71) = a (.wire 51 75) * a (.virt 10130) := by
  have c46257 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46258 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46259 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_17
  simp only [← c46257, ← c46258, ← c46259] at e_739_17
  have hr := e_739_17
  linear_combination hr

theorem publicBatchWrapper86_f11045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 75) = a (.wire 51 75) * a (.virt 10131) := by
  have c46260 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46261 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46262 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_18
  simp only [← c46260, ← c46261, ← c46262] at e_739_18
  have hr := e_739_18
  linear_combination hr

theorem publicBatchWrapper86_f11046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 739 79) = a (.wire 51 75) * a (.virt 10132) := by
  have c46263 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46264 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46265 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_739_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row739 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_739_19
  simp only [← c46263, ← c46264, ← c46265] at e_739_19
  have hr := e_739_19
  linear_combination hr

theorem publicBatchWrapper86_f11047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 3) = a (.wire 51 75) * a (.virt 10133) := by
  have c46266 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46267 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46268 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_0
  simp only [← c46266, ← c46267, ← c46268] at e_740_0
  have hr := e_740_0
  linear_combination hr

theorem publicBatchWrapper86_f11048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 7) = a (.wire 51 75) * a (.virt 10134) := by
  have c46269 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46270 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46271 := (publicBatchWrapper86_copies1445 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_740_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_1
  simp only [← c46269, ← c46270, ← c46271] at e_740_1
  have hr := e_740_1
  linear_combination hr

theorem publicBatchWrapper86_f11049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 11) = a (.wire 51 75) * a (.virt 10135) := by
  have c46272 := (publicBatchWrapper86_copies1446 a h).1
  have c46273 := (publicBatchWrapper86_copies1446 a h).2.1
  have c46274 := (publicBatchWrapper86_copies1446 a h).2.2.1
  have e_740_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_2
  simp only [← c46272, ← c46273, ← c46274] at e_740_2
  have hr := e_740_2
  linear_combination hr

theorem publicBatchWrapper86_f11050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 15) = a (.wire 51 75) * a (.virt 10136) := by
  have c46275 := (publicBatchWrapper86_copies1446 a h).2.2.2.1
  have c46276 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.1
  have c46277 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.1
  have e_740_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_3
  simp only [← c46275, ← c46276, ← c46277] at e_740_3
  have hr := e_740_3
  linear_combination hr

theorem publicBatchWrapper86_f11051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 19) = a (.wire 51 75) * a (.virt 10137) := by
  have c46278 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.1
  have c46279 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.1
  have c46280 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.1
  have e_740_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_4
  simp only [← c46278, ← c46279, ← c46280] at e_740_4
  have hr := e_740_4
  linear_combination hr

theorem publicBatchWrapper86_f11052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 23) = a (.wire 51 75) * a (.virt 10138) := by
  have c46281 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.1
  have c46282 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46283 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_5
  simp only [← c46281, ← c46282, ← c46283] at e_740_5
  have hr := e_740_5
  linear_combination hr

theorem publicBatchWrapper86_f11053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 27) = a (.wire 51 75) * a (.virt 10139) := by
  have c46284 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46285 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46286 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_6
  simp only [← c46284, ← c46285, ← c46286] at e_740_6
  have hr := e_740_6
  linear_combination hr

theorem publicBatchWrapper86_f11054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 31) = a (.wire 51 75) * a (.virt 10140) := by
  have c46287 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46288 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46289 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_7
  simp only [← c46287, ← c46288, ← c46289] at e_740_7
  have hr := e_740_7
  linear_combination hr

theorem publicBatchWrapper86_f11055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 35) = a (.wire 51 75) * a (.virt 10141) := by
  have c46290 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46291 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46292 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_8
  simp only [← c46290, ← c46291, ← c46292] at e_740_8
  have hr := e_740_8
  linear_combination hr

theorem publicBatchWrapper86_f11056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 39) = a (.wire 51 75) * a (.virt 10142) := by
  have c46293 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46294 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46295 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_9
  simp only [← c46293, ← c46294, ← c46295] at e_740_9
  have hr := e_740_9
  linear_combination hr

theorem publicBatchWrapper86_f11057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 43) = a (.wire 51 75) * a (.virt 10143) := by
  have c46296 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46297 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46298 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_10
  simp only [← c46296, ← c46297, ← c46298] at e_740_10
  have hr := e_740_10
  linear_combination hr

theorem publicBatchWrapper86_f11058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 47) = a (.wire 51 75) * a (.virt 10144) := by
  have c46299 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46300 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46301 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_11
  simp only [← c46299, ← c46300, ← c46301] at e_740_11
  have hr := e_740_11
  linear_combination hr

theorem publicBatchWrapper86_f11059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 51) = a (.wire 51 75) * a (.virt 10145) := by
  have c46302 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46303 := (publicBatchWrapper86_copies1446 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46304 := (publicBatchWrapper86_copies1447 a h).1
  have e_740_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_12
  simp only [← c46302, ← c46303, ← c46304] at e_740_12
  have hr := e_740_12
  linear_combination hr

theorem publicBatchWrapper86_f11060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 55) = a (.wire 51 75) * a (.virt 10146) := by
  have c46305 := (publicBatchWrapper86_copies1447 a h).2.1
  have c46306 := (publicBatchWrapper86_copies1447 a h).2.2.1
  have c46307 := (publicBatchWrapper86_copies1447 a h).2.2.2.1
  have e_740_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_13
  simp only [← c46305, ← c46306, ← c46307] at e_740_13
  have hr := e_740_13
  linear_combination hr

theorem publicBatchWrapper86_f11061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 59) = a (.wire 51 75) * a (.virt 10147) := by
  have c46308 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.1
  have c46309 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.1
  have c46310 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.1
  have e_740_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_14
  simp only [← c46308, ← c46309, ← c46310] at e_740_14
  have hr := e_740_14
  linear_combination hr

theorem publicBatchWrapper86_f11062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 63) = a (.wire 51 75) * a (.virt 10148) := by
  have c46311 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.1
  have c46312 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.1
  have c46313 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.1
  have e_740_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_15
  simp only [← c46311, ← c46312, ← c46313] at e_740_15
  have hr := e_740_15
  linear_combination hr

theorem publicBatchWrapper86_f11063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 67) = a (.wire 51 75) * a (.virt 10149) := by
  have c46314 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46315 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46316 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_16
  simp only [← c46314, ← c46315, ← c46316] at e_740_16
  have hr := e_740_16
  linear_combination hr

theorem publicBatchWrapper86_f11064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 71) = a (.wire 51 75) * a (.virt 10150) := by
  have c46317 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46318 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46319 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_17
  simp only [← c46317, ← c46318, ← c46319] at e_740_17
  have hr := e_740_17
  linear_combination hr

theorem publicBatchWrapper86_f11065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 75) = a (.wire 51 75) * a (.virt 10151) := by
  have c46320 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46321 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46322 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_18
  simp only [← c46320, ← c46321, ← c46322] at e_740_18
  have hr := e_740_18
  linear_combination hr

theorem publicBatchWrapper86_f11066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 740 79) = a (.wire 51 75) * a (.virt 10152) := by
  have c46323 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46324 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46325 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_740_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row740 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_740_19
  simp only [← c46323, ← c46324, ← c46325] at e_740_19
  have hr := e_740_19
  linear_combination hr

theorem publicBatchWrapper86_f11067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 3) = a (.wire 51 75) * a (.virt 10153) := by
  have c46326 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46327 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46328 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_0
  simp only [← c46326, ← c46327, ← c46328] at e_741_0
  have hr := e_741_0
  linear_combination hr

theorem publicBatchWrapper86_f11068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 7) = a (.wire 51 75) * a (.virt 10154) := by
  have c46329 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46330 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46331 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_1
  simp only [← c46329, ← c46330, ← c46331] at e_741_1
  have hr := e_741_1
  linear_combination hr

theorem publicBatchWrapper86_f11069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 11) = a (.wire 51 75) * a (.virt 10155) := by
  have c46332 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46333 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46334 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_2
  simp only [← c46332, ← c46333, ← c46334] at e_741_2
  have hr := e_741_2
  linear_combination hr

theorem publicBatchWrapper86_f11070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 15) = a (.wire 51 75) * a (.virt 10156) := by
  have c46335 := (publicBatchWrapper86_copies1447 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46336 := (publicBatchWrapper86_copies1448 a h).1
  have c46337 := (publicBatchWrapper86_copies1448 a h).2.1
  have e_741_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_3
  simp only [← c46335, ← c46336, ← c46337] at e_741_3
  have hr := e_741_3
  linear_combination hr

theorem publicBatchWrapper86_f11071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 19) = a (.wire 51 75) * a (.virt 10157) := by
  have c46338 := (publicBatchWrapper86_copies1448 a h).2.2.1
  have c46339 := (publicBatchWrapper86_copies1448 a h).2.2.2.1
  have c46340 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.1
  have e_741_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_4
  simp only [← c46338, ← c46339, ← c46340] at e_741_4
  have hr := e_741_4
  linear_combination hr

theorem publicBatchWrapper86_f11072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 23) = a (.wire 51 75) * a (.virt 10158) := by
  have c46341 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.1
  have c46342 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.1
  have c46343 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.1
  have e_741_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_5
  simp only [← c46341, ← c46342, ← c46343] at e_741_5
  have hr := e_741_5
  linear_combination hr

theorem publicBatchWrapper86_f11073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 27) = a (.wire 51 75) * a (.virt 10159) := by
  have c46344 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.1
  have c46345 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.1
  have c46346 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_741_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_6
  simp only [← c46344, ← c46345, ← c46346] at e_741_6
  have hr := e_741_6
  linear_combination hr

theorem publicBatchWrapper86_f11074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 31) = a (.wire 51 75) * a (.virt 10160) := by
  have c46347 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46348 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46349 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_7
  simp only [← c46347, ← c46348, ← c46349] at e_741_7
  have hr := e_741_7
  linear_combination hr

theorem publicBatchWrapper86_f11075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 35) = a (.wire 51 75) * a (.virt 10161) := by
  have c46350 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46351 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46352 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_8
  simp only [← c46350, ← c46351, ← c46352] at e_741_8
  have hr := e_741_8
  linear_combination hr

theorem publicBatchWrapper86_f11076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 39) = a (.wire 51 75) * a (.virt 10162) := by
  have c46353 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46354 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46355 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_9
  simp only [← c46353, ← c46354, ← c46355] at e_741_9
  have hr := e_741_9
  linear_combination hr

theorem publicBatchWrapper86_f11077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 43) = a (.wire 51 75) * a (.virt 10163) := by
  have c46356 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46357 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46358 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_10
  simp only [← c46356, ← c46357, ← c46358] at e_741_10
  have hr := e_741_10
  linear_combination hr

theorem publicBatchWrapper86_f11078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 47) = a (.wire 51 75) * a (.virt 10164) := by
  have c46359 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46360 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46361 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_11
  simp only [← c46359, ← c46360, ← c46361] at e_741_11
  have hr := e_741_11
  linear_combination hr

theorem publicBatchWrapper86_f11079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 51) = a (.wire 51 75) * a (.virt 10165) := by
  have c46362 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46363 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46364 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_12
  simp only [← c46362, ← c46363, ← c46364] at e_741_12
  have hr := e_741_12
  linear_combination hr

theorem publicBatchWrapper86_f11080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 55) = a (.wire 51 75) * a (.virt 10166) := by
  have c46365 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46366 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46367 := (publicBatchWrapper86_copies1448 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_741_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_13
  simp only [← c46365, ← c46366, ← c46367] at e_741_13
  have hr := e_741_13
  linear_combination hr

theorem publicBatchWrapper86_f11081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 59) = a (.wire 51 75) * a (.virt 10167) := by
  have c46368 := (publicBatchWrapper86_copies1449 a h).1
  have c46369 := (publicBatchWrapper86_copies1449 a h).2.1
  have c46370 := (publicBatchWrapper86_copies1449 a h).2.2.1
  have e_741_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_14
  simp only [← c46368, ← c46369, ← c46370] at e_741_14
  have hr := e_741_14
  linear_combination hr

theorem publicBatchWrapper86_f11082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 63) = a (.wire 51 75) * a (.virt 10168) := by
  have c46371 := (publicBatchWrapper86_copies1449 a h).2.2.2.1
  have c46372 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.1
  have c46373 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.1
  have e_741_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_15
  simp only [← c46371, ← c46372, ← c46373] at e_741_15
  have hr := e_741_15
  linear_combination hr

theorem publicBatchWrapper86_f11083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 67) = a (.wire 51 75) * a (.virt 10169) := by
  have c46374 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.1
  have c46375 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.1
  have c46376 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.1
  have e_741_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_16
  simp only [← c46374, ← c46375, ← c46376] at e_741_16
  have hr := e_741_16
  linear_combination hr

theorem publicBatchWrapper86_f11084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 71) = a (.wire 53 31) * a (.virt 10210) := by
  have c46377 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.1
  have c46378 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46379 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_17
  simp only [← c46377, ← c46378, ← c46379] at e_741_17
  have hr := e_741_17
  linear_combination hr

theorem publicBatchWrapper86_f11085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 75) = a (.wire 53 31) * a (.virt 10211) := by
  have c46380 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46381 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46382 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_18
  simp only [← c46380, ← c46381, ← c46382] at e_741_18
  have hr := e_741_18
  linear_combination hr

theorem publicBatchWrapper86_f11086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 741 79) = a (.wire 53 31) * a (.virt 10212) := by
  have c46383 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46384 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46385 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_741_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row741 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_741_19
  simp only [← c46383, ← c46384, ← c46385] at e_741_19
  have hr := e_741_19
  linear_combination hr

theorem publicBatchWrapper86_f11087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 3) = a (.wire 53 31) * a (.virt 10213) := by
  have c46386 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46387 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46388 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_0
  simp only [← c46386, ← c46387, ← c46388] at e_742_0
  have hr := e_742_0
  linear_combination hr

theorem publicBatchWrapper86_f11088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 7) = a (.wire 53 31) * a (.virt 10214) := by
  have c46389 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46390 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46391 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_1
  simp only [← c46389, ← c46390, ← c46391] at e_742_1
  have hr := e_742_1
  linear_combination hr

theorem publicBatchWrapper86_f11089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 11) = a (.wire 53 31) * a (.virt 10215) := by
  have c46392 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46393 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46394 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_2
  simp only [← c46392, ← c46393, ← c46394] at e_742_2
  have hr := e_742_2
  linear_combination hr

theorem publicBatchWrapper86_f11090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 15) = a (.wire 53 31) * a (.virt 10216) := by
  have c46395 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46396 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46397 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_3
  simp only [← c46395, ← c46396, ← c46397] at e_742_3
  have hr := e_742_3
  linear_combination hr

theorem publicBatchWrapper86_f11091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 19) = a (.wire 53 31) * a (.virt 10217) := by
  have c46398 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46399 := (publicBatchWrapper86_copies1449 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46400 := (publicBatchWrapper86_copies1450 a h).1
  have e_742_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_4
  simp only [← c46398, ← c46399, ← c46400] at e_742_4
  have hr := e_742_4
  linear_combination hr

theorem publicBatchWrapper86_f11092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 23) = a (.wire 53 31) * a (.virt 10218) := by
  have c46401 := (publicBatchWrapper86_copies1450 a h).2.1
  have c46402 := (publicBatchWrapper86_copies1450 a h).2.2.1
  have c46403 := (publicBatchWrapper86_copies1450 a h).2.2.2.1
  have e_742_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_5
  simp only [← c46401, ← c46402, ← c46403] at e_742_5
  have hr := e_742_5
  linear_combination hr

theorem publicBatchWrapper86_f11093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 27) = a (.wire 53 31) * a (.virt 10219) := by
  have c46404 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.1
  have c46405 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.1
  have c46406 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.1
  have e_742_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_6
  simp only [← c46404, ← c46405, ← c46406] at e_742_6
  have hr := e_742_6
  linear_combination hr

theorem publicBatchWrapper86_f11094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 31) = a (.wire 53 31) * a (.virt 10220) := by
  have c46407 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.1
  have c46408 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.1
  have c46409 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.1
  have e_742_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_7
  simp only [← c46407, ← c46408, ← c46409] at e_742_7
  have hr := e_742_7
  linear_combination hr

theorem publicBatchWrapper86_f11095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 35) = a (.wire 53 31) * a (.virt 10221) := by
  have c46410 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46411 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46412 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_8
  simp only [← c46410, ← c46411, ← c46412] at e_742_8
  have hr := e_742_8
  linear_combination hr

theorem publicBatchWrapper86_f11096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 39) = a (.wire 53 31) * a (.virt 10222) := by
  have c46413 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46414 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46415 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_9
  simp only [← c46413, ← c46414, ← c46415] at e_742_9
  have hr := e_742_9
  linear_combination hr

theorem publicBatchWrapper86_f11097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 43) = a (.wire 53 31) * a (.virt 10223) := by
  have c46416 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46417 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46418 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_10
  simp only [← c46416, ← c46417, ← c46418] at e_742_10
  have hr := e_742_10
  linear_combination hr

theorem publicBatchWrapper86_f11098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 47) = a (.wire 53 31) * a (.virt 10224) := by
  have c46419 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46420 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46421 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_11
  simp only [← c46419, ← c46420, ← c46421] at e_742_11
  have hr := e_742_11
  linear_combination hr

theorem publicBatchWrapper86_f11099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 51) = a (.wire 53 31) * a (.virt 10225) := by
  have c46422 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46423 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46424 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_12
  simp only [← c46422, ← c46423, ← c46424] at e_742_12
  have hr := e_742_12
  linear_combination hr

theorem publicBatchWrapper86_f11100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 55) = a (.wire 53 31) * a (.virt 10226) := by
  have c46425 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46426 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46427 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_13
  simp only [← c46425, ← c46426, ← c46427] at e_742_13
  have hr := e_742_13
  linear_combination hr

theorem publicBatchWrapper86_f11101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 59) = a (.wire 53 31) * a (.virt 10227) := by
  have c46428 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46429 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46430 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_14
  simp only [← c46428, ← c46429, ← c46430] at e_742_14
  have hr := e_742_14
  linear_combination hr

theorem publicBatchWrapper86_f11102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 63) = a (.wire 53 31) * a (.virt 10228) := by
  have c46431 := (publicBatchWrapper86_copies1450 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46432 := (publicBatchWrapper86_copies1451 a h).1
  have c46433 := (publicBatchWrapper86_copies1451 a h).2.1
  have e_742_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_15
  simp only [← c46431, ← c46432, ← c46433] at e_742_15
  have hr := e_742_15
  linear_combination hr

theorem publicBatchWrapper86_f11103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 67) = a (.wire 53 31) * a (.virt 10229) := by
  have c46434 := (publicBatchWrapper86_copies1451 a h).2.2.1
  have c46435 := (publicBatchWrapper86_copies1451 a h).2.2.2.1
  have c46436 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.1
  have e_742_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_16
  simp only [← c46434, ← c46435, ← c46436] at e_742_16
  have hr := e_742_16
  linear_combination hr

theorem publicBatchWrapper86_f11104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 71) = a (.wire 53 31) * a (.virt 10230) := by
  have c46437 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.1
  have c46438 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.1
  have c46439 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.1
  have e_742_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_17
  simp only [← c46437, ← c46438, ← c46439] at e_742_17
  have hr := e_742_17
  linear_combination hr

theorem publicBatchWrapper86_f11105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 75) = a (.wire 53 31) * a (.virt 10231) := by
  have c46440 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.1
  have c46441 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.1
  have c46442 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_742_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_18
  simp only [← c46440, ← c46441, ← c46442] at e_742_18
  have hr := e_742_18
  linear_combination hr

theorem publicBatchWrapper86_f11106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 742 79) = a (.wire 53 31) * a (.virt 10232) := by
  have c46443 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46444 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46445 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_742_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row742 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_742_19
  simp only [← c46443, ← c46444, ← c46445] at e_742_19
  have hr := e_742_19
  linear_combination hr

theorem publicBatchWrapper86_f11107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 3) = a (.wire 53 31) * a (.virt 10233) := by
  have c46446 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46447 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46448 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_0
  simp only [← c46446, ← c46447, ← c46448] at e_743_0
  have hr := e_743_0
  linear_combination hr

theorem publicBatchWrapper86_f11108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 7) = a (.wire 53 31) * a (.virt 10234) := by
  have c46449 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46450 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46451 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_1
  simp only [← c46449, ← c46450, ← c46451] at e_743_1
  have hr := e_743_1
  linear_combination hr

theorem publicBatchWrapper86_f11109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 11) = a (.wire 53 31) * a (.virt 10235) := by
  have c46452 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46453 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46454 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_2
  simp only [← c46452, ← c46453, ← c46454] at e_743_2
  have hr := e_743_2
  linear_combination hr

theorem publicBatchWrapper86_f11110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 15) = a (.wire 53 31) * a (.virt 10236) := by
  have c46455 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46456 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46457 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_3
  simp only [← c46455, ← c46456, ← c46457] at e_743_3
  have hr := e_743_3
  linear_combination hr

theorem publicBatchWrapper86_f11111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 19) = a (.wire 53 31) * a (.virt 10237) := by
  have c46458 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46459 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46460 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_4
  simp only [← c46458, ← c46459, ← c46460] at e_743_4
  have hr := e_743_4
  linear_combination hr

theorem publicBatchWrapper86_f11112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 23) = a (.wire 53 31) * a (.virt 10238) := by
  have c46461 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46462 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46463 := (publicBatchWrapper86_copies1451 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_743_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_5
  simp only [← c46461, ← c46462, ← c46463] at e_743_5
  have hr := e_743_5
  linear_combination hr

theorem publicBatchWrapper86_f11113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 27) = a (.wire 53 31) * a (.virt 10239) := by
  have c46464 := (publicBatchWrapper86_copies1452 a h).1
  have c46465 := (publicBatchWrapper86_copies1452 a h).2.1
  have c46466 := (publicBatchWrapper86_copies1452 a h).2.2.1
  have e_743_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_6
  simp only [← c46464, ← c46465, ← c46466] at e_743_6
  have hr := e_743_6
  linear_combination hr

theorem publicBatchWrapper86_f11114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 31) = a (.wire 53 31) * a (.virt 10240) := by
  have c46467 := (publicBatchWrapper86_copies1452 a h).2.2.2.1
  have c46468 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.1
  have c46469 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.1
  have e_743_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_7
  simp only [← c46467, ← c46468, ← c46469] at e_743_7
  have hr := e_743_7
  linear_combination hr

theorem publicBatchWrapper86_f11115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 35) = a (.wire 53 31) * a (.virt 10241) := by
  have c46470 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.1
  have c46471 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.1
  have c46472 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.1
  have e_743_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_8
  simp only [← c46470, ← c46471, ← c46472] at e_743_8
  have hr := e_743_8
  linear_combination hr

theorem publicBatchWrapper86_f11116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 39) = a (.wire 53 31) * a (.virt 10242) := by
  have c46473 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.1
  have c46474 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46475 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_9
  simp only [← c46473, ← c46474, ← c46475] at e_743_9
  have hr := e_743_9
  linear_combination hr

theorem publicBatchWrapper86_f11117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 43) = a (.wire 53 31) * a (.virt 10243) := by
  have c46476 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46477 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46478 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_10
  simp only [← c46476, ← c46477, ← c46478] at e_743_10
  have hr := e_743_10
  linear_combination hr

theorem publicBatchWrapper86_f11118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 47) = a (.wire 53 31) * a (.virt 10244) := by
  have c46479 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46480 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46481 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_11
  simp only [← c46479, ← c46480, ← c46481] at e_743_11
  have hr := e_743_11
  linear_combination hr

theorem publicBatchWrapper86_f11119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 51) = a (.wire 53 31) * a (.virt 10245) := by
  have c46482 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46483 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46484 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_12
  simp only [← c46482, ← c46483, ← c46484] at e_743_12
  have hr := e_743_12
  linear_combination hr

theorem publicBatchWrapper86_f11120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 55) = a (.wire 53 31) * a (.virt 10246) := by
  have c46485 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46486 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46487 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_13
  simp only [← c46485, ← c46486, ← c46487] at e_743_13
  have hr := e_743_13
  linear_combination hr

theorem publicBatchWrapper86_f11121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 59) = a (.wire 53 31) * a (.virt 10247) := by
  have c46488 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46489 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46490 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_14
  simp only [← c46488, ← c46489, ← c46490] at e_743_14
  have hr := e_743_14
  linear_combination hr

theorem publicBatchWrapper86_f11122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 63) = a (.wire 53 31) * a (.virt 10248) := by
  have c46491 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46492 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46493 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_743_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_15
  simp only [← c46491, ← c46492, ← c46493] at e_743_15
  have hr := e_743_15
  linear_combination hr

theorem publicBatchWrapper86_f11123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 67) = a (.wire 53 31) * a (.virt 10249) := by
  have c46494 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46495 := (publicBatchWrapper86_copies1452 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46496 := (publicBatchWrapper86_copies1453 a h).1
  have e_743_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_16
  simp only [← c46494, ← c46495, ← c46496] at e_743_16
  have hr := e_743_16
  linear_combination hr

theorem publicBatchWrapper86_f11124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 71) = a (.wire 53 31) * a (.virt 10250) := by
  have c46497 := (publicBatchWrapper86_copies1453 a h).2.1
  have c46498 := (publicBatchWrapper86_copies1453 a h).2.2.1
  have c46499 := (publicBatchWrapper86_copies1453 a h).2.2.2.1
  have e_743_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_17
  simp only [← c46497, ← c46498, ← c46499] at e_743_17
  have hr := e_743_17
  linear_combination hr

theorem publicBatchWrapper86_f11125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 75) = a (.wire 53 31) * a (.virt 10251) := by
  have c46500 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.1
  have c46501 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.1
  have c46502 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.1
  have e_743_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_18
  simp only [← c46500, ← c46501, ← c46502] at e_743_18
  have hr := e_743_18
  linear_combination hr

theorem publicBatchWrapper86_f11126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 743 79) = a (.wire 53 31) * a (.virt 10252) := by
  have c46503 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.1
  have c46504 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.1
  have c46505 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.1
  have e_743_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row743 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_743_19
  simp only [← c46503, ← c46504, ← c46505] at e_743_19
  have hr := e_743_19
  linear_combination hr

theorem publicBatchWrapper86_f11127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 3) = a (.wire 53 31) * a (.virt 10253) := by
  have c46506 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46507 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46508 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_0
  simp only [← c46506, ← c46507, ← c46508] at e_744_0
  have hr := e_744_0
  linear_combination hr

theorem publicBatchWrapper86_f11128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 7) = a (.wire 53 31) * a (.virt 10254) := by
  have c46509 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46510 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46511 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_1
  simp only [← c46509, ← c46510, ← c46511] at e_744_1
  have hr := e_744_1
  linear_combination hr

theorem publicBatchWrapper86_f11129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 11) = a (.wire 53 31) * a (.virt 10255) := by
  have c46512 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46513 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46514 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_2
  simp only [← c46512, ← c46513, ← c46514] at e_744_2
  have hr := e_744_2
  linear_combination hr

theorem publicBatchWrapper86_f11130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 15) = a (.wire 53 31) * a (.virt 10256) := by
  have c46515 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46516 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46517 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_3
  simp only [← c46515, ← c46516, ← c46517] at e_744_3
  have hr := e_744_3
  linear_combination hr

theorem publicBatchWrapper86_f11131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 19) = a (.wire 53 31) * a (.virt 10257) := by
  have c46518 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46519 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46520 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_4
  simp only [← c46518, ← c46519, ← c46520] at e_744_4
  have hr := e_744_4
  linear_combination hr

theorem publicBatchWrapper86_f11132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 23) = a (.wire 53 31) * a (.virt 10258) := by
  have c46521 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46522 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46523 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_5
  simp only [← c46521, ← c46522, ← c46523] at e_744_5
  have hr := e_744_5
  linear_combination hr

theorem publicBatchWrapper86_f11133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 27) = a (.wire 53 31) * a (.virt 10259) := by
  have c46524 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46525 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46526 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_6
  simp only [← c46524, ← c46525, ← c46526] at e_744_6
  have hr := e_744_6
  linear_combination hr

theorem publicBatchWrapper86_f11134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 31) = a (.wire 53 31) * a (.virt 10260) := by
  have c46527 := (publicBatchWrapper86_copies1453 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46528 := (publicBatchWrapper86_copies1454 a h).1
  have c46529 := (publicBatchWrapper86_copies1454 a h).2.1
  have e_744_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_7
  simp only [← c46527, ← c46528, ← c46529] at e_744_7
  have hr := e_744_7
  linear_combination hr

theorem publicBatchWrapper86_f11135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 35) = a (.wire 53 31) * a (.virt 10261) := by
  have c46530 := (publicBatchWrapper86_copies1454 a h).2.2.1
  have c46531 := (publicBatchWrapper86_copies1454 a h).2.2.2.1
  have c46532 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.1
  have e_744_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_8
  simp only [← c46530, ← c46531, ← c46532] at e_744_8
  have hr := e_744_8
  linear_combination hr

theorem publicBatchWrapper86_f11136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 39) = a (.wire 53 31) * a (.virt 10262) := by
  have c46533 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.1
  have c46534 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.1
  have c46535 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.1
  have e_744_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_9
  simp only [← c46533, ← c46534, ← c46535] at e_744_9
  have hr := e_744_9
  linear_combination hr

theorem publicBatchWrapper86_f11137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 43) = a (.wire 53 31) * a (.virt 10263) := by
  have c46536 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.1
  have c46537 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.1
  have c46538 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_744_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_10
  simp only [← c46536, ← c46537, ← c46538] at e_744_10
  have hr := e_744_10
  linear_combination hr

theorem publicBatchWrapper86_f11138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 47) = a (.wire 53 31) * a (.virt 10264) := by
  have c46539 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46540 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46541 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_11
  simp only [← c46539, ← c46540, ← c46541] at e_744_11
  have hr := e_744_11
  linear_combination hr

theorem publicBatchWrapper86_f11139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 51) = a (.wire 53 31) * a (.virt 10265) := by
  have c46542 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46543 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46544 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_12
  simp only [← c46542, ← c46543, ← c46544] at e_744_12
  have hr := e_744_12
  linear_combination hr

theorem publicBatchWrapper86_f11140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 55) = a (.wire 53 31) * a (.virt 10266) := by
  have c46545 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46546 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46547 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_13
  simp only [← c46545, ← c46546, ← c46547] at e_744_13
  have hr := e_744_13
  linear_combination hr

theorem publicBatchWrapper86_f11141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 59) = a (.wire 53 31) * a (.virt 10267) := by
  have c46548 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46549 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46550 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_14
  simp only [← c46548, ← c46549, ← c46550] at e_744_14
  have hr := e_744_14
  linear_combination hr

theorem publicBatchWrapper86_f11142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 63) = a (.wire 53 31) * a (.virt 10268) := by
  have c46551 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46552 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46553 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_15
  simp only [← c46551, ← c46552, ← c46553] at e_744_15
  have hr := e_744_15
  linear_combination hr

theorem publicBatchWrapper86_f11143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 67) = a (.wire 53 31) * a (.virt 10269) := by
  have c46554 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46555 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46556 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_744_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_16
  simp only [← c46554, ← c46555, ← c46556] at e_744_16
  have hr := e_744_16
  linear_combination hr

theorem publicBatchWrapper86_f11144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 71) = a (.wire 53 31) * a (.virt 10270) := by
  have c46557 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46558 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46559 := (publicBatchWrapper86_copies1454 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_744_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_17
  simp only [← c46557, ← c46558, ← c46559] at e_744_17
  have hr := e_744_17
  linear_combination hr

theorem publicBatchWrapper86_f11145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 75) = a (.wire 53 31) * a (.virt 10271) := by
  have c46560 := (publicBatchWrapper86_copies1455 a h).1
  have c46561 := (publicBatchWrapper86_copies1455 a h).2.1
  have c46562 := (publicBatchWrapper86_copies1455 a h).2.2.1
  have e_744_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_18
  simp only [← c46560, ← c46561, ← c46562] at e_744_18
  have hr := e_744_18
  linear_combination hr

theorem publicBatchWrapper86_f11146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 744 79) = a (.wire 53 31) * a (.virt 10272) := by
  have c46563 := (publicBatchWrapper86_copies1455 a h).2.2.2.1
  have c46564 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.1
  have c46565 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.1
  have e_744_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row744 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_744_19
  simp only [← c46563, ← c46564, ← c46565] at e_744_19
  have hr := e_744_19
  linear_combination hr

theorem publicBatchWrapper86_f11147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 3) = a (.wire 53 31) * a (.virt 10273) := by
  have c46566 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.1
  have c46567 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.1
  have c46568 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.1
  have e_745_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_0
  simp only [← c46566, ← c46567, ← c46568] at e_745_0
  have hr := e_745_0
  linear_combination hr

theorem publicBatchWrapper86_f11148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 7) = a (.wire 53 31) * a (.virt 10274) := by
  have c46569 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.1
  have c46570 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46571 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_1
  simp only [← c46569, ← c46570, ← c46571] at e_745_1
  have hr := e_745_1
  linear_combination hr

theorem publicBatchWrapper86_f11149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 11) = a (.wire 53 31) * a (.virt 10275) := by
  have c46572 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46573 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46574 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_2
  simp only [← c46572, ← c46573, ← c46574] at e_745_2
  have hr := e_745_2
  linear_combination hr

theorem publicBatchWrapper86_f11150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 15) = a (.wire 53 31) * a (.virt 10276) := by
  have c46575 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46576 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46577 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_3
  simp only [← c46575, ← c46576, ← c46577] at e_745_3
  have hr := e_745_3
  linear_combination hr

theorem publicBatchWrapper86_f11151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 19) = a (.wire 53 31) * a (.virt 10277) := by
  have c46578 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46579 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46580 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_4
  simp only [← c46578, ← c46579, ← c46580] at e_745_4
  have hr := e_745_4
  linear_combination hr

theorem publicBatchWrapper86_f11152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 23) = a (.wire 53 31) * a (.virt 10278) := by
  have c46581 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46582 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46583 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_5
  simp only [← c46581, ← c46582, ← c46583] at e_745_5
  have hr := e_745_5
  linear_combination hr

theorem publicBatchWrapper86_f11153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 27) = a (.wire 53 31) * a (.virt 10279) := by
  have c46584 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46585 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46586 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_6
  simp only [← c46584, ← c46585, ← c46586] at e_745_6
  have hr := e_745_6
  linear_combination hr

theorem publicBatchWrapper86_f11154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 31) = a (.wire 53 31) * a (.virt 10280) := by
  have c46587 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46588 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46589 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_7
  simp only [← c46587, ← c46588, ← c46589] at e_745_7
  have hr := e_745_7
  linear_combination hr

theorem publicBatchWrapper86_f11155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 35) = a (.wire 53 31) * a (.virt 10281) := by
  have c46590 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46591 := (publicBatchWrapper86_copies1455 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46592 := (publicBatchWrapper86_copies1456 a h).1
  have e_745_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_8
  simp only [← c46590, ← c46591, ← c46592] at e_745_8
  have hr := e_745_8
  linear_combination hr

theorem publicBatchWrapper86_f11156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 39) = a (.wire 53 31) * a (.virt 10282) := by
  have c46593 := (publicBatchWrapper86_copies1456 a h).2.1
  have c46594 := (publicBatchWrapper86_copies1456 a h).2.2.1
  have c46595 := (publicBatchWrapper86_copies1456 a h).2.2.2.1
  have e_745_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_9
  simp only [← c46593, ← c46594, ← c46595] at e_745_9
  have hr := e_745_9
  linear_combination hr

theorem publicBatchWrapper86_f11157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 43) = a (.wire 53 31) * a (.virt 10283) := by
  have c46596 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.1
  have c46597 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.1
  have c46598 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.1
  have e_745_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_10
  simp only [← c46596, ← c46597, ← c46598] at e_745_10
  have hr := e_745_10
  linear_combination hr

theorem publicBatchWrapper86_f11158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 47) = a (.wire 53 31) * a (.virt 10284) := by
  have c46599 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.1
  have c46600 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.1
  have c46601 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.1
  have e_745_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_11
  simp only [← c46599, ← c46600, ← c46601] at e_745_11
  have hr := e_745_11
  linear_combination hr

theorem publicBatchWrapper86_f11159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 51) = a (.wire 53 31) * a (.virt 10285) := by
  have c46602 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46603 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46604 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_12
  simp only [← c46602, ← c46603, ← c46604] at e_745_12
  have hr := e_745_12
  linear_combination hr

theorem publicBatchWrapper86_f11160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 55) = a (.wire 53 31) * a (.virt 10286) := by
  have c46605 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46606 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46607 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_13
  simp only [← c46605, ← c46606, ← c46607] at e_745_13
  have hr := e_745_13
  linear_combination hr

theorem publicBatchWrapper86_f11161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 59) = a (.wire 53 31) * a (.virt 10287) := by
  have c46608 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46609 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46610 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_14
  simp only [← c46608, ← c46609, ← c46610] at e_745_14
  have hr := e_745_14
  linear_combination hr

theorem publicBatchWrapper86_f11162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 63) = a (.wire 53 31) * a (.virt 10288) := by
  have c46611 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46612 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46613 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_15
  simp only [← c46611, ← c46612, ← c46613] at e_745_15
  have hr := e_745_15
  linear_combination hr

theorem publicBatchWrapper86_f11163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 67) = a (.wire 53 31) * a (.virt 10289) := by
  have c46614 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46615 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46616 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_16
  simp only [← c46614, ← c46615, ← c46616] at e_745_16
  have hr := e_745_16
  linear_combination hr

theorem publicBatchWrapper86_f11164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 71) = a (.wire 53 31) * a (.virt 10290) := by
  have c46617 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46618 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46619 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_17
  simp only [← c46617, ← c46618, ← c46619] at e_745_17
  have hr := e_745_17
  linear_combination hr

theorem publicBatchWrapper86_f11165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 75) = a (.wire 53 31) * a (.virt 10291) := by
  have c46620 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46621 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46622 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_745_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_18
  simp only [← c46620, ← c46621, ← c46622] at e_745_18
  have hr := e_745_18
  linear_combination hr

theorem publicBatchWrapper86_f11166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 745 79) = a (.wire 53 31) * a (.virt 10292) := by
  have c46623 := (publicBatchWrapper86_copies1456 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46624 := (publicBatchWrapper86_copies1457 a h).1
  have c46625 := (publicBatchWrapper86_copies1457 a h).2.1
  have e_745_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row745 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_745_19
  simp only [← c46623, ← c46624, ← c46625] at e_745_19
  have hr := e_745_19
  linear_combination hr

theorem publicBatchWrapper86_f11167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 3) = a (.wire 53 31) * a (.virt 10293) := by
  have c46626 := (publicBatchWrapper86_copies1457 a h).2.2.1
  have c46627 := (publicBatchWrapper86_copies1457 a h).2.2.2.1
  have c46628 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.1
  have e_746_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_0
  simp only [← c46626, ← c46627, ← c46628] at e_746_0
  have hr := e_746_0
  linear_combination hr

theorem publicBatchWrapper86_f11168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 7) = a (.wire 53 31) * a (.virt 10294) := by
  have c46629 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.1
  have c46630 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.1
  have c46631 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.1
  have e_746_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_1
  simp only [← c46629, ← c46630, ← c46631] at e_746_1
  have hr := e_746_1
  linear_combination hr

theorem publicBatchWrapper86_f11169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 11) = a (.wire 53 31) * a (.virt 10295) := by
  have c46632 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.1
  have c46633 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.1
  have c46634 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_746_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_2
  simp only [← c46632, ← c46633, ← c46634] at e_746_2
  have hr := e_746_2
  linear_combination hr

theorem publicBatchWrapper86_f11170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 15) = a (.wire 53 31) * a (.virt 10296) := by
  have c46635 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46636 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46637 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_3
  simp only [← c46635, ← c46636, ← c46637] at e_746_3
  have hr := e_746_3
  linear_combination hr

theorem publicBatchWrapper86_f11171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 19) = a (.wire 53 31) * a (.virt 10297) := by
  have c46638 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46639 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46640 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_4
  simp only [← c46638, ← c46639, ← c46640] at e_746_4
  have hr := e_746_4
  linear_combination hr

theorem publicBatchWrapper86_f11172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 23) = a (.wire 53 31) * a (.virt 10298) := by
  have c46641 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46642 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46643 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_5
  simp only [← c46641, ← c46642, ← c46643] at e_746_5
  have hr := e_746_5
  linear_combination hr

theorem publicBatchWrapper86_f11173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 27) = a (.wire 53 31) * a (.virt 10299) := by
  have c46644 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46645 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46646 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_6
  simp only [← c46644, ← c46645, ← c46646] at e_746_6
  have hr := e_746_6
  linear_combination hr

theorem publicBatchWrapper86_f11174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 31) = a (.wire 53 31) * a (.virt 10300) := by
  have c46647 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46648 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46649 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_7
  simp only [← c46647, ← c46648, ← c46649] at e_746_7
  have hr := e_746_7
  linear_combination hr

theorem publicBatchWrapper86_f11175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 35) = a (.wire 53 31) * a (.virt 10301) := by
  have c46650 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46651 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46652 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_8
  simp only [← c46650, ← c46651, ← c46652] at e_746_8
  have hr := e_746_8
  linear_combination hr

theorem publicBatchWrapper86_f11176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 39) = a (.wire 53 31) * a (.virt 10302) := by
  have c46653 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46654 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46655 := (publicBatchWrapper86_copies1457 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_746_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_9
  simp only [← c46653, ← c46654, ← c46655] at e_746_9
  have hr := e_746_9
  linear_combination hr

theorem publicBatchWrapper86_f11177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 43) = a (.wire 53 31) * a (.virt 10303) := by
  have c46656 := (publicBatchWrapper86_copies1458 a h).1
  have c46657 := (publicBatchWrapper86_copies1458 a h).2.1
  have c46658 := (publicBatchWrapper86_copies1458 a h).2.2.1
  have e_746_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_10
  simp only [← c46656, ← c46657, ← c46658] at e_746_10
  have hr := e_746_10
  linear_combination hr

theorem publicBatchWrapper86_f11178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 47) = a (.wire 53 31) * a (.virt 10304) := by
  have c46659 := (publicBatchWrapper86_copies1458 a h).2.2.2.1
  have c46660 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.1
  have c46661 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.1
  have e_746_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_11
  simp only [← c46659, ← c46660, ← c46661] at e_746_11
  have hr := e_746_11
  linear_combination hr

theorem publicBatchWrapper86_f11179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 51) = a (.wire 53 31) * a (.virt 10305) := by
  have c46662 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.1
  have c46663 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.1
  have c46664 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.1
  have e_746_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_12
  simp only [← c46662, ← c46663, ← c46664] at e_746_12
  have hr := e_746_12
  linear_combination hr

theorem publicBatchWrapper86_f11180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 55) = a (.wire 53 31) * a (.virt 10306) := by
  have c46665 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.1
  have c46666 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46667 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_13
  simp only [← c46665, ← c46666, ← c46667] at e_746_13
  have hr := e_746_13
  linear_combination hr

theorem publicBatchWrapper86_f11181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 59) = a (.wire 53 31) * a (.virt 10307) := by
  have c46668 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46669 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46670 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_14
  simp only [← c46668, ← c46669, ← c46670] at e_746_14
  have hr := e_746_14
  linear_combination hr

theorem publicBatchWrapper86_f11182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 63) = a (.wire 53 31) * a (.virt 10308) := by
  have c46671 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46672 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46673 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_15
  simp only [← c46671, ← c46672, ← c46673] at e_746_15
  have hr := e_746_15
  linear_combination hr

theorem publicBatchWrapper86_f11183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 67) = a (.wire 53 31) * a (.virt 10309) := by
  have c46674 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46675 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46676 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_16
  simp only [← c46674, ← c46675, ← c46676] at e_746_16
  have hr := e_746_16
  linear_combination hr

theorem publicBatchWrapper86_f11184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 71) = a (.wire 53 31) * a (.virt 10310) := by
  have c46677 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46678 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46679 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_17
  simp only [← c46677, ← c46678, ← c46679] at e_746_17
  have hr := e_746_17
  linear_combination hr

theorem publicBatchWrapper86_f11185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 75) = a (.wire 53 31) * a (.virt 10311) := by
  have c46680 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46681 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46682 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_18
  simp only [← c46680, ← c46681, ← c46682] at e_746_18
  have hr := e_746_18
  linear_combination hr

theorem publicBatchWrapper86_f11186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 746 79) = a (.wire 53 31) * a (.virt 10312) := by
  have c46683 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46684 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46685 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_746_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row746 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_746_19
  simp only [← c46683, ← c46684, ← c46685] at e_746_19
  have hr := e_746_19
  linear_combination hr

theorem publicBatchWrapper86_f11187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 3) = a (.wire 53 31) * a (.virt 10313) := by
  have c46686 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46687 := (publicBatchWrapper86_copies1458 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46688 := (publicBatchWrapper86_copies1459 a h).1
  have e_747_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_0
  simp only [← c46686, ← c46687, ← c46688] at e_747_0
  have hr := e_747_0
  linear_combination hr

theorem publicBatchWrapper86_f11188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 7) = a (.wire 53 31) * a (.virt 10314) := by
  have c46689 := (publicBatchWrapper86_copies1459 a h).2.1
  have c46690 := (publicBatchWrapper86_copies1459 a h).2.2.1
  have c46691 := (publicBatchWrapper86_copies1459 a h).2.2.2.1
  have e_747_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_1
  simp only [← c46689, ← c46690, ← c46691] at e_747_1
  have hr := e_747_1
  linear_combination hr

theorem publicBatchWrapper86_f11189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 11) = a (.wire 53 31) * a (.virt 10315) := by
  have c46692 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.1
  have c46693 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.1
  have c46694 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.1
  have e_747_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_2
  simp only [← c46692, ← c46693, ← c46694] at e_747_2
  have hr := e_747_2
  linear_combination hr

theorem publicBatchWrapper86_f11190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 15) = a (.wire 53 31) * a (.virt 10316) := by
  have c46695 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.1
  have c46696 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.1
  have c46697 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.1
  have e_747_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_3
  simp only [← c46695, ← c46696, ← c46697] at e_747_3
  have hr := e_747_3
  linear_combination hr

theorem publicBatchWrapper86_f11191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 19) = a (.wire 53 31) * a (.virt 10317) := by
  have c46698 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46699 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46700 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_4
  simp only [← c46698, ← c46699, ← c46700] at e_747_4
  have hr := e_747_4
  linear_combination hr

theorem publicBatchWrapper86_f11192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 23) = a (.wire 53 31) * a (.virt 10318) := by
  have c46701 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46702 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46703 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_5
  simp only [← c46701, ← c46702, ← c46703] at e_747_5
  have hr := e_747_5
  linear_combination hr

theorem publicBatchWrapper86_f11193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 27) = a (.wire 53 31) * a (.virt 10319) := by
  have c46704 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46705 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46706 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_6
  simp only [← c46704, ← c46705, ← c46706] at e_747_6
  have hr := e_747_6
  linear_combination hr

theorem publicBatchWrapper86_f11194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 31) = a (.wire 53 31) * a (.virt 10320) := by
  have c46707 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46708 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46709 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_7
  simp only [← c46707, ← c46708, ← c46709] at e_747_7
  have hr := e_747_7
  linear_combination hr

theorem publicBatchWrapper86_f11195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 35) = a (.wire 53 31) * a (.virt 10321) := by
  have c46710 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46711 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46712 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_8
  simp only [← c46710, ← c46711, ← c46712] at e_747_8
  have hr := e_747_8
  linear_combination hr

theorem publicBatchWrapper86_f11196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 39) = a (.wire 53 31) * a (.virt 10322) := by
  have c46713 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46714 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46715 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_9
  simp only [← c46713, ← c46714, ← c46715] at e_747_9
  have hr := e_747_9
  linear_combination hr

theorem publicBatchWrapper86_f11197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 43) = a (.wire 53 31) * a (.virt 10323) := by
  have c46716 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46717 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46718 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_10
  simp only [← c46716, ← c46717, ← c46718] at e_747_10
  have hr := e_747_10
  linear_combination hr

theorem publicBatchWrapper86_f11198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 47) = a (.wire 53 31) * a (.virt 10324) := by
  have c46719 := (publicBatchWrapper86_copies1459 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46720 := (publicBatchWrapper86_copies1460 a h).1
  have c46721 := (publicBatchWrapper86_copies1460 a h).2.1
  have e_747_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_11
  simp only [← c46719, ← c46720, ← c46721] at e_747_11
  have hr := e_747_11
  linear_combination hr

theorem publicBatchWrapper86_f11199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 51) = a (.wire 53 31) * a (.virt 10325) := by
  have c46722 := (publicBatchWrapper86_copies1460 a h).2.2.1
  have c46723 := (publicBatchWrapper86_copies1460 a h).2.2.2.1
  have c46724 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.1
  have e_747_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_12
  simp only [← c46722, ← c46723, ← c46724] at e_747_12
  have hr := e_747_12
  linear_combination hr

theorem publicBatchWrapper86_f11200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 55) = a (.wire 53 31) * a (.virt 10326) := by
  have c46725 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.1
  have c46726 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.1
  have c46727 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.1
  have e_747_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_13
  simp only [← c46725, ← c46726, ← c46727] at e_747_13
  have hr := e_747_13
  linear_combination hr

theorem publicBatchWrapper86_f11201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 59) = a (.wire 53 31) * a (.virt 10327) := by
  have c46728 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.1
  have c46729 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.1
  have c46730 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_747_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_14
  simp only [← c46728, ← c46729, ← c46730] at e_747_14
  have hr := e_747_14
  linear_combination hr

theorem publicBatchWrapper86_f11202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 63) = a (.wire 53 31) * a (.virt 10328) := by
  have c46731 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46732 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46733 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_15
  simp only [← c46731, ← c46732, ← c46733] at e_747_15
  have hr := e_747_15
  linear_combination hr

theorem publicBatchWrapper86_f11203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 67) = a (.wire 53 31) * a (.virt 10329) := by
  have c46734 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46735 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46736 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_16
  simp only [← c46734, ← c46735, ← c46736] at e_747_16
  have hr := e_747_16
  linear_combination hr

theorem publicBatchWrapper86_f11204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 71) = a (.wire 53 31) * a (.virt 10330) := by
  have c46737 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46738 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46739 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_17
  simp only [← c46737, ← c46738, ← c46739] at e_747_17
  have hr := e_747_17
  linear_combination hr

theorem publicBatchWrapper86_f11205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 75) = a (.wire 53 31) * a (.virt 10331) := by
  have c46740 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46741 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46742 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_18
  simp only [← c46740, ← c46741, ← c46742] at e_747_18
  have hr := e_747_18
  linear_combination hr

theorem publicBatchWrapper86_f11206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 747 79) = a (.wire 53 31) * a (.virt 10332) := by
  have c46743 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46744 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46745 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_747_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row747 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_747_19
  simp only [← c46743, ← c46744, ← c46745] at e_747_19
  have hr := e_747_19
  linear_combination hr

theorem publicBatchWrapper86_f11207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 3) = a (.wire 53 31) * a (.virt 10333) := by
  have c46746 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46747 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46748 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_0
  simp only [← c46746, ← c46747, ← c46748] at e_748_0
  have hr := e_748_0
  linear_combination hr

theorem publicBatchWrapper86_f11208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 7) = a (.wire 53 31) * a (.virt 10334) := by
  have c46749 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46750 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46751 := (publicBatchWrapper86_copies1460 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_748_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_1
  simp only [← c46749, ← c46750, ← c46751] at e_748_1
  have hr := e_748_1
  linear_combination hr

theorem publicBatchWrapper86_f11209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 11) = a (.wire 53 31) * a (.virt 10335) := by
  have c46752 := (publicBatchWrapper86_copies1461 a h).1
  have c46753 := (publicBatchWrapper86_copies1461 a h).2.1
  have c46754 := (publicBatchWrapper86_copies1461 a h).2.2.1
  have e_748_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_2
  simp only [← c46752, ← c46753, ← c46754] at e_748_2
  have hr := e_748_2
  linear_combination hr

theorem publicBatchWrapper86_f11210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 15) = a (.wire 53 31) * a (.virt 10336) := by
  have c46755 := (publicBatchWrapper86_copies1461 a h).2.2.2.1
  have c46756 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.1
  have c46757 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.1
  have e_748_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_3
  simp only [← c46755, ← c46756, ← c46757] at e_748_3
  have hr := e_748_3
  linear_combination hr

theorem publicBatchWrapper86_f11211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 19) = a (.wire 53 31) * a (.virt 10337) := by
  have c46758 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.1
  have c46759 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.1
  have c46760 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.1
  have e_748_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_4
  simp only [← c46758, ← c46759, ← c46760] at e_748_4
  have hr := e_748_4
  linear_combination hr

theorem publicBatchWrapper86_f11212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 23) = a (.wire 53 31) * a (.virt 10338) := by
  have c46761 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.1
  have c46762 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46763 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_5
  simp only [← c46761, ← c46762, ← c46763] at e_748_5
  have hr := e_748_5
  linear_combination hr

theorem publicBatchWrapper86_f11213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 27) = a (.wire 53 31) * a (.virt 10339) := by
  have c46764 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46765 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46766 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_6
  simp only [← c46764, ← c46765, ← c46766] at e_748_6
  have hr := e_748_6
  linear_combination hr

theorem publicBatchWrapper86_f11214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 31) = a (.wire 53 31) * a (.virt 10340) := by
  have c46767 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46768 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46769 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_7
  simp only [← c46767, ← c46768, ← c46769] at e_748_7
  have hr := e_748_7
  linear_combination hr

theorem publicBatchWrapper86_f11215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 35) = a (.wire 53 31) * a (.virt 10341) := by
  have c46770 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46771 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46772 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_8
  simp only [← c46770, ← c46771, ← c46772] at e_748_8
  have hr := e_748_8
  linear_combination hr

theorem publicBatchWrapper86_f11216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 39) = a (.wire 53 31) * a (.virt 10342) := by
  have c46773 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46774 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46775 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_9
  simp only [← c46773, ← c46774, ← c46775] at e_748_9
  have hr := e_748_9
  linear_combination hr

theorem publicBatchWrapper86_f11217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 43) = a (.wire 53 31) * a (.virt 10343) := by
  have c46776 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46777 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46778 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_10
  simp only [← c46776, ← c46777, ← c46778] at e_748_10
  have hr := e_748_10
  linear_combination hr

theorem publicBatchWrapper86_f11218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 47) = a (.wire 53 31) * a (.virt 10344) := by
  have c46779 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46780 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46781 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_11
  simp only [← c46779, ← c46780, ← c46781] at e_748_11
  have hr := e_748_11
  linear_combination hr

theorem publicBatchWrapper86_f11219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 51) = a (.wire 53 31) * a (.virt 10345) := by
  have c46782 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46783 := (publicBatchWrapper86_copies1461 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46784 := (publicBatchWrapper86_copies1462 a h).1
  have e_748_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_12
  simp only [← c46782, ← c46783, ← c46784] at e_748_12
  have hr := e_748_12
  linear_combination hr

theorem publicBatchWrapper86_f11220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 55) = a (.wire 53 31) * a (.virt 10346) := by
  have c46785 := (publicBatchWrapper86_copies1462 a h).2.1
  have c46786 := (publicBatchWrapper86_copies1462 a h).2.2.1
  have c46787 := (publicBatchWrapper86_copies1462 a h).2.2.2.1
  have e_748_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_13
  simp only [← c46785, ← c46786, ← c46787] at e_748_13
  have hr := e_748_13
  linear_combination hr

theorem publicBatchWrapper86_f11221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 59) = a (.wire 53 31) * a (.virt 10347) := by
  have c46788 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.1
  have c46789 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.1
  have c46790 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.1
  have e_748_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_14
  simp only [← c46788, ← c46789, ← c46790] at e_748_14
  have hr := e_748_14
  linear_combination hr

theorem publicBatchWrapper86_f11222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 63) = a (.wire 53 31) * a (.virt 10348) := by
  have c46791 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.1
  have c46792 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.1
  have c46793 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.1
  have e_748_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_15
  simp only [← c46791, ← c46792, ← c46793] at e_748_15
  have hr := e_748_15
  linear_combination hr

theorem publicBatchWrapper86_f11223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 67) = a (.wire 53 31) * a (.virt 10349) := by
  have c46794 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46795 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46796 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_16
  simp only [← c46794, ← c46795, ← c46796] at e_748_16
  have hr := e_748_16
  linear_combination hr

theorem publicBatchWrapper86_f11224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 71) = a (.wire 53 31) * a (.virt 10350) := by
  have c46797 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46798 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46799 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_17
  simp only [← c46797, ← c46798, ← c46799] at e_748_17
  have hr := e_748_17
  linear_combination hr

theorem publicBatchWrapper86_f11225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 75) = a (.wire 53 31) * a (.virt 10351) := by
  have c46800 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46801 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46802 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_18
  simp only [← c46800, ← c46801, ← c46802] at e_748_18
  have hr := e_748_18
  linear_combination hr

theorem publicBatchWrapper86_f11226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 748 79) = a (.wire 53 31) * a (.virt 10352) := by
  have c46803 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46804 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46805 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_748_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row748 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_748_19
  simp only [← c46803, ← c46804, ← c46805] at e_748_19
  have hr := e_748_19
  linear_combination hr

theorem publicBatchWrapper86_f11227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 3) = a (.wire 53 31) * a (.virt 10353) := by
  have c46806 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46807 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46808 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_0
  simp only [← c46806, ← c46807, ← c46808] at e_749_0
  have hr := e_749_0
  linear_combination hr

theorem publicBatchWrapper86_f11228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 7) = a (.wire 53 31) * a (.virt 10354) := by
  have c46809 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46810 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46811 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_1
  simp only [← c46809, ← c46810, ← c46811] at e_749_1
  have hr := e_749_1
  linear_combination hr

theorem publicBatchWrapper86_f11229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 11) = a (.wire 53 31) * a (.virt 10355) := by
  have c46812 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46813 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46814 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_2
  simp only [← c46812, ← c46813, ← c46814] at e_749_2
  have hr := e_749_2
  linear_combination hr

theorem publicBatchWrapper86_f11230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 15) = a (.wire 53 31) * a (.virt 10356) := by
  have c46815 := (publicBatchWrapper86_copies1462 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46816 := (publicBatchWrapper86_copies1463 a h).1
  have c46817 := (publicBatchWrapper86_copies1463 a h).2.1
  have e_749_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_3
  simp only [← c46815, ← c46816, ← c46817] at e_749_3
  have hr := e_749_3
  linear_combination hr

theorem publicBatchWrapper86_f11231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 19) = a (.wire 53 31) * a (.virt 10357) := by
  have c46818 := (publicBatchWrapper86_copies1463 a h).2.2.1
  have c46819 := (publicBatchWrapper86_copies1463 a h).2.2.2.1
  have c46820 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.1
  have e_749_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_4
  simp only [← c46818, ← c46819, ← c46820] at e_749_4
  have hr := e_749_4
  linear_combination hr

theorem publicBatchWrapper86_f11232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 23) = a (.wire 53 31) * a (.virt 10358) := by
  have c46821 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.1
  have c46822 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.1
  have c46823 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.1
  have e_749_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_5
  simp only [← c46821, ← c46822, ← c46823] at e_749_5
  have hr := e_749_5
  linear_combination hr

theorem publicBatchWrapper86_f11233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 27) = a (.wire 53 31) * a (.virt 10359) := by
  have c46824 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.1
  have c46825 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.1
  have c46826 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_749_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_6
  simp only [← c46824, ← c46825, ← c46826] at e_749_6
  have hr := e_749_6
  linear_combination hr

theorem publicBatchWrapper86_f11234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 31) = a (.wire 53 31) * a (.virt 10360) := by
  have c46827 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46828 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46829 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_7
  simp only [← c46827, ← c46828, ← c46829] at e_749_7
  have hr := e_749_7
  linear_combination hr

theorem publicBatchWrapper86_f11235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 35) = a (.wire 53 31) * a (.virt 10361) := by
  have c46830 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46831 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46832 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_8
  simp only [← c46830, ← c46831, ← c46832] at e_749_8
  have hr := e_749_8
  linear_combination hr

theorem publicBatchWrapper86_f11236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 39) = a (.wire 53 31) * a (.virt 10362) := by
  have c46833 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46834 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46835 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_9
  simp only [← c46833, ← c46834, ← c46835] at e_749_9
  have hr := e_749_9
  linear_combination hr

theorem publicBatchWrapper86_f11237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 43) = a (.wire 53 31) * a (.virt 10363) := by
  have c46836 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46837 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46838 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_10
  simp only [← c46836, ← c46837, ← c46838] at e_749_10
  have hr := e_749_10
  linear_combination hr

theorem publicBatchWrapper86_f11238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 47) = a (.wire 53 31) * a (.virt 10364) := by
  have c46839 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46840 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46841 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_11
  simp only [← c46839, ← c46840, ← c46841] at e_749_11
  have hr := e_749_11
  linear_combination hr

theorem publicBatchWrapper86_f11239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 51) = a (.wire 53 31) * a (.virt 10365) := by
  have c46842 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46843 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46844 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_12
  simp only [← c46842, ← c46843, ← c46844] at e_749_12
  have hr := e_749_12
  linear_combination hr

theorem publicBatchWrapper86_f11240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 55) = a (.wire 53 31) * a (.virt 10366) := by
  have c46845 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46846 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46847 := (publicBatchWrapper86_copies1463 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_749_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_13
  simp only [← c46845, ← c46846, ← c46847] at e_749_13
  have hr := e_749_13
  linear_combination hr

theorem publicBatchWrapper86_f11241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 59) = a (.wire 53 31) * a (.virt 10367) := by
  have c46848 := (publicBatchWrapper86_copies1464 a h).1
  have c46849 := (publicBatchWrapper86_copies1464 a h).2.1
  have c46850 := (publicBatchWrapper86_copies1464 a h).2.2.1
  have e_749_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_14
  simp only [← c46848, ← c46849, ← c46850] at e_749_14
  have hr := e_749_14
  linear_combination hr

theorem publicBatchWrapper86_f11242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 63) = a (.wire 53 31) * a (.virt 10368) := by
  have c46851 := (publicBatchWrapper86_copies1464 a h).2.2.2.1
  have c46852 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.1
  have c46853 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.1
  have e_749_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_15
  simp only [← c46851, ← c46852, ← c46853] at e_749_15
  have hr := e_749_15
  linear_combination hr

theorem publicBatchWrapper86_f11243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 67) = a (.wire 53 31) * a (.virt 10369) := by
  have c46854 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.1
  have c46855 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.1
  have c46856 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.1
  have e_749_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_16
  simp only [← c46854, ← c46855, ← c46856] at e_749_16
  have hr := e_749_16
  linear_combination hr

theorem publicBatchWrapper86_f11244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 71) = a (.wire 53 67) * a (.virt 10410) := by
  have c46857 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.1
  have c46858 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46859 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_17
  simp only [← c46857, ← c46858, ← c46859] at e_749_17
  have hr := e_749_17
  linear_combination hr

theorem publicBatchWrapper86_f11245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 75) = a (.wire 53 67) * a (.virt 10411) := by
  have c46860 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46861 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46862 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_18
  simp only [← c46860, ← c46861, ← c46862] at e_749_18
  have hr := e_749_18
  linear_combination hr

theorem publicBatchWrapper86_f11246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 749 79) = a (.wire 53 67) * a (.virt 10412) := by
  have c46863 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46864 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46865 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_749_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row749 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_749_19
  simp only [← c46863, ← c46864, ← c46865] at e_749_19
  have hr := e_749_19
  linear_combination hr

theorem publicBatchWrapper86_f11247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 3) = a (.wire 53 67) * a (.virt 10413) := by
  have c46866 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46867 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46868 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_0
  simp only [← c46866, ← c46867, ← c46868] at e_750_0
  have hr := e_750_0
  linear_combination hr

theorem publicBatchWrapper86_f11248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 7) = a (.wire 53 67) * a (.virt 10414) := by
  have c46869 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46870 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46871 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_1
  simp only [← c46869, ← c46870, ← c46871] at e_750_1
  have hr := e_750_1
  linear_combination hr

theorem publicBatchWrapper86_f11249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 11) = a (.wire 53 67) * a (.virt 10415) := by
  have c46872 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46873 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46874 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_2
  simp only [← c46872, ← c46873, ← c46874] at e_750_2
  have hr := e_750_2
  linear_combination hr

theorem publicBatchWrapper86_f11250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 15) = a (.wire 53 67) * a (.virt 10416) := by
  have c46875 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46876 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46877 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_3
  simp only [← c46875, ← c46876, ← c46877] at e_750_3
  have hr := e_750_3
  linear_combination hr

theorem publicBatchWrapper86_f11251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 19) = a (.wire 53 67) * a (.virt 10417) := by
  have c46878 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46879 := (publicBatchWrapper86_copies1464 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46880 := (publicBatchWrapper86_copies1465 a h).1
  have e_750_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_4
  simp only [← c46878, ← c46879, ← c46880] at e_750_4
  have hr := e_750_4
  linear_combination hr

theorem publicBatchWrapper86_f11252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 23) = a (.wire 53 67) * a (.virt 10418) := by
  have c46881 := (publicBatchWrapper86_copies1465 a h).2.1
  have c46882 := (publicBatchWrapper86_copies1465 a h).2.2.1
  have c46883 := (publicBatchWrapper86_copies1465 a h).2.2.2.1
  have e_750_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_5
  simp only [← c46881, ← c46882, ← c46883] at e_750_5
  have hr := e_750_5
  linear_combination hr

theorem publicBatchWrapper86_f11253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 27) = a (.wire 53 67) * a (.virt 10419) := by
  have c46884 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.1
  have c46885 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.1
  have c46886 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.1
  have e_750_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_6
  simp only [← c46884, ← c46885, ← c46886] at e_750_6
  have hr := e_750_6
  linear_combination hr

theorem publicBatchWrapper86_f11254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 31) = a (.wire 53 67) * a (.virt 10420) := by
  have c46887 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.1
  have c46888 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.1
  have c46889 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.1
  have e_750_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_7
  simp only [← c46887, ← c46888, ← c46889] at e_750_7
  have hr := e_750_7
  linear_combination hr

theorem publicBatchWrapper86_f11255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 35) = a (.wire 53 67) * a (.virt 10421) := by
  have c46890 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46891 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46892 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_8
  simp only [← c46890, ← c46891, ← c46892] at e_750_8
  have hr := e_750_8
  linear_combination hr

theorem publicBatchWrapper86_f11256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 39) = a (.wire 53 67) * a (.virt 10422) := by
  have c46893 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46894 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46895 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_9
  simp only [← c46893, ← c46894, ← c46895] at e_750_9
  have hr := e_750_9
  linear_combination hr

theorem publicBatchWrapper86_f11257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 43) = a (.wire 53 67) * a (.virt 10423) := by
  have c46896 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46897 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46898 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_10
  simp only [← c46896, ← c46897, ← c46898] at e_750_10
  have hr := e_750_10
  linear_combination hr

theorem publicBatchWrapper86_f11258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 47) = a (.wire 53 67) * a (.virt 10424) := by
  have c46899 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46900 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46901 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_11
  simp only [← c46899, ← c46900, ← c46901] at e_750_11
  have hr := e_750_11
  linear_combination hr

theorem publicBatchWrapper86_f11259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 51) = a (.wire 53 67) * a (.virt 10425) := by
  have c46902 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46903 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46904 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_12
  simp only [← c46902, ← c46903, ← c46904] at e_750_12
  have hr := e_750_12
  linear_combination hr

theorem publicBatchWrapper86_f11260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 55) = a (.wire 53 67) * a (.virt 10426) := by
  have c46905 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46906 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46907 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_13
  simp only [← c46905, ← c46906, ← c46907] at e_750_13
  have hr := e_750_13
  linear_combination hr

theorem publicBatchWrapper86_f11261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 59) = a (.wire 53 67) * a (.virt 10427) := by
  have c46908 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46909 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46910 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_14
  simp only [← c46908, ← c46909, ← c46910] at e_750_14
  have hr := e_750_14
  linear_combination hr

theorem publicBatchWrapper86_f11262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 63) = a (.wire 53 67) * a (.virt 10428) := by
  have c46911 := (publicBatchWrapper86_copies1465 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46912 := (publicBatchWrapper86_copies1466 a h).1
  have c46913 := (publicBatchWrapper86_copies1466 a h).2.1
  have e_750_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_15
  simp only [← c46911, ← c46912, ← c46913] at e_750_15
  have hr := e_750_15
  linear_combination hr

theorem publicBatchWrapper86_f11263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 67) = a (.wire 53 67) * a (.virt 10429) := by
  have c46914 := (publicBatchWrapper86_copies1466 a h).2.2.1
  have c46915 := (publicBatchWrapper86_copies1466 a h).2.2.2.1
  have c46916 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.1
  have e_750_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_16
  simp only [← c46914, ← c46915, ← c46916] at e_750_16
  have hr := e_750_16
  linear_combination hr

theorem publicBatchWrapper86_f11264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 71) = a (.wire 53 67) * a (.virt 10430) := by
  have c46917 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.1
  have c46918 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.1
  have c46919 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.1
  have e_750_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_17
  simp only [← c46917, ← c46918, ← c46919] at e_750_17
  have hr := e_750_17
  linear_combination hr

theorem publicBatchWrapper86_f11265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 75) = a (.wire 53 67) * a (.virt 10431) := by
  have c46920 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.1
  have c46921 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.1
  have c46922 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_750_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_18
  simp only [← c46920, ← c46921, ← c46922] at e_750_18
  have hr := e_750_18
  linear_combination hr

theorem publicBatchWrapper86_f11266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 750 79) = a (.wire 53 67) * a (.virt 10432) := by
  have c46923 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46924 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46925 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_750_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row750 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_750_19
  simp only [← c46923, ← c46924, ← c46925] at e_750_19
  have hr := e_750_19
  linear_combination hr

theorem publicBatchWrapper86_f11267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 3) = a (.wire 53 67) * a (.virt 10433) := by
  have c46926 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46927 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46928 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_0
  simp only [← c46926, ← c46927, ← c46928] at e_751_0
  have hr := e_751_0
  linear_combination hr

theorem publicBatchWrapper86_f11268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 7) = a (.wire 53 67) * a (.virt 10434) := by
  have c46929 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46930 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46931 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_1
  simp only [← c46929, ← c46930, ← c46931] at e_751_1
  have hr := e_751_1
  linear_combination hr

theorem publicBatchWrapper86_f11269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 11) = a (.wire 53 67) * a (.virt 10435) := by
  have c46932 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46933 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46934 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_2
  simp only [← c46932, ← c46933, ← c46934] at e_751_2
  have hr := e_751_2
  linear_combination hr

theorem publicBatchWrapper86_f11270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 15) = a (.wire 53 67) * a (.virt 10436) := by
  have c46935 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46936 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46937 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_3
  simp only [← c46935, ← c46936, ← c46937] at e_751_3
  have hr := e_751_3
  linear_combination hr

theorem publicBatchWrapper86_f11271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 19) = a (.wire 53 67) * a (.virt 10437) := by
  have c46938 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46939 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46940 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_4
  simp only [← c46938, ← c46939, ← c46940] at e_751_4
  have hr := e_751_4
  linear_combination hr

theorem publicBatchWrapper86_f11272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 23) = a (.wire 53 67) * a (.virt 10438) := by
  have c46941 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46942 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46943 := (publicBatchWrapper86_copies1466 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_751_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_5
  simp only [← c46941, ← c46942, ← c46943] at e_751_5
  have hr := e_751_5
  linear_combination hr

theorem publicBatchWrapper86_f11273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 27) = a (.wire 53 67) * a (.virt 10439) := by
  have c46944 := (publicBatchWrapper86_copies1467 a h).1
  have c46945 := (publicBatchWrapper86_copies1467 a h).2.1
  have c46946 := (publicBatchWrapper86_copies1467 a h).2.2.1
  have e_751_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_6
  simp only [← c46944, ← c46945, ← c46946] at e_751_6
  have hr := e_751_6
  linear_combination hr

theorem publicBatchWrapper86_f11274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 31) = a (.wire 53 67) * a (.virt 10440) := by
  have c46947 := (publicBatchWrapper86_copies1467 a h).2.2.2.1
  have c46948 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.1
  have c46949 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.1
  have e_751_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_7
  simp only [← c46947, ← c46948, ← c46949] at e_751_7
  have hr := e_751_7
  linear_combination hr

theorem publicBatchWrapper86_f11275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 35) = a (.wire 53 67) * a (.virt 10441) := by
  have c46950 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.1
  have c46951 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.1
  have c46952 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.1
  have e_751_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_8
  simp only [← c46950, ← c46951, ← c46952] at e_751_8
  have hr := e_751_8
  linear_combination hr

theorem publicBatchWrapper86_f11276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 39) = a (.wire 53 67) * a (.virt 10442) := by
  have c46953 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.1
  have c46954 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46955 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_9
  simp only [← c46953, ← c46954, ← c46955] at e_751_9
  have hr := e_751_9
  linear_combination hr

theorem publicBatchWrapper86_f11277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 43) = a (.wire 53 67) * a (.virt 10443) := by
  have c46956 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46957 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46958 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_10
  simp only [← c46956, ← c46957, ← c46958] at e_751_10
  have hr := e_751_10
  linear_combination hr

theorem publicBatchWrapper86_f11278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 47) = a (.wire 53 67) * a (.virt 10444) := by
  have c46959 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46960 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46961 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_11
  simp only [← c46959, ← c46960, ← c46961] at e_751_11
  have hr := e_751_11
  linear_combination hr

theorem publicBatchWrapper86_f11279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 51) = a (.wire 53 67) * a (.virt 10445) := by
  have c46962 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46963 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46964 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_12
  simp only [← c46962, ← c46963, ← c46964] at e_751_12
  have hr := e_751_12
  linear_combination hr

theorem publicBatchWrapper86_f11280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 55) = a (.wire 53 67) * a (.virt 10446) := by
  have c46965 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46966 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46967 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_13
  simp only [← c46965, ← c46966, ← c46967] at e_751_13
  have hr := e_751_13
  linear_combination hr

theorem publicBatchWrapper86_f11281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 59) = a (.wire 53 67) * a (.virt 10447) := by
  have c46968 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46969 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46970 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_14
  simp only [← c46968, ← c46969, ← c46970] at e_751_14
  have hr := e_751_14
  linear_combination hr

theorem publicBatchWrapper86_f11282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 63) = a (.wire 53 67) * a (.virt 10448) := by
  have c46971 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46972 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46973 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_751_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_15
  simp only [← c46971, ← c46972, ← c46973] at e_751_15
  have hr := e_751_15
  linear_combination hr

theorem publicBatchWrapper86_f11283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 67) = a (.wire 53 67) * a (.virt 10449) := by
  have c46974 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46975 := (publicBatchWrapper86_copies1467 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c46976 := (publicBatchWrapper86_copies1468 a h).1
  have e_751_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_16
  simp only [← c46974, ← c46975, ← c46976] at e_751_16
  have hr := e_751_16
  linear_combination hr

theorem publicBatchWrapper86_f11284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 71) = a (.wire 53 67) * a (.virt 10450) := by
  have c46977 := (publicBatchWrapper86_copies1468 a h).2.1
  have c46978 := (publicBatchWrapper86_copies1468 a h).2.2.1
  have c46979 := (publicBatchWrapper86_copies1468 a h).2.2.2.1
  have e_751_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_17
  simp only [← c46977, ← c46978, ← c46979] at e_751_17
  have hr := e_751_17
  linear_combination hr

theorem publicBatchWrapper86_f11285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 75) = a (.wire 53 67) * a (.virt 10451) := by
  have c46980 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.1
  have c46981 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.1
  have c46982 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.1
  have e_751_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_18
  simp only [← c46980, ← c46981, ← c46982] at e_751_18
  have hr := e_751_18
  linear_combination hr

theorem publicBatchWrapper86_f11286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 751 79) = a (.wire 53 67) * a (.virt 10452) := by
  have c46983 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.1
  have c46984 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.1
  have c46985 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.1
  have e_751_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row751 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_751_19
  simp only [← c46983, ← c46984, ← c46985] at e_751_19
  have hr := e_751_19
  linear_combination hr

theorem publicBatchWrapper86_f11287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 3) = a (.wire 53 67) * a (.virt 10453) := by
  have c46986 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.1
  have c46987 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c46988 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_0
  simp only [← c46986, ← c46987, ← c46988] at e_752_0
  have hr := e_752_0
  linear_combination hr

theorem publicBatchWrapper86_f11288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 7) = a (.wire 53 67) * a (.virt 10454) := by
  have c46989 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46990 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46991 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_1
  simp only [← c46989, ← c46990, ← c46991] at e_752_1
  have hr := e_752_1
  linear_combination hr

theorem publicBatchWrapper86_f11289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 11) = a (.wire 53 67) * a (.virt 10455) := by
  have c46992 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46993 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46994 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_2
  simp only [← c46992, ← c46993, ← c46994] at e_752_2
  have hr := e_752_2
  linear_combination hr

theorem publicBatchWrapper86_f11290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 15) = a (.wire 53 67) * a (.virt 10456) := by
  have c46995 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46996 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46997 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_3
  simp only [← c46995, ← c46996, ← c46997] at e_752_3
  have hr := e_752_3
  linear_combination hr

theorem publicBatchWrapper86_f11291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 19) = a (.wire 53 67) * a (.virt 10457) := by
  have c46998 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c46999 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47000 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_4
  simp only [← c46998, ← c46999, ← c47000] at e_752_4
  have hr := e_752_4
  linear_combination hr

theorem publicBatchWrapper86_f11292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 23) = a (.wire 53 67) * a (.virt 10458) := by
  have c47001 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47002 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47003 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_5
  simp only [← c47001, ← c47002, ← c47003] at e_752_5
  have hr := e_752_5
  linear_combination hr

theorem publicBatchWrapper86_f11293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 27) = a (.wire 53 67) * a (.virt 10459) := by
  have c47004 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47005 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47006 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_6
  simp only [← c47004, ← c47005, ← c47006] at e_752_6
  have hr := e_752_6
  linear_combination hr

theorem publicBatchWrapper86_f11294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 31) = a (.wire 53 67) * a (.virt 10460) := by
  have c47007 := (publicBatchWrapper86_copies1468 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47008 := (publicBatchWrapper86_copies1469 a h).1
  have c47009 := (publicBatchWrapper86_copies1469 a h).2.1
  have e_752_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_7
  simp only [← c47007, ← c47008, ← c47009] at e_752_7
  have hr := e_752_7
  linear_combination hr

theorem publicBatchWrapper86_f11295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 35) = a (.wire 53 67) * a (.virt 10461) := by
  have c47010 := (publicBatchWrapper86_copies1469 a h).2.2.1
  have c47011 := (publicBatchWrapper86_copies1469 a h).2.2.2.1
  have c47012 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.1
  have e_752_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_8
  simp only [← c47010, ← c47011, ← c47012] at e_752_8
  have hr := e_752_8
  linear_combination hr

theorem publicBatchWrapper86_f11296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 39) = a (.wire 53 67) * a (.virt 10462) := by
  have c47013 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.1
  have c47014 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.1
  have c47015 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.1
  have e_752_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_9
  simp only [← c47013, ← c47014, ← c47015] at e_752_9
  have hr := e_752_9
  linear_combination hr

theorem publicBatchWrapper86_f11297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 43) = a (.wire 53 67) * a (.virt 10463) := by
  have c47016 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.1
  have c47017 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.1
  have c47018 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_752_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_10
  simp only [← c47016, ← c47017, ← c47018] at e_752_10
  have hr := e_752_10
  linear_combination hr

theorem publicBatchWrapper86_f11298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 47) = a (.wire 53 67) * a (.virt 10464) := by
  have c47019 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47020 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47021 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_11
  simp only [← c47019, ← c47020, ← c47021] at e_752_11
  have hr := e_752_11
  linear_combination hr

theorem publicBatchWrapper86_f11299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 51) = a (.wire 53 67) * a (.virt 10465) := by
  have c47022 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47023 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47024 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_12
  simp only [← c47022, ← c47023, ← c47024] at e_752_12
  have hr := e_752_12
  linear_combination hr

theorem publicBatchWrapper86_f11300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 55) = a (.wire 53 67) * a (.virt 10466) := by
  have c47025 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47026 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47027 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_13
  simp only [← c47025, ← c47026, ← c47027] at e_752_13
  have hr := e_752_13
  linear_combination hr

theorem publicBatchWrapper86_f11301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 59) = a (.wire 53 67) * a (.virt 10467) := by
  have c47028 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47029 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47030 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_14
  simp only [← c47028, ← c47029, ← c47030] at e_752_14
  have hr := e_752_14
  linear_combination hr

theorem publicBatchWrapper86_f11302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 63) = a (.wire 53 67) * a (.virt 10468) := by
  have c47031 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47032 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47033 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_15
  simp only [← c47031, ← c47032, ← c47033] at e_752_15
  have hr := e_752_15
  linear_combination hr

theorem publicBatchWrapper86_f11303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 67) = a (.wire 53 67) * a (.virt 10469) := by
  have c47034 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47035 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47036 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_752_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_16
  simp only [← c47034, ← c47035, ← c47036] at e_752_16
  have hr := e_752_16
  linear_combination hr

theorem publicBatchWrapper86_f11304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 71) = a (.wire 53 67) * a (.virt 10470) := by
  have c47037 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47038 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47039 := (publicBatchWrapper86_copies1469 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_752_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_17
  simp only [← c47037, ← c47038, ← c47039] at e_752_17
  have hr := e_752_17
  linear_combination hr

theorem publicBatchWrapper86_f11305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 75) = a (.wire 53 67) * a (.virt 10471) := by
  have c47040 := (publicBatchWrapper86_copies1470 a h).1
  have c47041 := (publicBatchWrapper86_copies1470 a h).2.1
  have c47042 := (publicBatchWrapper86_copies1470 a h).2.2.1
  have e_752_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_18
  simp only [← c47040, ← c47041, ← c47042] at e_752_18
  have hr := e_752_18
  linear_combination hr

theorem publicBatchWrapper86_f11306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 752 79) = a (.wire 53 67) * a (.virt 10472) := by
  have c47043 := (publicBatchWrapper86_copies1470 a h).2.2.2.1
  have c47044 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.1
  have c47045 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.1
  have e_752_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row752 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_752_19
  simp only [← c47043, ← c47044, ← c47045] at e_752_19
  have hr := e_752_19
  linear_combination hr

theorem publicBatchWrapper86_f11307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 3) = a (.wire 53 67) * a (.virt 10473) := by
  have c47046 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.1
  have c47047 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.1
  have c47048 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.1
  have e_753_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_0
  simp only [← c47046, ← c47047, ← c47048] at e_753_0
  have hr := e_753_0
  linear_combination hr

theorem publicBatchWrapper86_f11308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 7) = a (.wire 53 67) * a (.virt 10474) := by
  have c47049 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.1
  have c47050 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47051 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_1
  simp only [← c47049, ← c47050, ← c47051] at e_753_1
  have hr := e_753_1
  linear_combination hr

theorem publicBatchWrapper86_f11309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 11) = a (.wire 53 67) * a (.virt 10475) := by
  have c47052 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47053 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47054 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_2
  simp only [← c47052, ← c47053, ← c47054] at e_753_2
  have hr := e_753_2
  linear_combination hr

theorem publicBatchWrapper86_f11310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 15) = a (.wire 53 67) * a (.virt 10476) := by
  have c47055 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47056 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47057 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_3
  simp only [← c47055, ← c47056, ← c47057] at e_753_3
  have hr := e_753_3
  linear_combination hr

theorem publicBatchWrapper86_f11311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 19) = a (.wire 53 67) * a (.virt 10477) := by
  have c47058 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47059 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47060 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_4
  simp only [← c47058, ← c47059, ← c47060] at e_753_4
  have hr := e_753_4
  linear_combination hr

theorem publicBatchWrapper86_f11312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 23) = a (.wire 53 67) * a (.virt 10478) := by
  have c47061 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47062 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47063 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_5
  simp only [← c47061, ← c47062, ← c47063] at e_753_5
  have hr := e_753_5
  linear_combination hr

theorem publicBatchWrapper86_f11313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 27) = a (.wire 53 67) * a (.virt 10479) := by
  have c47064 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47065 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47066 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_6
  simp only [← c47064, ← c47065, ← c47066] at e_753_6
  have hr := e_753_6
  linear_combination hr

theorem publicBatchWrapper86_f11314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 31) = a (.wire 53 67) * a (.virt 10480) := by
  have c47067 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47068 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47069 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_7
  simp only [← c47067, ← c47068, ← c47069] at e_753_7
  have hr := e_753_7
  linear_combination hr

theorem publicBatchWrapper86_f11315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 35) = a (.wire 53 67) * a (.virt 10481) := by
  have c47070 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47071 := (publicBatchWrapper86_copies1470 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47072 := (publicBatchWrapper86_copies1471 a h).1
  have e_753_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_8
  simp only [← c47070, ← c47071, ← c47072] at e_753_8
  have hr := e_753_8
  linear_combination hr

theorem publicBatchWrapper86_f11316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 39) = a (.wire 53 67) * a (.virt 10482) := by
  have c47073 := (publicBatchWrapper86_copies1471 a h).2.1
  have c47074 := (publicBatchWrapper86_copies1471 a h).2.2.1
  have c47075 := (publicBatchWrapper86_copies1471 a h).2.2.2.1
  have e_753_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_9
  simp only [← c47073, ← c47074, ← c47075] at e_753_9
  have hr := e_753_9
  linear_combination hr

theorem publicBatchWrapper86_f11317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 43) = a (.wire 53 67) * a (.virt 10483) := by
  have c47076 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.1
  have c47077 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.1
  have c47078 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.1
  have e_753_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_10
  simp only [← c47076, ← c47077, ← c47078] at e_753_10
  have hr := e_753_10
  linear_combination hr

theorem publicBatchWrapper86_f11318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 47) = a (.wire 53 67) * a (.virt 10484) := by
  have c47079 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.1
  have c47080 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.1
  have c47081 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.1
  have e_753_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_11
  simp only [← c47079, ← c47080, ← c47081] at e_753_11
  have hr := e_753_11
  linear_combination hr

theorem publicBatchWrapper86_f11319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 51) = a (.wire 53 67) * a (.virt 10485) := by
  have c47082 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47083 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47084 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_12
  simp only [← c47082, ← c47083, ← c47084] at e_753_12
  have hr := e_753_12
  linear_combination hr

theorem publicBatchWrapper86_f11320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 55) = a (.wire 53 67) * a (.virt 10486) := by
  have c47085 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47086 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47087 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_13
  simp only [← c47085, ← c47086, ← c47087] at e_753_13
  have hr := e_753_13
  linear_combination hr

theorem publicBatchWrapper86_f11321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 59) = a (.wire 53 67) * a (.virt 10487) := by
  have c47088 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47089 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47090 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_14
  simp only [← c47088, ← c47089, ← c47090] at e_753_14
  have hr := e_753_14
  linear_combination hr

theorem publicBatchWrapper86_f11322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 63) = a (.wire 53 67) * a (.virt 10488) := by
  have c47091 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47092 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47093 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_15
  simp only [← c47091, ← c47092, ← c47093] at e_753_15
  have hr := e_753_15
  linear_combination hr

theorem publicBatchWrapper86_f11323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 67) = a (.wire 53 67) * a (.virt 10489) := by
  have c47094 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47095 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47096 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_16
  simp only [← c47094, ← c47095, ← c47096] at e_753_16
  have hr := e_753_16
  linear_combination hr

theorem publicBatchWrapper86_f11324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 71) = a (.wire 53 67) * a (.virt 10490) := by
  have c47097 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47098 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47099 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_17
  simp only [← c47097, ← c47098, ← c47099] at e_753_17
  have hr := e_753_17
  linear_combination hr

theorem publicBatchWrapper86_f11325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 75) = a (.wire 53 67) * a (.virt 10491) := by
  have c47100 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47101 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47102 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_753_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_18
  simp only [← c47100, ← c47101, ← c47102] at e_753_18
  have hr := e_753_18
  linear_combination hr

theorem publicBatchWrapper86_f11326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 753 79) = a (.wire 53 67) * a (.virt 10492) := by
  have c47103 := (publicBatchWrapper86_copies1471 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47104 := (publicBatchWrapper86_copies1472 a h).1
  have c47105 := (publicBatchWrapper86_copies1472 a h).2.1
  have e_753_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row753 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_753_19
  simp only [← c47103, ← c47104, ← c47105] at e_753_19
  have hr := e_753_19
  linear_combination hr

theorem publicBatchWrapper86_f11327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 3) = a (.wire 53 67) * a (.virt 10493) := by
  have c47106 := (publicBatchWrapper86_copies1472 a h).2.2.1
  have c47107 := (publicBatchWrapper86_copies1472 a h).2.2.2.1
  have c47108 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.1
  have e_754_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_0
  simp only [← c47106, ← c47107, ← c47108] at e_754_0
  have hr := e_754_0
  linear_combination hr

theorem publicBatchWrapper86_f11328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 7) = a (.wire 53 67) * a (.virt 10494) := by
  have c47109 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.1
  have c47110 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.1
  have c47111 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.1
  have e_754_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_1
  simp only [← c47109, ← c47110, ← c47111] at e_754_1
  have hr := e_754_1
  linear_combination hr

theorem publicBatchWrapper86_f11329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 11) = a (.wire 53 67) * a (.virt 10495) := by
  have c47112 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.1
  have c47113 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.1
  have c47114 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_754_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_2
  simp only [← c47112, ← c47113, ← c47114] at e_754_2
  have hr := e_754_2
  linear_combination hr

theorem publicBatchWrapper86_f11330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 15) = a (.wire 53 67) * a (.virt 10496) := by
  have c47115 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47116 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47117 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_3
  simp only [← c47115, ← c47116, ← c47117] at e_754_3
  have hr := e_754_3
  linear_combination hr

theorem publicBatchWrapper86_f11331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 19) = a (.wire 53 67) * a (.virt 10497) := by
  have c47118 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47119 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47120 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_4
  simp only [← c47118, ← c47119, ← c47120] at e_754_4
  have hr := e_754_4
  linear_combination hr

theorem publicBatchWrapper86_f11332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 23) = a (.wire 53 67) * a (.virt 10498) := by
  have c47121 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47122 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47123 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_5
  simp only [← c47121, ← c47122, ← c47123] at e_754_5
  have hr := e_754_5
  linear_combination hr

theorem publicBatchWrapper86_f11333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 27) = a (.wire 53 67) * a (.virt 10499) := by
  have c47124 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47125 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47126 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_6
  simp only [← c47124, ← c47125, ← c47126] at e_754_6
  have hr := e_754_6
  linear_combination hr

theorem publicBatchWrapper86_f11334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 31) = a (.wire 53 67) * a (.virt 10500) := by
  have c47127 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47128 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47129 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_7
  simp only [← c47127, ← c47128, ← c47129] at e_754_7
  have hr := e_754_7
  linear_combination hr

theorem publicBatchWrapper86_f11335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 35) = a (.wire 53 67) * a (.virt 10501) := by
  have c47130 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47131 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47132 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_8
  simp only [← c47130, ← c47131, ← c47132] at e_754_8
  have hr := e_754_8
  linear_combination hr

theorem publicBatchWrapper86_f11336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 39) = a (.wire 53 67) * a (.virt 10502) := by
  have c47133 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47134 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47135 := (publicBatchWrapper86_copies1472 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_754_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_9
  simp only [← c47133, ← c47134, ← c47135] at e_754_9
  have hr := e_754_9
  linear_combination hr

theorem publicBatchWrapper86_f11337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 43) = a (.wire 53 67) * a (.virt 10503) := by
  have c47136 := (publicBatchWrapper86_copies1473 a h).1
  have c47137 := (publicBatchWrapper86_copies1473 a h).2.1
  have c47138 := (publicBatchWrapper86_copies1473 a h).2.2.1
  have e_754_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_10
  simp only [← c47136, ← c47137, ← c47138] at e_754_10
  have hr := e_754_10
  linear_combination hr

theorem publicBatchWrapper86_f11338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 47) = a (.wire 53 67) * a (.virt 10504) := by
  have c47139 := (publicBatchWrapper86_copies1473 a h).2.2.2.1
  have c47140 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.1
  have c47141 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.1
  have e_754_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_11
  simp only [← c47139, ← c47140, ← c47141] at e_754_11
  have hr := e_754_11
  linear_combination hr

theorem publicBatchWrapper86_f11339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 51) = a (.wire 53 67) * a (.virt 10505) := by
  have c47142 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.1
  have c47143 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.1
  have c47144 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.1
  have e_754_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_12
  simp only [← c47142, ← c47143, ← c47144] at e_754_12
  have hr := e_754_12
  linear_combination hr

theorem publicBatchWrapper86_f11340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 55) = a (.wire 53 67) * a (.virt 10506) := by
  have c47145 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.1
  have c47146 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47147 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_13
  simp only [← c47145, ← c47146, ← c47147] at e_754_13
  have hr := e_754_13
  linear_combination hr

theorem publicBatchWrapper86_f11341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 59) = a (.wire 53 67) * a (.virt 10507) := by
  have c47148 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47149 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47150 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_14
  simp only [← c47148, ← c47149, ← c47150] at e_754_14
  have hr := e_754_14
  linear_combination hr

theorem publicBatchWrapper86_f11342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 63) = a (.wire 53 67) * a (.virt 10508) := by
  have c47151 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47152 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47153 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_15
  simp only [← c47151, ← c47152, ← c47153] at e_754_15
  have hr := e_754_15
  linear_combination hr

theorem publicBatchWrapper86_f11343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 67) = a (.wire 53 67) * a (.virt 10509) := by
  have c47154 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47155 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47156 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_16
  simp only [← c47154, ← c47155, ← c47156] at e_754_16
  have hr := e_754_16
  linear_combination hr

theorem publicBatchWrapper86_f11344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 71) = a (.wire 53 67) * a (.virt 10510) := by
  have c47157 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47158 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47159 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_17
  simp only [← c47157, ← c47158, ← c47159] at e_754_17
  have hr := e_754_17
  linear_combination hr

theorem publicBatchWrapper86_f11345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 75) = a (.wire 53 67) * a (.virt 10511) := by
  have c47160 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47161 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47162 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_18
  simp only [← c47160, ← c47161, ← c47162] at e_754_18
  have hr := e_754_18
  linear_combination hr

theorem publicBatchWrapper86_f11346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 754 79) = a (.wire 53 67) * a (.virt 10512) := by
  have c47163 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47164 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47165 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_754_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row754 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_754_19
  simp only [← c47163, ← c47164, ← c47165] at e_754_19
  have hr := e_754_19
  linear_combination hr

theorem publicBatchWrapper86_f11347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 3) = a (.wire 53 67) * a (.virt 10513) := by
  have c47166 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47167 := (publicBatchWrapper86_copies1473 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47168 := (publicBatchWrapper86_copies1474 a h).1
  have e_755_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_0
  simp only [← c47166, ← c47167, ← c47168] at e_755_0
  have hr := e_755_0
  linear_combination hr

theorem publicBatchWrapper86_f11348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 7) = a (.wire 53 67) * a (.virt 10514) := by
  have c47169 := (publicBatchWrapper86_copies1474 a h).2.1
  have c47170 := (publicBatchWrapper86_copies1474 a h).2.2.1
  have c47171 := (publicBatchWrapper86_copies1474 a h).2.2.2.1
  have e_755_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_1
  simp only [← c47169, ← c47170, ← c47171] at e_755_1
  have hr := e_755_1
  linear_combination hr

theorem publicBatchWrapper86_f11349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 11) = a (.wire 53 67) * a (.virt 10515) := by
  have c47172 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.1
  have c47173 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.1
  have c47174 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.1
  have e_755_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_2
  simp only [← c47172, ← c47173, ← c47174] at e_755_2
  have hr := e_755_2
  linear_combination hr

theorem publicBatchWrapper86_f11350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 15) = a (.wire 53 67) * a (.virt 10516) := by
  have c47175 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.1
  have c47176 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.1
  have c47177 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.1
  have e_755_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_3
  simp only [← c47175, ← c47176, ← c47177] at e_755_3
  have hr := e_755_3
  linear_combination hr

theorem publicBatchWrapper86_f11351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 19) = a (.wire 53 67) * a (.virt 10517) := by
  have c47178 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47179 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47180 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_4
  simp only [← c47178, ← c47179, ← c47180] at e_755_4
  have hr := e_755_4
  linear_combination hr

theorem publicBatchWrapper86_f11352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 23) = a (.wire 53 67) * a (.virt 10518) := by
  have c47181 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47182 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47183 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_5
  simp only [← c47181, ← c47182, ← c47183] at e_755_5
  have hr := e_755_5
  linear_combination hr

theorem publicBatchWrapper86_f11353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 27) = a (.wire 53 67) * a (.virt 10519) := by
  have c47184 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47185 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47186 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_6
  simp only [← c47184, ← c47185, ← c47186] at e_755_6
  have hr := e_755_6
  linear_combination hr

theorem publicBatchWrapper86_f11354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 31) = a (.wire 53 67) * a (.virt 10520) := by
  have c47187 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47188 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47189 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_7
  simp only [← c47187, ← c47188, ← c47189] at e_755_7
  have hr := e_755_7
  linear_combination hr

theorem publicBatchWrapper86_f11355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 35) = a (.wire 53 67) * a (.virt 10521) := by
  have c47190 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47191 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47192 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_8
  simp only [← c47190, ← c47191, ← c47192] at e_755_8
  have hr := e_755_8
  linear_combination hr

theorem publicBatchWrapper86_f11356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 39) = a (.wire 53 67) * a (.virt 10522) := by
  have c47193 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47194 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47195 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_9
  simp only [← c47193, ← c47194, ← c47195] at e_755_9
  have hr := e_755_9
  linear_combination hr

theorem publicBatchWrapper86_f11357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 43) = a (.wire 53 67) * a (.virt 10523) := by
  have c47196 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47197 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47198 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_10
  simp only [← c47196, ← c47197, ← c47198] at e_755_10
  have hr := e_755_10
  linear_combination hr

theorem publicBatchWrapper86_f11358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 47) = a (.wire 53 67) * a (.virt 10524) := by
  have c47199 := (publicBatchWrapper86_copies1474 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47200 := (publicBatchWrapper86_copies1475 a h).1
  have c47201 := (publicBatchWrapper86_copies1475 a h).2.1
  have e_755_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_11
  simp only [← c47199, ← c47200, ← c47201] at e_755_11
  have hr := e_755_11
  linear_combination hr

theorem publicBatchWrapper86_f11359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 51) = a (.wire 53 67) * a (.virt 10525) := by
  have c47202 := (publicBatchWrapper86_copies1475 a h).2.2.1
  have c47203 := (publicBatchWrapper86_copies1475 a h).2.2.2.1
  have c47204 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.1
  have e_755_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_12
  simp only [← c47202, ← c47203, ← c47204] at e_755_12
  have hr := e_755_12
  linear_combination hr

theorem publicBatchWrapper86_f11360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 55) = a (.wire 53 67) * a (.virt 10526) := by
  have c47205 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.1
  have c47206 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.1
  have c47207 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.1
  have e_755_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_13
  simp only [← c47205, ← c47206, ← c47207] at e_755_13
  have hr := e_755_13
  linear_combination hr

theorem publicBatchWrapper86_f11361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 59) = a (.wire 53 67) * a (.virt 10527) := by
  have c47208 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.1
  have c47209 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.1
  have c47210 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_755_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_14
  simp only [← c47208, ← c47209, ← c47210] at e_755_14
  have hr := e_755_14
  linear_combination hr

theorem publicBatchWrapper86_f11362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 63) = a (.wire 53 67) * a (.virt 10528) := by
  have c47211 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47212 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47213 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_15
  simp only [← c47211, ← c47212, ← c47213] at e_755_15
  have hr := e_755_15
  linear_combination hr

theorem publicBatchWrapper86_f11363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 67) = a (.wire 53 67) * a (.virt 10529) := by
  have c47214 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47215 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47216 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_16
  simp only [← c47214, ← c47215, ← c47216] at e_755_16
  have hr := e_755_16
  linear_combination hr

theorem publicBatchWrapper86_f11364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 71) = a (.wire 53 67) * a (.virt 10530) := by
  have c47217 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47218 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47219 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_17
  simp only [← c47217, ← c47218, ← c47219] at e_755_17
  have hr := e_755_17
  linear_combination hr

theorem publicBatchWrapper86_f11365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 75) = a (.wire 53 67) * a (.virt 10531) := by
  have c47220 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47221 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47222 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_18
  simp only [← c47220, ← c47221, ← c47222] at e_755_18
  have hr := e_755_18
  linear_combination hr

theorem publicBatchWrapper86_f11366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 755 79) = a (.wire 53 67) * a (.virt 10532) := by
  have c47223 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47224 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47225 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_755_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row755 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_755_19
  simp only [← c47223, ← c47224, ← c47225] at e_755_19
  have hr := e_755_19
  linear_combination hr

theorem publicBatchWrapper86_f11367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 3) = a (.wire 53 67) * a (.virt 10533) := by
  have c47226 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47227 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47228 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_0
  simp only [← c47226, ← c47227, ← c47228] at e_756_0
  have hr := e_756_0
  linear_combination hr

theorem publicBatchWrapper86_f11368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 7) = a (.wire 53 67) * a (.virt 10534) := by
  have c47229 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47230 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47231 := (publicBatchWrapper86_copies1475 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_756_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_1
  simp only [← c47229, ← c47230, ← c47231] at e_756_1
  have hr := e_756_1
  linear_combination hr

theorem publicBatchWrapper86_f11369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 11) = a (.wire 53 67) * a (.virt 10535) := by
  have c47232 := (publicBatchWrapper86_copies1476 a h).1
  have c47233 := (publicBatchWrapper86_copies1476 a h).2.1
  have c47234 := (publicBatchWrapper86_copies1476 a h).2.2.1
  have e_756_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_2
  simp only [← c47232, ← c47233, ← c47234] at e_756_2
  have hr := e_756_2
  linear_combination hr

theorem publicBatchWrapper86_f11370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 15) = a (.wire 53 67) * a (.virt 10536) := by
  have c47235 := (publicBatchWrapper86_copies1476 a h).2.2.2.1
  have c47236 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.1
  have c47237 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.1
  have e_756_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_3
  simp only [← c47235, ← c47236, ← c47237] at e_756_3
  have hr := e_756_3
  linear_combination hr

theorem publicBatchWrapper86_f11371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 19) = a (.wire 53 67) * a (.virt 10537) := by
  have c47238 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.1
  have c47239 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.1
  have c47240 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.1
  have e_756_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_4
  simp only [← c47238, ← c47239, ← c47240] at e_756_4
  have hr := e_756_4
  linear_combination hr

theorem publicBatchWrapper86_f11372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 23) = a (.wire 53 67) * a (.virt 10538) := by
  have c47241 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.1
  have c47242 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47243 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_5
  simp only [← c47241, ← c47242, ← c47243] at e_756_5
  have hr := e_756_5
  linear_combination hr

theorem publicBatchWrapper86_f11373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 27) = a (.wire 53 67) * a (.virt 10539) := by
  have c47244 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47245 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47246 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_6
  simp only [← c47244, ← c47245, ← c47246] at e_756_6
  have hr := e_756_6
  linear_combination hr

theorem publicBatchWrapper86_f11374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 31) = a (.wire 53 67) * a (.virt 10540) := by
  have c47247 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47248 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47249 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_7
  simp only [← c47247, ← c47248, ← c47249] at e_756_7
  have hr := e_756_7
  linear_combination hr

theorem publicBatchWrapper86_f11375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 35) = a (.wire 53 67) * a (.virt 10541) := by
  have c47250 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47251 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47252 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_8
  simp only [← c47250, ← c47251, ← c47252] at e_756_8
  have hr := e_756_8
  linear_combination hr

theorem publicBatchWrapper86_f11376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 39) = a (.wire 53 67) * a (.virt 10542) := by
  have c47253 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47254 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47255 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_9
  simp only [← c47253, ← c47254, ← c47255] at e_756_9
  have hr := e_756_9
  linear_combination hr

theorem publicBatchWrapper86_f11377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 43) = a (.wire 53 67) * a (.virt 10543) := by
  have c47256 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47257 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47258 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_10
  simp only [← c47256, ← c47257, ← c47258] at e_756_10
  have hr := e_756_10
  linear_combination hr

theorem publicBatchWrapper86_f11378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 47) = a (.wire 53 67) * a (.virt 10544) := by
  have c47259 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47260 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47261 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_11
  simp only [← c47259, ← c47260, ← c47261] at e_756_11
  have hr := e_756_11
  linear_combination hr

theorem publicBatchWrapper86_f11379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 51) = a (.wire 53 67) * a (.virt 10545) := by
  have c47262 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47263 := (publicBatchWrapper86_copies1476 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47264 := (publicBatchWrapper86_copies1477 a h).1
  have e_756_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_12
  simp only [← c47262, ← c47263, ← c47264] at e_756_12
  have hr := e_756_12
  linear_combination hr

theorem publicBatchWrapper86_f11380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 55) = a (.wire 53 67) * a (.virt 10546) := by
  have c47265 := (publicBatchWrapper86_copies1477 a h).2.1
  have c47266 := (publicBatchWrapper86_copies1477 a h).2.2.1
  have c47267 := (publicBatchWrapper86_copies1477 a h).2.2.2.1
  have e_756_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_13
  simp only [← c47265, ← c47266, ← c47267] at e_756_13
  have hr := e_756_13
  linear_combination hr

theorem publicBatchWrapper86_f11381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 59) = a (.wire 53 67) * a (.virt 10547) := by
  have c47268 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.1
  have c47269 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.1
  have c47270 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.1
  have e_756_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_14
  simp only [← c47268, ← c47269, ← c47270] at e_756_14
  have hr := e_756_14
  linear_combination hr

theorem publicBatchWrapper86_f11382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 63) = a (.wire 53 67) * a (.virt 10548) := by
  have c47271 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.1
  have c47272 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.1
  have c47273 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.1
  have e_756_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_15
  simp only [← c47271, ← c47272, ← c47273] at e_756_15
  have hr := e_756_15
  linear_combination hr

theorem publicBatchWrapper86_f11383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 67) = a (.wire 53 67) * a (.virt 10549) := by
  have c47274 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47275 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47276 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_16
  simp only [← c47274, ← c47275, ← c47276] at e_756_16
  have hr := e_756_16
  linear_combination hr

theorem publicBatchWrapper86_f11384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 71) = a (.wire 53 67) * a (.virt 10550) := by
  have c47277 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47278 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47279 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_17
  simp only [← c47277, ← c47278, ← c47279] at e_756_17
  have hr := e_756_17
  linear_combination hr

theorem publicBatchWrapper86_f11385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 75) = a (.wire 53 67) * a (.virt 10551) := by
  have c47280 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47281 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47282 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_18
  simp only [← c47280, ← c47281, ← c47282] at e_756_18
  have hr := e_756_18
  linear_combination hr

theorem publicBatchWrapper86_f11386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 756 79) = a (.wire 53 67) * a (.virt 10552) := by
  have c47283 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47284 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47285 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_756_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row756 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_756_19
  simp only [← c47283, ← c47284, ← c47285] at e_756_19
  have hr := e_756_19
  linear_combination hr

theorem publicBatchWrapper86_f11387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 3) = a (.wire 53 67) * a (.virt 10553) := by
  have c47286 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47287 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47288 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_0
  simp only [← c47286, ← c47287, ← c47288] at e_757_0
  have hr := e_757_0
  linear_combination hr

theorem publicBatchWrapper86_f11388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 7) = a (.wire 53 67) * a (.virt 10554) := by
  have c47289 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47290 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47291 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_1
  simp only [← c47289, ← c47290, ← c47291] at e_757_1
  have hr := e_757_1
  linear_combination hr

theorem publicBatchWrapper86_f11389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 11) = a (.wire 53 67) * a (.virt 10555) := by
  have c47292 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47293 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47294 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_2
  simp only [← c47292, ← c47293, ← c47294] at e_757_2
  have hr := e_757_2
  linear_combination hr

theorem publicBatchWrapper86_f11390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 15) = a (.wire 53 67) * a (.virt 10556) := by
  have c47295 := (publicBatchWrapper86_copies1477 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47296 := (publicBatchWrapper86_copies1478 a h).1
  have c47297 := (publicBatchWrapper86_copies1478 a h).2.1
  have e_757_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_3
  simp only [← c47295, ← c47296, ← c47297] at e_757_3
  have hr := e_757_3
  linear_combination hr

theorem publicBatchWrapper86_f11391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 19) = a (.wire 53 67) * a (.virt 10557) := by
  have c47298 := (publicBatchWrapper86_copies1478 a h).2.2.1
  have c47299 := (publicBatchWrapper86_copies1478 a h).2.2.2.1
  have c47300 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.1
  have e_757_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_4
  simp only [← c47298, ← c47299, ← c47300] at e_757_4
  have hr := e_757_4
  linear_combination hr

theorem publicBatchWrapper86_f11392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 23) = a (.wire 53 67) * a (.virt 10558) := by
  have c47301 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.1
  have c47302 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.1
  have c47303 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.1
  have e_757_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_5
  simp only [← c47301, ← c47302, ← c47303] at e_757_5
  have hr := e_757_5
  linear_combination hr

theorem publicBatchWrapper86_f11393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 27) = a (.wire 53 67) * a (.virt 10559) := by
  have c47304 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.1
  have c47305 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.1
  have c47306 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_757_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_6
  simp only [← c47304, ← c47305, ← c47306] at e_757_6
  have hr := e_757_6
  linear_combination hr

theorem publicBatchWrapper86_f11394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 31) = a (.wire 53 67) * a (.virt 10560) := by
  have c47307 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47308 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47309 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_7
  simp only [← c47307, ← c47308, ← c47309] at e_757_7
  have hr := e_757_7
  linear_combination hr

theorem publicBatchWrapper86_f11395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 35) = a (.wire 53 67) * a (.virt 10561) := by
  have c47310 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47311 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47312 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_8
  simp only [← c47310, ← c47311, ← c47312] at e_757_8
  have hr := e_757_8
  linear_combination hr

theorem publicBatchWrapper86_f11396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 39) = a (.wire 53 67) * a (.virt 10562) := by
  have c47313 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47314 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47315 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_9
  simp only [← c47313, ← c47314, ← c47315] at e_757_9
  have hr := e_757_9
  linear_combination hr

theorem publicBatchWrapper86_f11397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 43) = a (.wire 53 67) * a (.virt 10563) := by
  have c47316 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47317 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47318 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_10
  simp only [← c47316, ← c47317, ← c47318] at e_757_10
  have hr := e_757_10
  linear_combination hr

theorem publicBatchWrapper86_f11398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 47) = a (.wire 53 67) * a (.virt 10564) := by
  have c47319 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47320 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47321 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_11
  simp only [← c47319, ← c47320, ← c47321] at e_757_11
  have hr := e_757_11
  linear_combination hr

theorem publicBatchWrapper86_f11399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 51) = a (.wire 53 67) * a (.virt 10565) := by
  have c47322 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47323 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47324 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_12
  simp only [← c47322, ← c47323, ← c47324] at e_757_12
  have hr := e_757_12
  linear_combination hr

theorem publicBatchWrapper86_f11400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 55) = a (.wire 53 67) * a (.virt 10566) := by
  have c47325 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47326 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47327 := (publicBatchWrapper86_copies1478 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_757_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_13
  simp only [← c47325, ← c47326, ← c47327] at e_757_13
  have hr := e_757_13
  linear_combination hr

theorem publicBatchWrapper86_f11401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 59) = a (.wire 53 67) * a (.virt 10567) := by
  have c47328 := (publicBatchWrapper86_copies1479 a h).1
  have c47329 := (publicBatchWrapper86_copies1479 a h).2.1
  have c47330 := (publicBatchWrapper86_copies1479 a h).2.2.1
  have e_757_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_14
  simp only [← c47328, ← c47329, ← c47330] at e_757_14
  have hr := e_757_14
  linear_combination hr

theorem publicBatchWrapper86_f11402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 63) = a (.wire 53 67) * a (.virt 10568) := by
  have c47331 := (publicBatchWrapper86_copies1479 a h).2.2.2.1
  have c47332 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.1
  have c47333 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.1
  have e_757_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_15
  simp only [← c47331, ← c47332, ← c47333] at e_757_15
  have hr := e_757_15
  linear_combination hr

theorem publicBatchWrapper86_f11403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 67) = a (.wire 53 67) * a (.virt 10569) := by
  have c47334 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.1
  have c47335 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.1
  have c47336 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.1
  have e_757_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_16
  simp only [← c47334, ← c47335, ← c47336] at e_757_16
  have hr := e_757_16
  linear_combination hr

theorem publicBatchWrapper86_f11404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 71) = a (.wire 56 23) * a (.virt 10610) := by
  have c47337 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.1
  have c47338 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47339 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_17
  simp only [← c47337, ← c47338, ← c47339] at e_757_17
  have hr := e_757_17
  linear_combination hr

theorem publicBatchWrapper86_f11405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 75) = a (.wire 56 23) * a (.virt 10611) := by
  have c47340 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47341 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47342 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_18
  simp only [← c47340, ← c47341, ← c47342] at e_757_18
  have hr := e_757_18
  linear_combination hr

theorem publicBatchWrapper86_f11406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 757 79) = a (.wire 56 23) * a (.virt 10612) := by
  have c47343 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47344 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47345 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_757_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row757 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_757_19
  simp only [← c47343, ← c47344, ← c47345] at e_757_19
  have hr := e_757_19
  linear_combination hr

theorem publicBatchWrapper86_f11407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 3) = a (.wire 56 23) * a (.virt 10613) := by
  have c47346 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47347 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47348 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_0
  simp only [← c47346, ← c47347, ← c47348] at e_758_0
  have hr := e_758_0
  linear_combination hr

theorem publicBatchWrapper86_f11408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 7) = a (.wire 56 23) * a (.virt 10614) := by
  have c47349 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47350 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47351 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_1
  simp only [← c47349, ← c47350, ← c47351] at e_758_1
  have hr := e_758_1
  linear_combination hr

theorem publicBatchWrapper86_f11409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 11) = a (.wire 56 23) * a (.virt 10615) := by
  have c47352 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47353 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47354 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_2
  simp only [← c47352, ← c47353, ← c47354] at e_758_2
  have hr := e_758_2
  linear_combination hr

theorem publicBatchWrapper86_f11410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 15) = a (.wire 56 23) * a (.virt 10616) := by
  have c47355 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47356 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47357 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_3
  simp only [← c47355, ← c47356, ← c47357] at e_758_3
  have hr := e_758_3
  linear_combination hr

theorem publicBatchWrapper86_f11411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 19) = a (.wire 56 23) * a (.virt 10617) := by
  have c47358 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47359 := (publicBatchWrapper86_copies1479 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47360 := (publicBatchWrapper86_copies1480 a h).1
  have e_758_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_4
  simp only [← c47358, ← c47359, ← c47360] at e_758_4
  have hr := e_758_4
  linear_combination hr

theorem publicBatchWrapper86_f11412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 23) = a (.wire 56 23) * a (.virt 10618) := by
  have c47361 := (publicBatchWrapper86_copies1480 a h).2.1
  have c47362 := (publicBatchWrapper86_copies1480 a h).2.2.1
  have c47363 := (publicBatchWrapper86_copies1480 a h).2.2.2.1
  have e_758_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_5
  simp only [← c47361, ← c47362, ← c47363] at e_758_5
  have hr := e_758_5
  linear_combination hr

theorem publicBatchWrapper86_f11413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 27) = a (.wire 56 23) * a (.virt 10619) := by
  have c47364 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.1
  have c47365 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.1
  have c47366 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.1
  have e_758_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_6
  simp only [← c47364, ← c47365, ← c47366] at e_758_6
  have hr := e_758_6
  linear_combination hr

theorem publicBatchWrapper86_f11414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 31) = a (.wire 56 23) * a (.virt 10620) := by
  have c47367 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.1
  have c47368 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.1
  have c47369 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.1
  have e_758_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_7
  simp only [← c47367, ← c47368, ← c47369] at e_758_7
  have hr := e_758_7
  linear_combination hr

theorem publicBatchWrapper86_f11415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 35) = a (.wire 56 23) * a (.virt 10621) := by
  have c47370 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47371 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47372 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_8
  simp only [← c47370, ← c47371, ← c47372] at e_758_8
  have hr := e_758_8
  linear_combination hr

theorem publicBatchWrapper86_f11416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 39) = a (.wire 56 23) * a (.virt 10622) := by
  have c47373 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47374 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47375 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_9
  simp only [← c47373, ← c47374, ← c47375] at e_758_9
  have hr := e_758_9
  linear_combination hr

theorem publicBatchWrapper86_f11417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 43) = a (.wire 56 23) * a (.virt 10623) := by
  have c47376 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47377 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47378 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_10
  simp only [← c47376, ← c47377, ← c47378] at e_758_10
  have hr := e_758_10
  linear_combination hr

theorem publicBatchWrapper86_f11418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 47) = a (.wire 56 23) * a (.virt 10624) := by
  have c47379 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47380 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47381 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_11
  simp only [← c47379, ← c47380, ← c47381] at e_758_11
  have hr := e_758_11
  linear_combination hr

theorem publicBatchWrapper86_f11419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 51) = a (.wire 56 23) * a (.virt 10625) := by
  have c47382 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47383 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47384 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_12
  simp only [← c47382, ← c47383, ← c47384] at e_758_12
  have hr := e_758_12
  linear_combination hr

theorem publicBatchWrapper86_f11420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 55) = a (.wire 56 23) * a (.virt 10626) := by
  have c47385 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47386 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47387 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_13
  simp only [← c47385, ← c47386, ← c47387] at e_758_13
  have hr := e_758_13
  linear_combination hr

theorem publicBatchWrapper86_f11421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 59) = a (.wire 56 23) * a (.virt 10627) := by
  have c47388 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47389 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47390 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_14
  simp only [← c47388, ← c47389, ← c47390] at e_758_14
  have hr := e_758_14
  linear_combination hr

theorem publicBatchWrapper86_f11422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 63) = a (.wire 56 23) * a (.virt 10628) := by
  have c47391 := (publicBatchWrapper86_copies1480 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47392 := (publicBatchWrapper86_copies1481 a h).1
  have c47393 := (publicBatchWrapper86_copies1481 a h).2.1
  have e_758_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_15
  simp only [← c47391, ← c47392, ← c47393] at e_758_15
  have hr := e_758_15
  linear_combination hr

theorem publicBatchWrapper86_f11423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 67) = a (.wire 56 23) * a (.virt 10629) := by
  have c47394 := (publicBatchWrapper86_copies1481 a h).2.2.1
  have c47395 := (publicBatchWrapper86_copies1481 a h).2.2.2.1
  have c47396 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.1
  have e_758_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_16
  simp only [← c47394, ← c47395, ← c47396] at e_758_16
  have hr := e_758_16
  linear_combination hr

theorem publicBatchWrapper86_f11424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 71) = a (.wire 56 23) * a (.virt 10630) := by
  have c47397 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.1
  have c47398 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.1
  have c47399 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.1
  have e_758_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_17
  simp only [← c47397, ← c47398, ← c47399] at e_758_17
  have hr := e_758_17
  linear_combination hr

theorem publicBatchWrapper86_f11425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 75) = a (.wire 56 23) * a (.virt 10631) := by
  have c47400 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.1
  have c47401 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.1
  have c47402 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_758_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_18
  simp only [← c47400, ← c47401, ← c47402] at e_758_18
  have hr := e_758_18
  linear_combination hr

theorem publicBatchWrapper86_f11426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 758 79) = a (.wire 56 23) * a (.virt 10632) := by
  have c47403 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47404 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47405 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_758_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row758 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_758_19
  simp only [← c47403, ← c47404, ← c47405] at e_758_19
  have hr := e_758_19
  linear_combination hr

theorem publicBatchWrapper86_f11427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 3) = a (.wire 56 23) * a (.virt 10633) := by
  have c47406 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47407 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47408 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_0
  simp only [← c47406, ← c47407, ← c47408] at e_759_0
  have hr := e_759_0
  linear_combination hr

theorem publicBatchWrapper86_f11428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 7) = a (.wire 56 23) * a (.virt 10634) := by
  have c47409 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47410 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47411 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_1
  simp only [← c47409, ← c47410, ← c47411] at e_759_1
  have hr := e_759_1
  linear_combination hr

theorem publicBatchWrapper86_f11429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 11) = a (.wire 56 23) * a (.virt 10635) := by
  have c47412 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47413 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47414 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_2
  simp only [← c47412, ← c47413, ← c47414] at e_759_2
  have hr := e_759_2
  linear_combination hr

theorem publicBatchWrapper86_f11430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 15) = a (.wire 56 23) * a (.virt 10636) := by
  have c47415 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47416 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47417 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_3
  simp only [← c47415, ← c47416, ← c47417] at e_759_3
  have hr := e_759_3
  linear_combination hr

theorem publicBatchWrapper86_f11431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 19) = a (.wire 56 23) * a (.virt 10637) := by
  have c47418 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47419 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47420 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_4
  simp only [← c47418, ← c47419, ← c47420] at e_759_4
  have hr := e_759_4
  linear_combination hr

theorem publicBatchWrapper86_f11432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 23) = a (.wire 56 23) * a (.virt 10638) := by
  have c47421 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47422 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47423 := (publicBatchWrapper86_copies1481 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_759_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_5
  simp only [← c47421, ← c47422, ← c47423] at e_759_5
  have hr := e_759_5
  linear_combination hr

theorem publicBatchWrapper86_f11433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 27) = a (.wire 56 23) * a (.virt 10639) := by
  have c47424 := (publicBatchWrapper86_copies1482 a h).1
  have c47425 := (publicBatchWrapper86_copies1482 a h).2.1
  have c47426 := (publicBatchWrapper86_copies1482 a h).2.2.1
  have e_759_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_6
  simp only [← c47424, ← c47425, ← c47426] at e_759_6
  have hr := e_759_6
  linear_combination hr

theorem publicBatchWrapper86_f11434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 31) = a (.wire 56 23) * a (.virt 10640) := by
  have c47427 := (publicBatchWrapper86_copies1482 a h).2.2.2.1
  have c47428 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.1
  have c47429 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.1
  have e_759_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_7
  simp only [← c47427, ← c47428, ← c47429] at e_759_7
  have hr := e_759_7
  linear_combination hr

theorem publicBatchWrapper86_f11435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 35) = a (.wire 56 23) * a (.virt 10641) := by
  have c47430 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.1
  have c47431 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.1
  have c47432 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.1
  have e_759_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_8
  simp only [← c47430, ← c47431, ← c47432] at e_759_8
  have hr := e_759_8
  linear_combination hr

theorem publicBatchWrapper86_f11436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 39) = a (.wire 56 23) * a (.virt 10642) := by
  have c47433 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.1
  have c47434 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47435 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_9
  simp only [← c47433, ← c47434, ← c47435] at e_759_9
  have hr := e_759_9
  linear_combination hr

theorem publicBatchWrapper86_f11437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 43) = a (.wire 56 23) * a (.virt 10643) := by
  have c47436 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47437 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47438 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_10
  simp only [← c47436, ← c47437, ← c47438] at e_759_10
  have hr := e_759_10
  linear_combination hr

theorem publicBatchWrapper86_f11438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 47) = a (.wire 56 23) * a (.virt 10644) := by
  have c47439 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47440 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47441 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_11
  simp only [← c47439, ← c47440, ← c47441] at e_759_11
  have hr := e_759_11
  linear_combination hr

theorem publicBatchWrapper86_f11439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 51) = a (.wire 56 23) * a (.virt 10645) := by
  have c47442 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47443 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47444 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_12
  simp only [← c47442, ← c47443, ← c47444] at e_759_12
  have hr := e_759_12
  linear_combination hr

theorem publicBatchWrapper86_f11440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 55) = a (.wire 56 23) * a (.virt 10646) := by
  have c47445 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47446 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47447 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_13
  simp only [← c47445, ← c47446, ← c47447] at e_759_13
  have hr := e_759_13
  linear_combination hr

theorem publicBatchWrapper86_f11441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 59) = a (.wire 56 23) * a (.virt 10647) := by
  have c47448 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47449 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47450 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_14
  simp only [← c47448, ← c47449, ← c47450] at e_759_14
  have hr := e_759_14
  linear_combination hr

theorem publicBatchWrapper86_f11442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 63) = a (.wire 56 23) * a (.virt 10648) := by
  have c47451 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47452 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47453 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_759_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_15
  simp only [← c47451, ← c47452, ← c47453] at e_759_15
  have hr := e_759_15
  linear_combination hr

theorem publicBatchWrapper86_f11443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 67) = a (.wire 56 23) * a (.virt 10649) := by
  have c47454 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47455 := (publicBatchWrapper86_copies1482 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47456 := (publicBatchWrapper86_copies1483 a h).1
  have e_759_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_16
  simp only [← c47454, ← c47455, ← c47456] at e_759_16
  have hr := e_759_16
  linear_combination hr

theorem publicBatchWrapper86_f11444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 71) = a (.wire 56 23) * a (.virt 10650) := by
  have c47457 := (publicBatchWrapper86_copies1483 a h).2.1
  have c47458 := (publicBatchWrapper86_copies1483 a h).2.2.1
  have c47459 := (publicBatchWrapper86_copies1483 a h).2.2.2.1
  have e_759_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_17
  simp only [← c47457, ← c47458, ← c47459] at e_759_17
  have hr := e_759_17
  linear_combination hr

theorem publicBatchWrapper86_f11445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 75) = a (.wire 56 23) * a (.virt 10651) := by
  have c47460 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.1
  have c47461 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.1
  have c47462 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.1
  have e_759_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_18
  simp only [← c47460, ← c47461, ← c47462] at e_759_18
  have hr := e_759_18
  linear_combination hr

theorem publicBatchWrapper86_f11446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 759 79) = a (.wire 56 23) * a (.virt 10652) := by
  have c47463 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.1
  have c47464 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.1
  have c47465 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.1
  have e_759_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row759 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_759_19
  simp only [← c47463, ← c47464, ← c47465] at e_759_19
  have hr := e_759_19
  linear_combination hr

theorem publicBatchWrapper86_f11447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 3) = a (.wire 56 23) * a (.virt 10653) := by
  have c47466 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47467 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47468 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_0
  simp only [← c47466, ← c47467, ← c47468] at e_760_0
  have hr := e_760_0
  linear_combination hr

theorem publicBatchWrapper86_f11448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 7) = a (.wire 56 23) * a (.virt 10654) := by
  have c47469 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47470 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47471 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_1
  simp only [← c47469, ← c47470, ← c47471] at e_760_1
  have hr := e_760_1
  linear_combination hr

theorem publicBatchWrapper86_f11449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 11) = a (.wire 56 23) * a (.virt 10655) := by
  have c47472 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47473 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47474 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_2
  simp only [← c47472, ← c47473, ← c47474] at e_760_2
  have hr := e_760_2
  linear_combination hr

theorem publicBatchWrapper86_f11450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 15) = a (.wire 56 23) * a (.virt 10656) := by
  have c47475 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47476 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47477 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_3
  simp only [← c47475, ← c47476, ← c47477] at e_760_3
  have hr := e_760_3
  linear_combination hr

theorem publicBatchWrapper86_f11451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 19) = a (.wire 56 23) * a (.virt 10657) := by
  have c47478 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47479 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47480 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_4
  simp only [← c47478, ← c47479, ← c47480] at e_760_4
  have hr := e_760_4
  linear_combination hr

theorem publicBatchWrapper86_f11452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 23) = a (.wire 56 23) * a (.virt 10658) := by
  have c47481 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47482 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47483 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_5
  simp only [← c47481, ← c47482, ← c47483] at e_760_5
  have hr := e_760_5
  linear_combination hr

theorem publicBatchWrapper86_f11453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 27) = a (.wire 56 23) * a (.virt 10659) := by
  have c47484 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47485 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47486 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_6
  simp only [← c47484, ← c47485, ← c47486] at e_760_6
  have hr := e_760_6
  linear_combination hr

theorem publicBatchWrapper86_f11454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 31) = a (.wire 56 23) * a (.virt 10660) := by
  have c47487 := (publicBatchWrapper86_copies1483 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47488 := (publicBatchWrapper86_copies1484 a h).1
  have c47489 := (publicBatchWrapper86_copies1484 a h).2.1
  have e_760_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_7
  simp only [← c47487, ← c47488, ← c47489] at e_760_7
  have hr := e_760_7
  linear_combination hr

theorem publicBatchWrapper86_f11455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 35) = a (.wire 56 23) * a (.virt 10661) := by
  have c47490 := (publicBatchWrapper86_copies1484 a h).2.2.1
  have c47491 := (publicBatchWrapper86_copies1484 a h).2.2.2.1
  have c47492 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.1
  have e_760_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_8
  simp only [← c47490, ← c47491, ← c47492] at e_760_8
  have hr := e_760_8
  linear_combination hr

theorem publicBatchWrapper86_f11456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 39) = a (.wire 56 23) * a (.virt 10662) := by
  have c47493 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.1
  have c47494 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.1
  have c47495 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.1
  have e_760_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_9
  simp only [← c47493, ← c47494, ← c47495] at e_760_9
  have hr := e_760_9
  linear_combination hr

theorem publicBatchWrapper86_f11457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 43) = a (.wire 56 23) * a (.virt 10663) := by
  have c47496 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.1
  have c47497 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.1
  have c47498 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_760_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_10
  simp only [← c47496, ← c47497, ← c47498] at e_760_10
  have hr := e_760_10
  linear_combination hr

theorem publicBatchWrapper86_f11458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 47) = a (.wire 56 23) * a (.virt 10664) := by
  have c47499 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47500 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47501 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_11
  simp only [← c47499, ← c47500, ← c47501] at e_760_11
  have hr := e_760_11
  linear_combination hr

theorem publicBatchWrapper86_f11459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 51) = a (.wire 56 23) * a (.virt 10665) := by
  have c47502 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47503 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47504 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_12
  simp only [← c47502, ← c47503, ← c47504] at e_760_12
  have hr := e_760_12
  linear_combination hr

theorem publicBatchWrapper86_f11460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 55) = a (.wire 56 23) * a (.virt 10666) := by
  have c47505 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47506 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47507 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_13
  simp only [← c47505, ← c47506, ← c47507] at e_760_13
  have hr := e_760_13
  linear_combination hr

theorem publicBatchWrapper86_f11461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 59) = a (.wire 56 23) * a (.virt 10667) := by
  have c47508 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47509 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47510 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_14
  simp only [← c47508, ← c47509, ← c47510] at e_760_14
  have hr := e_760_14
  linear_combination hr

theorem publicBatchWrapper86_f11462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 63) = a (.wire 56 23) * a (.virt 10668) := by
  have c47511 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47512 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47513 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_15
  simp only [← c47511, ← c47512, ← c47513] at e_760_15
  have hr := e_760_15
  linear_combination hr

theorem publicBatchWrapper86_f11463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 67) = a (.wire 56 23) * a (.virt 10669) := by
  have c47514 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47515 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47516 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_760_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_16
  simp only [← c47514, ← c47515, ← c47516] at e_760_16
  have hr := e_760_16
  linear_combination hr

theorem publicBatchWrapper86_f11464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 71) = a (.wire 56 23) * a (.virt 10670) := by
  have c47517 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47518 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47519 := (publicBatchWrapper86_copies1484 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_760_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_17
  simp only [← c47517, ← c47518, ← c47519] at e_760_17
  have hr := e_760_17
  linear_combination hr

theorem publicBatchWrapper86_f11465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 75) = a (.wire 56 23) * a (.virt 10671) := by
  have c47520 := (publicBatchWrapper86_copies1485 a h).1
  have c47521 := (publicBatchWrapper86_copies1485 a h).2.1
  have c47522 := (publicBatchWrapper86_copies1485 a h).2.2.1
  have e_760_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_18
  simp only [← c47520, ← c47521, ← c47522] at e_760_18
  have hr := e_760_18
  linear_combination hr

theorem publicBatchWrapper86_f11466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 760 79) = a (.wire 56 23) * a (.virt 10672) := by
  have c47523 := (publicBatchWrapper86_copies1485 a h).2.2.2.1
  have c47524 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.1
  have c47525 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.1
  have e_760_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row760 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_760_19
  simp only [← c47523, ← c47524, ← c47525] at e_760_19
  have hr := e_760_19
  linear_combination hr

theorem publicBatchWrapper86_f11467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 3) = a (.wire 56 23) * a (.virt 10673) := by
  have c47526 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.1
  have c47527 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.1
  have c47528 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.1
  have e_761_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_0
  simp only [← c47526, ← c47527, ← c47528] at e_761_0
  have hr := e_761_0
  linear_combination hr

theorem publicBatchWrapper86_f11468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 7) = a (.wire 56 23) * a (.virt 10674) := by
  have c47529 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.1
  have c47530 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47531 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_1
  simp only [← c47529, ← c47530, ← c47531] at e_761_1
  have hr := e_761_1
  linear_combination hr

theorem publicBatchWrapper86_f11469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 11) = a (.wire 56 23) * a (.virt 10675) := by
  have c47532 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47533 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47534 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_2
  simp only [← c47532, ← c47533, ← c47534] at e_761_2
  have hr := e_761_2
  linear_combination hr

theorem publicBatchWrapper86_f11470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 15) = a (.wire 56 23) * a (.virt 10676) := by
  have c47535 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47536 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47537 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_3
  simp only [← c47535, ← c47536, ← c47537] at e_761_3
  have hr := e_761_3
  linear_combination hr

theorem publicBatchWrapper86_f11471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 19) = a (.wire 56 23) * a (.virt 10677) := by
  have c47538 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47539 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47540 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_4
  simp only [← c47538, ← c47539, ← c47540] at e_761_4
  have hr := e_761_4
  linear_combination hr

theorem publicBatchWrapper86_f11472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 23) = a (.wire 56 23) * a (.virt 10678) := by
  have c47541 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47542 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47543 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_5
  simp only [← c47541, ← c47542, ← c47543] at e_761_5
  have hr := e_761_5
  linear_combination hr

theorem publicBatchWrapper86_f11473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 27) = a (.wire 56 23) * a (.virt 10679) := by
  have c47544 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47545 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47546 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_6
  simp only [← c47544, ← c47545, ← c47546] at e_761_6
  have hr := e_761_6
  linear_combination hr

theorem publicBatchWrapper86_f11474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 31) = a (.wire 56 23) * a (.virt 10680) := by
  have c47547 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47548 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47549 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_7
  simp only [← c47547, ← c47548, ← c47549] at e_761_7
  have hr := e_761_7
  linear_combination hr

theorem publicBatchWrapper86_f11475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 35) = a (.wire 56 23) * a (.virt 10681) := by
  have c47550 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47551 := (publicBatchWrapper86_copies1485 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47552 := (publicBatchWrapper86_copies1486 a h).1
  have e_761_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_8
  simp only [← c47550, ← c47551, ← c47552] at e_761_8
  have hr := e_761_8
  linear_combination hr

theorem publicBatchWrapper86_f11476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 39) = a (.wire 56 23) * a (.virt 10682) := by
  have c47553 := (publicBatchWrapper86_copies1486 a h).2.1
  have c47554 := (publicBatchWrapper86_copies1486 a h).2.2.1
  have c47555 := (publicBatchWrapper86_copies1486 a h).2.2.2.1
  have e_761_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_9
  simp only [← c47553, ← c47554, ← c47555] at e_761_9
  have hr := e_761_9
  linear_combination hr

theorem publicBatchWrapper86_f11477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 43) = a (.wire 56 23) * a (.virt 10683) := by
  have c47556 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.1
  have c47557 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.1
  have c47558 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.1
  have e_761_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_10
  simp only [← c47556, ← c47557, ← c47558] at e_761_10
  have hr := e_761_10
  linear_combination hr

theorem publicBatchWrapper86_f11478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 47) = a (.wire 56 23) * a (.virt 10684) := by
  have c47559 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.1
  have c47560 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.1
  have c47561 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.1
  have e_761_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_11
  simp only [← c47559, ← c47560, ← c47561] at e_761_11
  have hr := e_761_11
  linear_combination hr

theorem publicBatchWrapper86_f11479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 51) = a (.wire 56 23) * a (.virt 10685) := by
  have c47562 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47563 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47564 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_12
  simp only [← c47562, ← c47563, ← c47564] at e_761_12
  have hr := e_761_12
  linear_combination hr

theorem publicBatchWrapper86_f11480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 55) = a (.wire 56 23) * a (.virt 10686) := by
  have c47565 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47566 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47567 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_13
  simp only [← c47565, ← c47566, ← c47567] at e_761_13
  have hr := e_761_13
  linear_combination hr

theorem publicBatchWrapper86_f11481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 59) = a (.wire 56 23) * a (.virt 10687) := by
  have c47568 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47569 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47570 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_14
  simp only [← c47568, ← c47569, ← c47570] at e_761_14
  have hr := e_761_14
  linear_combination hr

theorem publicBatchWrapper86_f11482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 63) = a (.wire 56 23) * a (.virt 10688) := by
  have c47571 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47572 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47573 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_15
  simp only [← c47571, ← c47572, ← c47573] at e_761_15
  have hr := e_761_15
  linear_combination hr

theorem publicBatchWrapper86_f11483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 67) = a (.wire 56 23) * a (.virt 10689) := by
  have c47574 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47575 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47576 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_16
  simp only [← c47574, ← c47575, ← c47576] at e_761_16
  have hr := e_761_16
  linear_combination hr

theorem publicBatchWrapper86_f11484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 71) = a (.wire 56 23) * a (.virt 10690) := by
  have c47577 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47578 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47579 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_17
  simp only [← c47577, ← c47578, ← c47579] at e_761_17
  have hr := e_761_17
  linear_combination hr

theorem publicBatchWrapper86_f11485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 75) = a (.wire 56 23) * a (.virt 10691) := by
  have c47580 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47581 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47582 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_761_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_18
  simp only [← c47580, ← c47581, ← c47582] at e_761_18
  have hr := e_761_18
  linear_combination hr

theorem publicBatchWrapper86_f11486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 761 79) = a (.wire 56 23) * a (.virt 10692) := by
  have c47583 := (publicBatchWrapper86_copies1486 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47584 := (publicBatchWrapper86_copies1487 a h).1
  have c47585 := (publicBatchWrapper86_copies1487 a h).2.1
  have e_761_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row761 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_761_19
  simp only [← c47583, ← c47584, ← c47585] at e_761_19
  have hr := e_761_19
  linear_combination hr

theorem publicBatchWrapper86_f11487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 3) = a (.wire 56 23) * a (.virt 10693) := by
  have c47586 := (publicBatchWrapper86_copies1487 a h).2.2.1
  have c47587 := (publicBatchWrapper86_copies1487 a h).2.2.2.1
  have c47588 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.1
  have e_762_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_0
  simp only [← c47586, ← c47587, ← c47588] at e_762_0
  have hr := e_762_0
  linear_combination hr

theorem publicBatchWrapper86_f11488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 7) = a (.wire 56 23) * a (.virt 10694) := by
  have c47589 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.1
  have c47590 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.1
  have c47591 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.1
  have e_762_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_1
  simp only [← c47589, ← c47590, ← c47591] at e_762_1
  have hr := e_762_1
  linear_combination hr

theorem publicBatchWrapper86_f11489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 11) = a (.wire 56 23) * a (.virt 10695) := by
  have c47592 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.1
  have c47593 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.1
  have c47594 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_762_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_2
  simp only [← c47592, ← c47593, ← c47594] at e_762_2
  have hr := e_762_2
  linear_combination hr

theorem publicBatchWrapper86_f11490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 15) = a (.wire 56 23) * a (.virt 10696) := by
  have c47595 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47596 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47597 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_3
  simp only [← c47595, ← c47596, ← c47597] at e_762_3
  have hr := e_762_3
  linear_combination hr

theorem publicBatchWrapper86_f11491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 19) = a (.wire 56 23) * a (.virt 10697) := by
  have c47598 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47599 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47600 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_4
  simp only [← c47598, ← c47599, ← c47600] at e_762_4
  have hr := e_762_4
  linear_combination hr

theorem publicBatchWrapper86_f11492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 23) = a (.wire 56 23) * a (.virt 10698) := by
  have c47601 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47602 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47603 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_5
  simp only [← c47601, ← c47602, ← c47603] at e_762_5
  have hr := e_762_5
  linear_combination hr

theorem publicBatchWrapper86_f11493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 27) = a (.wire 56 23) * a (.virt 10699) := by
  have c47604 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47605 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47606 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_6
  simp only [← c47604, ← c47605, ← c47606] at e_762_6
  have hr := e_762_6
  linear_combination hr

theorem publicBatchWrapper86_f11494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 31) = a (.wire 56 23) * a (.virt 10700) := by
  have c47607 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47608 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47609 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_7
  simp only [← c47607, ← c47608, ← c47609] at e_762_7
  have hr := e_762_7
  linear_combination hr

theorem publicBatchWrapper86_f11495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 35) = a (.wire 56 23) * a (.virt 10701) := by
  have c47610 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47611 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47612 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_8
  simp only [← c47610, ← c47611, ← c47612] at e_762_8
  have hr := e_762_8
  linear_combination hr

theorem publicBatchWrapper86_f11496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 39) = a (.wire 56 23) * a (.virt 10702) := by
  have c47613 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47614 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47615 := (publicBatchWrapper86_copies1487 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_762_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_9
  simp only [← c47613, ← c47614, ← c47615] at e_762_9
  have hr := e_762_9
  linear_combination hr

theorem publicBatchWrapper86_f11497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 43) = a (.wire 56 23) * a (.virt 10703) := by
  have c47616 := (publicBatchWrapper86_copies1488 a h).1
  have c47617 := (publicBatchWrapper86_copies1488 a h).2.1
  have c47618 := (publicBatchWrapper86_copies1488 a h).2.2.1
  have e_762_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_10
  simp only [← c47616, ← c47617, ← c47618] at e_762_10
  have hr := e_762_10
  linear_combination hr

theorem publicBatchWrapper86_f11498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 47) = a (.wire 56 23) * a (.virt 10704) := by
  have c47619 := (publicBatchWrapper86_copies1488 a h).2.2.2.1
  have c47620 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.1
  have c47621 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.1
  have e_762_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_11
  simp only [← c47619, ← c47620, ← c47621] at e_762_11
  have hr := e_762_11
  linear_combination hr

theorem publicBatchWrapper86_f11499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 51) = a (.wire 56 23) * a (.virt 10705) := by
  have c47622 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.1
  have c47623 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.1
  have c47624 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.1
  have e_762_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_12
  simp only [← c47622, ← c47623, ← c47624] at e_762_12
  have hr := e_762_12
  linear_combination hr

theorem publicBatchWrapper86_f11500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 55) = a (.wire 56 23) * a (.virt 10706) := by
  have c47625 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.1
  have c47626 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47627 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_13
  simp only [← c47625, ← c47626, ← c47627] at e_762_13
  have hr := e_762_13
  linear_combination hr

theorem publicBatchWrapper86_f11501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 59) = a (.wire 56 23) * a (.virt 10707) := by
  have c47628 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47629 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47630 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_14
  simp only [← c47628, ← c47629, ← c47630] at e_762_14
  have hr := e_762_14
  linear_combination hr

theorem publicBatchWrapper86_f11502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 63) = a (.wire 56 23) * a (.virt 10708) := by
  have c47631 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47632 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47633 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_15
  simp only [← c47631, ← c47632, ← c47633] at e_762_15
  have hr := e_762_15
  linear_combination hr

theorem publicBatchWrapper86_f11503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 67) = a (.wire 56 23) * a (.virt 10709) := by
  have c47634 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47635 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47636 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_16
  simp only [← c47634, ← c47635, ← c47636] at e_762_16
  have hr := e_762_16
  linear_combination hr

theorem publicBatchWrapper86_f11504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 71) = a (.wire 56 23) * a (.virt 10710) := by
  have c47637 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47638 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47639 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_17
  simp only [← c47637, ← c47638, ← c47639] at e_762_17
  have hr := e_762_17
  linear_combination hr

theorem publicBatchWrapper86_f11505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 75) = a (.wire 56 23) * a (.virt 10711) := by
  have c47640 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47641 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47642 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_18
  simp only [← c47640, ← c47641, ← c47642] at e_762_18
  have hr := e_762_18
  linear_combination hr

theorem publicBatchWrapper86_f11506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 762 79) = a (.wire 56 23) * a (.virt 10712) := by
  have c47643 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47644 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47645 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_762_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row762 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_762_19
  simp only [← c47643, ← c47644, ← c47645] at e_762_19
  have hr := e_762_19
  linear_combination hr

theorem publicBatchWrapper86_f11507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 3) = a (.wire 56 23) * a (.virt 10713) := by
  have c47646 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47647 := (publicBatchWrapper86_copies1488 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47648 := (publicBatchWrapper86_copies1489 a h).1
  have e_763_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_0
  simp only [← c47646, ← c47647, ← c47648] at e_763_0
  have hr := e_763_0
  linear_combination hr

theorem publicBatchWrapper86_f11508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 7) = a (.wire 56 23) * a (.virt 10714) := by
  have c47649 := (publicBatchWrapper86_copies1489 a h).2.1
  have c47650 := (publicBatchWrapper86_copies1489 a h).2.2.1
  have c47651 := (publicBatchWrapper86_copies1489 a h).2.2.2.1
  have e_763_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_1
  simp only [← c47649, ← c47650, ← c47651] at e_763_1
  have hr := e_763_1
  linear_combination hr

theorem publicBatchWrapper86_f11509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 11) = a (.wire 56 23) * a (.virt 10715) := by
  have c47652 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.1
  have c47653 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.1
  have c47654 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.1
  have e_763_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_2
  simp only [← c47652, ← c47653, ← c47654] at e_763_2
  have hr := e_763_2
  linear_combination hr

theorem publicBatchWrapper86_f11510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 15) = a (.wire 56 23) * a (.virt 10716) := by
  have c47655 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.1
  have c47656 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.1
  have c47657 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.1
  have e_763_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_3
  simp only [← c47655, ← c47656, ← c47657] at e_763_3
  have hr := e_763_3
  linear_combination hr

theorem publicBatchWrapper86_f11511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 19) = a (.wire 56 23) * a (.virt 10717) := by
  have c47658 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47659 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47660 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_4
  simp only [← c47658, ← c47659, ← c47660] at e_763_4
  have hr := e_763_4
  linear_combination hr

theorem publicBatchWrapper86_f11512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 23) = a (.wire 56 23) * a (.virt 10718) := by
  have c47661 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47662 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47663 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_5
  simp only [← c47661, ← c47662, ← c47663] at e_763_5
  have hr := e_763_5
  linear_combination hr

theorem publicBatchWrapper86_f11513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 27) = a (.wire 56 23) * a (.virt 10719) := by
  have c47664 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47665 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47666 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_6
  simp only [← c47664, ← c47665, ← c47666] at e_763_6
  have hr := e_763_6
  linear_combination hr

theorem publicBatchWrapper86_f11514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 31) = a (.wire 56 23) * a (.virt 10720) := by
  have c47667 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47668 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47669 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_7
  simp only [← c47667, ← c47668, ← c47669] at e_763_7
  have hr := e_763_7
  linear_combination hr

theorem publicBatchWrapper86_f11515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 35) = a (.wire 56 23) * a (.virt 10721) := by
  have c47670 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47671 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47672 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_8
  simp only [← c47670, ← c47671, ← c47672] at e_763_8
  have hr := e_763_8
  linear_combination hr

theorem publicBatchWrapper86_f11516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 39) = a (.wire 56 23) * a (.virt 10722) := by
  have c47673 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47674 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47675 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_9
  simp only [← c47673, ← c47674, ← c47675] at e_763_9
  have hr := e_763_9
  linear_combination hr

theorem publicBatchWrapper86_f11517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 43) = a (.wire 56 23) * a (.virt 10723) := by
  have c47676 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47677 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47678 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_10
  simp only [← c47676, ← c47677, ← c47678] at e_763_10
  have hr := e_763_10
  linear_combination hr

theorem publicBatchWrapper86_f11518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 47) = a (.wire 56 23) * a (.virt 10724) := by
  have c47679 := (publicBatchWrapper86_copies1489 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47680 := (publicBatchWrapper86_copies1490 a h).1
  have c47681 := (publicBatchWrapper86_copies1490 a h).2.1
  have e_763_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_11
  simp only [← c47679, ← c47680, ← c47681] at e_763_11
  have hr := e_763_11
  linear_combination hr

theorem publicBatchWrapper86_f11519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 51) = a (.wire 56 23) * a (.virt 10725) := by
  have c47682 := (publicBatchWrapper86_copies1490 a h).2.2.1
  have c47683 := (publicBatchWrapper86_copies1490 a h).2.2.2.1
  have c47684 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.1
  have e_763_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_12
  simp only [← c47682, ← c47683, ← c47684] at e_763_12
  have hr := e_763_12
  linear_combination hr

theorem publicBatchWrapper86_f11520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 55) = a (.wire 56 23) * a (.virt 10726) := by
  have c47685 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.1
  have c47686 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.1
  have c47687 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.1
  have e_763_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_13
  simp only [← c47685, ← c47686, ← c47687] at e_763_13
  have hr := e_763_13
  linear_combination hr

theorem publicBatchWrapper86_f11521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 59) = a (.wire 56 23) * a (.virt 10727) := by
  have c47688 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.1
  have c47689 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.1
  have c47690 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_763_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_14
  simp only [← c47688, ← c47689, ← c47690] at e_763_14
  have hr := e_763_14
  linear_combination hr

theorem publicBatchWrapper86_f11522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 63) = a (.wire 56 23) * a (.virt 10728) := by
  have c47691 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47692 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47693 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_15
  simp only [← c47691, ← c47692, ← c47693] at e_763_15
  have hr := e_763_15
  linear_combination hr

theorem publicBatchWrapper86_f11523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 67) = a (.wire 56 23) * a (.virt 10729) := by
  have c47694 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47695 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47696 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_16
  simp only [← c47694, ← c47695, ← c47696] at e_763_16
  have hr := e_763_16
  linear_combination hr

theorem publicBatchWrapper86_f11524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 71) = a (.wire 56 23) * a (.virt 10730) := by
  have c47697 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47698 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47699 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_17
  simp only [← c47697, ← c47698, ← c47699] at e_763_17
  have hr := e_763_17
  linear_combination hr

theorem publicBatchWrapper86_f11525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 75) = a (.wire 56 23) * a (.virt 10731) := by
  have c47700 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47701 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47702 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_18
  simp only [← c47700, ← c47701, ← c47702] at e_763_18
  have hr := e_763_18
  linear_combination hr

theorem publicBatchWrapper86_f11526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 763 79) = a (.wire 56 23) * a (.virt 10732) := by
  have c47703 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47704 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47705 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_763_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row763 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_763_19
  simp only [← c47703, ← c47704, ← c47705] at e_763_19
  have hr := e_763_19
  linear_combination hr

theorem publicBatchWrapper86_f11527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 3) = a (.wire 56 23) * a (.virt 10733) := by
  have c47706 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47707 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47708 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_0
  simp only [← c47706, ← c47707, ← c47708] at e_764_0
  have hr := e_764_0
  linear_combination hr

theorem publicBatchWrapper86_f11528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 7) = a (.wire 56 23) * a (.virt 10734) := by
  have c47709 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47710 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47711 := (publicBatchWrapper86_copies1490 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_764_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_1
  simp only [← c47709, ← c47710, ← c47711] at e_764_1
  have hr := e_764_1
  linear_combination hr

theorem publicBatchWrapper86_f11529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 11) = a (.wire 56 23) * a (.virt 10735) := by
  have c47712 := (publicBatchWrapper86_copies1491 a h).1
  have c47713 := (publicBatchWrapper86_copies1491 a h).2.1
  have c47714 := (publicBatchWrapper86_copies1491 a h).2.2.1
  have e_764_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_2
  simp only [← c47712, ← c47713, ← c47714] at e_764_2
  have hr := e_764_2
  linear_combination hr

theorem publicBatchWrapper86_f11530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 15) = a (.wire 56 23) * a (.virt 10736) := by
  have c47715 := (publicBatchWrapper86_copies1491 a h).2.2.2.1
  have c47716 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.1
  have c47717 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.1
  have e_764_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_3
  simp only [← c47715, ← c47716, ← c47717] at e_764_3
  have hr := e_764_3
  linear_combination hr

theorem publicBatchWrapper86_f11531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 19) = a (.wire 56 23) * a (.virt 10737) := by
  have c47718 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.1
  have c47719 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.1
  have c47720 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.1
  have e_764_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_4
  simp only [← c47718, ← c47719, ← c47720] at e_764_4
  have hr := e_764_4
  linear_combination hr

theorem publicBatchWrapper86_f11532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 23) = a (.wire 56 23) * a (.virt 10738) := by
  have c47721 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.1
  have c47722 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47723 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_5
  simp only [← c47721, ← c47722, ← c47723] at e_764_5
  have hr := e_764_5
  linear_combination hr

theorem publicBatchWrapper86_f11533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 27) = a (.wire 56 23) * a (.virt 10739) := by
  have c47724 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47725 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47726 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_6
  simp only [← c47724, ← c47725, ← c47726] at e_764_6
  have hr := e_764_6
  linear_combination hr

theorem publicBatchWrapper86_f11534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 31) = a (.wire 56 23) * a (.virt 10740) := by
  have c47727 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47728 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47729 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_7
  simp only [← c47727, ← c47728, ← c47729] at e_764_7
  have hr := e_764_7
  linear_combination hr

theorem publicBatchWrapper86_f11535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 35) = a (.wire 56 23) * a (.virt 10741) := by
  have c47730 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47731 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47732 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_8
  simp only [← c47730, ← c47731, ← c47732] at e_764_8
  have hr := e_764_8
  linear_combination hr

theorem publicBatchWrapper86_f11536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 39) = a (.wire 56 23) * a (.virt 10742) := by
  have c47733 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47734 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47735 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_9
  simp only [← c47733, ← c47734, ← c47735] at e_764_9
  have hr := e_764_9
  linear_combination hr

theorem publicBatchWrapper86_f11537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 43) = a (.wire 56 23) * a (.virt 10743) := by
  have c47736 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47737 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47738 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_10
  simp only [← c47736, ← c47737, ← c47738] at e_764_10
  have hr := e_764_10
  linear_combination hr

theorem publicBatchWrapper86_f11538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 47) = a (.wire 56 23) * a (.virt 10744) := by
  have c47739 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47740 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47741 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_11
  simp only [← c47739, ← c47740, ← c47741] at e_764_11
  have hr := e_764_11
  linear_combination hr

theorem publicBatchWrapper86_f11539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 51) = a (.wire 56 23) * a (.virt 10745) := by
  have c47742 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47743 := (publicBatchWrapper86_copies1491 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47744 := (publicBatchWrapper86_copies1492 a h).1
  have e_764_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_12
  simp only [← c47742, ← c47743, ← c47744] at e_764_12
  have hr := e_764_12
  linear_combination hr

theorem publicBatchWrapper86_f11540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 55) = a (.wire 56 23) * a (.virt 10746) := by
  have c47745 := (publicBatchWrapper86_copies1492 a h).2.1
  have c47746 := (publicBatchWrapper86_copies1492 a h).2.2.1
  have c47747 := (publicBatchWrapper86_copies1492 a h).2.2.2.1
  have e_764_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_13
  simp only [← c47745, ← c47746, ← c47747] at e_764_13
  have hr := e_764_13
  linear_combination hr

theorem publicBatchWrapper86_f11541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 59) = a (.wire 56 23) * a (.virt 10747) := by
  have c47748 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.1
  have c47749 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.1
  have c47750 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.1
  have e_764_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_14
  simp only [← c47748, ← c47749, ← c47750] at e_764_14
  have hr := e_764_14
  linear_combination hr

theorem publicBatchWrapper86_f11542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 63) = a (.wire 56 23) * a (.virt 10748) := by
  have c47751 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.1
  have c47752 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.1
  have c47753 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.1
  have e_764_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_15
  simp only [← c47751, ← c47752, ← c47753] at e_764_15
  have hr := e_764_15
  linear_combination hr

theorem publicBatchWrapper86_f11543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 67) = a (.wire 56 23) * a (.virt 10749) := by
  have c47754 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47755 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47756 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_16
  simp only [← c47754, ← c47755, ← c47756] at e_764_16
  have hr := e_764_16
  linear_combination hr

theorem publicBatchWrapper86_f11544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 71) = a (.wire 56 23) * a (.virt 10750) := by
  have c47757 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47758 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47759 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_17
  simp only [← c47757, ← c47758, ← c47759] at e_764_17
  have hr := e_764_17
  linear_combination hr

theorem publicBatchWrapper86_f11545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 75) = a (.wire 56 23) * a (.virt 10751) := by
  have c47760 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47761 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47762 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_18
  simp only [← c47760, ← c47761, ← c47762] at e_764_18
  have hr := e_764_18
  linear_combination hr

theorem publicBatchWrapper86_f11546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 764 79) = a (.wire 56 23) * a (.virt 10752) := by
  have c47763 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47764 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47765 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_764_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row764 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_764_19
  simp only [← c47763, ← c47764, ← c47765] at e_764_19
  have hr := e_764_19
  linear_combination hr

theorem publicBatchWrapper86_f11547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 3) = a (.wire 56 23) * a (.virt 10753) := by
  have c47766 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47767 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47768 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_0
  simp only [← c47766, ← c47767, ← c47768] at e_765_0
  have hr := e_765_0
  linear_combination hr

theorem publicBatchWrapper86_f11548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 7) = a (.wire 56 23) * a (.virt 10754) := by
  have c47769 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47770 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47771 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_1
  simp only [← c47769, ← c47770, ← c47771] at e_765_1
  have hr := e_765_1
  linear_combination hr

theorem publicBatchWrapper86_f11549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 11) = a (.wire 56 23) * a (.virt 10755) := by
  have c47772 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47773 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47774 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_2
  simp only [← c47772, ← c47773, ← c47774] at e_765_2
  have hr := e_765_2
  linear_combination hr

theorem publicBatchWrapper86_f11550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 15) = a (.wire 56 23) * a (.virt 10756) := by
  have c47775 := (publicBatchWrapper86_copies1492 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47776 := (publicBatchWrapper86_copies1493 a h).1
  have c47777 := (publicBatchWrapper86_copies1493 a h).2.1
  have e_765_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_3
  simp only [← c47775, ← c47776, ← c47777] at e_765_3
  have hr := e_765_3
  linear_combination hr

theorem publicBatchWrapper86_f11551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 19) = a (.wire 56 23) * a (.virt 10757) := by
  have c47778 := (publicBatchWrapper86_copies1493 a h).2.2.1
  have c47779 := (publicBatchWrapper86_copies1493 a h).2.2.2.1
  have c47780 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.1
  have e_765_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_4
  simp only [← c47778, ← c47779, ← c47780] at e_765_4
  have hr := e_765_4
  linear_combination hr

theorem publicBatchWrapper86_f11552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 23) = a (.wire 56 23) * a (.virt 10758) := by
  have c47781 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.1
  have c47782 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.1
  have c47783 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.1
  have e_765_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_5
  simp only [← c47781, ← c47782, ← c47783] at e_765_5
  have hr := e_765_5
  linear_combination hr

theorem publicBatchWrapper86_f11553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 27) = a (.wire 56 23) * a (.virt 10759) := by
  have c47784 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.1
  have c47785 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.1
  have c47786 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_765_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_6
  simp only [← c47784, ← c47785, ← c47786] at e_765_6
  have hr := e_765_6
  linear_combination hr

theorem publicBatchWrapper86_f11554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 31) = a (.wire 56 23) * a (.virt 10760) := by
  have c47787 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47788 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47789 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_7
  simp only [← c47787, ← c47788, ← c47789] at e_765_7
  have hr := e_765_7
  linear_combination hr

theorem publicBatchWrapper86_f11555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 35) = a (.wire 56 23) * a (.virt 10761) := by
  have c47790 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47791 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47792 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_8
  simp only [← c47790, ← c47791, ← c47792] at e_765_8
  have hr := e_765_8
  linear_combination hr

theorem publicBatchWrapper86_f11556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 39) = a (.wire 56 23) * a (.virt 10762) := by
  have c47793 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47794 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47795 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_9
  simp only [← c47793, ← c47794, ← c47795] at e_765_9
  have hr := e_765_9
  linear_combination hr

theorem publicBatchWrapper86_f11557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 43) = a (.wire 56 23) * a (.virt 10763) := by
  have c47796 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47797 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47798 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_10
  simp only [← c47796, ← c47797, ← c47798] at e_765_10
  have hr := e_765_10
  linear_combination hr

theorem publicBatchWrapper86_f11558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 47) = a (.wire 56 23) * a (.virt 10764) := by
  have c47799 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47800 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47801 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_11
  simp only [← c47799, ← c47800, ← c47801] at e_765_11
  have hr := e_765_11
  linear_combination hr

theorem publicBatchWrapper86_f11559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 51) = a (.wire 56 23) * a (.virt 10765) := by
  have c47802 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47803 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47804 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_12
  simp only [← c47802, ← c47803, ← c47804] at e_765_12
  have hr := e_765_12
  linear_combination hr

theorem publicBatchWrapper86_f11560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 55) = a (.wire 56 23) * a (.virt 10766) := by
  have c47805 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47806 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47807 := (publicBatchWrapper86_copies1493 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_765_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_13
  simp only [← c47805, ← c47806, ← c47807] at e_765_13
  have hr := e_765_13
  linear_combination hr

theorem publicBatchWrapper86_f11561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 59) = a (.wire 56 23) * a (.virt 10767) := by
  have c47808 := (publicBatchWrapper86_copies1494 a h).1
  have c47809 := (publicBatchWrapper86_copies1494 a h).2.1
  have c47810 := (publicBatchWrapper86_copies1494 a h).2.2.1
  have e_765_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_14
  simp only [← c47808, ← c47809, ← c47810] at e_765_14
  have hr := e_765_14
  linear_combination hr

theorem publicBatchWrapper86_f11562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 63) = a (.wire 56 23) * a (.virt 10768) := by
  have c47811 := (publicBatchWrapper86_copies1494 a h).2.2.2.1
  have c47812 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.1
  have c47813 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.1
  have e_765_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_15
  simp only [← c47811, ← c47812, ← c47813] at e_765_15
  have hr := e_765_15
  linear_combination hr

theorem publicBatchWrapper86_f11563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 67) = a (.wire 56 23) * a (.virt 10769) := by
  have c47814 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.1
  have c47815 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.1
  have c47816 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.1
  have e_765_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_16
  simp only [← c47814, ← c47815, ← c47816] at e_765_16
  have hr := e_765_16
  linear_combination hr

theorem publicBatchWrapper86_f11564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 71) = a (.wire 56 59) * a (.virt 10810) := by
  have c47817 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.1
  have c47818 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47819 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_17
  simp only [← c47817, ← c47818, ← c47819] at e_765_17
  have hr := e_765_17
  linear_combination hr

theorem publicBatchWrapper86_f11565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 75) = a (.wire 56 59) * a (.virt 10811) := by
  have c47820 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47821 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47822 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_18
  simp only [← c47820, ← c47821, ← c47822] at e_765_18
  have hr := e_765_18
  linear_combination hr

theorem publicBatchWrapper86_f11566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 765 79) = a (.wire 56 59) * a (.virt 10812) := by
  have c47823 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47824 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47825 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_765_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row765 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_765_19
  simp only [← c47823, ← c47824, ← c47825] at e_765_19
  have hr := e_765_19
  linear_combination hr

theorem publicBatchWrapper86_f11567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 3) = a (.wire 56 59) * a (.virt 10813) := by
  have c47826 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47827 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47828 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_0
  simp only [← c47826, ← c47827, ← c47828] at e_766_0
  have hr := e_766_0
  linear_combination hr

theorem publicBatchWrapper86_f11568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 7) = a (.wire 56 59) * a (.virt 10814) := by
  have c47829 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47830 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47831 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_1
  simp only [← c47829, ← c47830, ← c47831] at e_766_1
  have hr := e_766_1
  linear_combination hr

theorem publicBatchWrapper86_f11569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 11) = a (.wire 56 59) * a (.virt 10815) := by
  have c47832 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47833 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47834 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_2
  simp only [← c47832, ← c47833, ← c47834] at e_766_2
  have hr := e_766_2
  linear_combination hr

theorem publicBatchWrapper86_f11570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 15) = a (.wire 56 59) * a (.virt 10816) := by
  have c47835 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47836 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47837 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_3
  simp only [← c47835, ← c47836, ← c47837] at e_766_3
  have hr := e_766_3
  linear_combination hr

theorem publicBatchWrapper86_f11571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 19) = a (.wire 56 59) * a (.virt 10817) := by
  have c47838 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47839 := (publicBatchWrapper86_copies1494 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47840 := (publicBatchWrapper86_copies1495 a h).1
  have e_766_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_4
  simp only [← c47838, ← c47839, ← c47840] at e_766_4
  have hr := e_766_4
  linear_combination hr

theorem publicBatchWrapper86_f11572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 23) = a (.wire 56 59) * a (.virt 10818) := by
  have c47841 := (publicBatchWrapper86_copies1495 a h).2.1
  have c47842 := (publicBatchWrapper86_copies1495 a h).2.2.1
  have c47843 := (publicBatchWrapper86_copies1495 a h).2.2.2.1
  have e_766_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_5
  simp only [← c47841, ← c47842, ← c47843] at e_766_5
  have hr := e_766_5
  linear_combination hr

theorem publicBatchWrapper86_f11573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 27) = a (.wire 56 59) * a (.virt 10819) := by
  have c47844 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.1
  have c47845 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.1
  have c47846 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.1
  have e_766_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_6
  simp only [← c47844, ← c47845, ← c47846] at e_766_6
  have hr := e_766_6
  linear_combination hr

theorem publicBatchWrapper86_f11574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 31) = a (.wire 56 59) * a (.virt 10820) := by
  have c47847 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.1
  have c47848 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.1
  have c47849 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.1
  have e_766_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_7
  simp only [← c47847, ← c47848, ← c47849] at e_766_7
  have hr := e_766_7
  linear_combination hr

theorem publicBatchWrapper86_f11575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 35) = a (.wire 56 59) * a (.virt 10821) := by
  have c47850 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47851 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47852 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_8
  simp only [← c47850, ← c47851, ← c47852] at e_766_8
  have hr := e_766_8
  linear_combination hr

theorem publicBatchWrapper86_f11576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 39) = a (.wire 56 59) * a (.virt 10822) := by
  have c47853 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47854 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47855 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_9
  simp only [← c47853, ← c47854, ← c47855] at e_766_9
  have hr := e_766_9
  linear_combination hr

theorem publicBatchWrapper86_f11577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 43) = a (.wire 56 59) * a (.virt 10823) := by
  have c47856 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47857 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47858 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_10
  simp only [← c47856, ← c47857, ← c47858] at e_766_10
  have hr := e_766_10
  linear_combination hr

theorem publicBatchWrapper86_f11578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 47) = a (.wire 56 59) * a (.virt 10824) := by
  have c47859 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47860 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47861 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_11
  simp only [← c47859, ← c47860, ← c47861] at e_766_11
  have hr := e_766_11
  linear_combination hr

theorem publicBatchWrapper86_f11579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 51) = a (.wire 56 59) * a (.virt 10825) := by
  have c47862 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47863 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47864 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_12
  simp only [← c47862, ← c47863, ← c47864] at e_766_12
  have hr := e_766_12
  linear_combination hr

theorem publicBatchWrapper86_f11580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 55) = a (.wire 56 59) * a (.virt 10826) := by
  have c47865 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47866 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47867 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_13
  simp only [← c47865, ← c47866, ← c47867] at e_766_13
  have hr := e_766_13
  linear_combination hr

theorem publicBatchWrapper86_f11581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 59) = a (.wire 56 59) * a (.virt 10827) := by
  have c47868 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47869 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47870 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_14
  simp only [← c47868, ← c47869, ← c47870] at e_766_14
  have hr := e_766_14
  linear_combination hr

theorem publicBatchWrapper86_f11582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 63) = a (.wire 56 59) * a (.virt 10828) := by
  have c47871 := (publicBatchWrapper86_copies1495 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47872 := (publicBatchWrapper86_copies1496 a h).1
  have c47873 := (publicBatchWrapper86_copies1496 a h).2.1
  have e_766_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_15
  simp only [← c47871, ← c47872, ← c47873] at e_766_15
  have hr := e_766_15
  linear_combination hr

theorem publicBatchWrapper86_f11583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 67) = a (.wire 56 59) * a (.virt 10829) := by
  have c47874 := (publicBatchWrapper86_copies1496 a h).2.2.1
  have c47875 := (publicBatchWrapper86_copies1496 a h).2.2.2.1
  have c47876 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.1
  have e_766_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_16
  simp only [← c47874, ← c47875, ← c47876] at e_766_16
  have hr := e_766_16
  linear_combination hr

theorem publicBatchWrapper86_f11584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 71) = a (.wire 56 59) * a (.virt 10830) := by
  have c47877 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.1
  have c47878 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.1
  have c47879 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.1
  have e_766_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_17
  simp only [← c47877, ← c47878, ← c47879] at e_766_17
  have hr := e_766_17
  linear_combination hr

theorem publicBatchWrapper86_f11585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 75) = a (.wire 56 59) * a (.virt 10831) := by
  have c47880 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.1
  have c47881 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.1
  have c47882 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_766_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_18
  simp only [← c47880, ← c47881, ← c47882] at e_766_18
  have hr := e_766_18
  linear_combination hr

theorem publicBatchWrapper86_f11586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 766 79) = a (.wire 56 59) * a (.virt 10832) := by
  have c47883 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47884 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47885 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_766_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row766 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_766_19
  simp only [← c47883, ← c47884, ← c47885] at e_766_19
  have hr := e_766_19
  linear_combination hr

theorem publicBatchWrapper86_f11587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 3) = a (.wire 56 59) * a (.virt 10833) := by
  have c47886 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47887 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47888 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_0
  simp only [← c47886, ← c47887, ← c47888] at e_767_0
  have hr := e_767_0
  linear_combination hr

theorem publicBatchWrapper86_f11588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 7) = a (.wire 56 59) * a (.virt 10834) := by
  have c47889 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47890 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47891 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_1
  simp only [← c47889, ← c47890, ← c47891] at e_767_1
  have hr := e_767_1
  linear_combination hr

theorem publicBatchWrapper86_f11589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 11) = a (.wire 56 59) * a (.virt 10835) := by
  have c47892 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47893 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47894 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_2
  simp only [← c47892, ← c47893, ← c47894] at e_767_2
  have hr := e_767_2
  linear_combination hr

theorem publicBatchWrapper86_f11590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 15) = a (.wire 56 59) * a (.virt 10836) := by
  have c47895 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47896 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47897 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_3
  simp only [← c47895, ← c47896, ← c47897] at e_767_3
  have hr := e_767_3
  linear_combination hr

theorem publicBatchWrapper86_f11591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 19) = a (.wire 56 59) * a (.virt 10837) := by
  have c47898 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47899 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47900 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_4
  simp only [← c47898, ← c47899, ← c47900] at e_767_4
  have hr := e_767_4
  linear_combination hr

theorem publicBatchWrapper86_f11592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 23) = a (.wire 56 59) * a (.virt 10838) := by
  have c47901 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47902 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47903 := (publicBatchWrapper86_copies1496 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_767_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_5
  simp only [← c47901, ← c47902, ← c47903] at e_767_5
  have hr := e_767_5
  linear_combination hr

theorem publicBatchWrapper86_f11593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 27) = a (.wire 56 59) * a (.virt 10839) := by
  have c47904 := (publicBatchWrapper86_copies1497 a h).1
  have c47905 := (publicBatchWrapper86_copies1497 a h).2.1
  have c47906 := (publicBatchWrapper86_copies1497 a h).2.2.1
  have e_767_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_6
  simp only [← c47904, ← c47905, ← c47906] at e_767_6
  have hr := e_767_6
  linear_combination hr

theorem publicBatchWrapper86_f11594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 31) = a (.wire 56 59) * a (.virt 10840) := by
  have c47907 := (publicBatchWrapper86_copies1497 a h).2.2.2.1
  have c47908 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.1
  have c47909 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.1
  have e_767_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_7
  simp only [← c47907, ← c47908, ← c47909] at e_767_7
  have hr := e_767_7
  linear_combination hr

theorem publicBatchWrapper86_f11595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 35) = a (.wire 56 59) * a (.virt 10841) := by
  have c47910 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.1
  have c47911 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.1
  have c47912 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.1
  have e_767_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_8
  simp only [← c47910, ← c47911, ← c47912] at e_767_8
  have hr := e_767_8
  linear_combination hr

theorem publicBatchWrapper86_f11596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 39) = a (.wire 56 59) * a (.virt 10842) := by
  have c47913 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.1
  have c47914 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47915 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_9
  simp only [← c47913, ← c47914, ← c47915] at e_767_9
  have hr := e_767_9
  linear_combination hr

theorem publicBatchWrapper86_f11597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 43) = a (.wire 56 59) * a (.virt 10843) := by
  have c47916 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47917 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47918 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_10
  simp only [← c47916, ← c47917, ← c47918] at e_767_10
  have hr := e_767_10
  linear_combination hr

theorem publicBatchWrapper86_f11598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 47) = a (.wire 56 59) * a (.virt 10844) := by
  have c47919 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47920 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47921 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_11
  simp only [← c47919, ← c47920, ← c47921] at e_767_11
  have hr := e_767_11
  linear_combination hr

theorem publicBatchWrapper86_f11599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 51) = a (.wire 56 59) * a (.virt 10845) := by
  have c47922 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47923 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47924 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_12
  simp only [← c47922, ← c47923, ← c47924] at e_767_12
  have hr := e_767_12
  linear_combination hr

theorem publicBatchWrapper86_f11600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 55) = a (.wire 56 59) * a (.virt 10846) := by
  have c47925 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47926 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47927 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_13
  simp only [← c47925, ← c47926, ← c47927] at e_767_13
  have hr := e_767_13
  linear_combination hr

theorem publicBatchWrapper86_f11601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 59) = a (.wire 56 59) * a (.virt 10847) := by
  have c47928 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47929 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47930 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_14
  simp only [← c47928, ← c47929, ← c47930] at e_767_14
  have hr := e_767_14
  linear_combination hr

theorem publicBatchWrapper86_f11602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 63) = a (.wire 56 59) * a (.virt 10848) := by
  have c47931 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47932 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47933 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_767_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_15
  simp only [← c47931, ← c47932, ← c47933] at e_767_15
  have hr := e_767_15
  linear_combination hr

theorem publicBatchWrapper86_f11603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 67) = a (.wire 56 59) * a (.virt 10849) := by
  have c47934 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47935 := (publicBatchWrapper86_copies1497 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47936 := (publicBatchWrapper86_copies1498 a h).1
  have e_767_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_16
  simp only [← c47934, ← c47935, ← c47936] at e_767_16
  have hr := e_767_16
  linear_combination hr

theorem publicBatchWrapper86_f11604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 71) = a (.wire 56 59) * a (.virt 10850) := by
  have c47937 := (publicBatchWrapper86_copies1498 a h).2.1
  have c47938 := (publicBatchWrapper86_copies1498 a h).2.2.1
  have c47939 := (publicBatchWrapper86_copies1498 a h).2.2.2.1
  have e_767_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_17
  simp only [← c47937, ← c47938, ← c47939] at e_767_17
  have hr := e_767_17
  linear_combination hr

theorem publicBatchWrapper86_f11605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 75) = a (.wire 56 59) * a (.virt 10851) := by
  have c47940 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.1
  have c47941 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.1
  have c47942 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.1
  have e_767_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_18
  simp only [← c47940, ← c47941, ← c47942] at e_767_18
  have hr := e_767_18
  linear_combination hr

theorem publicBatchWrapper86_f11606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 767 79) = a (.wire 56 59) * a (.virt 10852) := by
  have c47943 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.1
  have c47944 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.1
  have c47945 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.1
  have e_767_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row767 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_767_19
  simp only [← c47943, ← c47944, ← c47945] at e_767_19
  have hr := e_767_19
  linear_combination hr

theorem publicBatchWrapper86_f11607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 3) = a (.wire 56 59) * a (.virt 10853) := by
  have c47946 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.1
  have c47947 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47948 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_0
  simp only [← c47946, ← c47947, ← c47948] at e_768_0
  have hr := e_768_0
  linear_combination hr

theorem publicBatchWrapper86_f11608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 7) = a (.wire 56 59) * a (.virt 10854) := by
  have c47949 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47950 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47951 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_1
  simp only [← c47949, ← c47950, ← c47951] at e_768_1
  have hr := e_768_1
  linear_combination hr

theorem publicBatchWrapper86_f11609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 11) = a (.wire 56 59) * a (.virt 10855) := by
  have c47952 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47953 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47954 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_2
  simp only [← c47952, ← c47953, ← c47954] at e_768_2
  have hr := e_768_2
  linear_combination hr

theorem publicBatchWrapper86_f11610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 15) = a (.wire 56 59) * a (.virt 10856) := by
  have c47955 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47956 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47957 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_3
  simp only [← c47955, ← c47956, ← c47957] at e_768_3
  have hr := e_768_3
  linear_combination hr

theorem publicBatchWrapper86_f11611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 19) = a (.wire 56 59) * a (.virt 10857) := by
  have c47958 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47959 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47960 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_4
  simp only [← c47958, ← c47959, ← c47960] at e_768_4
  have hr := e_768_4
  linear_combination hr

theorem publicBatchWrapper86_f11612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 23) = a (.wire 56 59) * a (.virt 10858) := by
  have c47961 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47962 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47963 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_5
  simp only [← c47961, ← c47962, ← c47963] at e_768_5
  have hr := e_768_5
  linear_combination hr

theorem publicBatchWrapper86_f11613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 27) = a (.wire 56 59) * a (.virt 10859) := by
  have c47964 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47965 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47966 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_6
  simp only [← c47964, ← c47965, ← c47966] at e_768_6
  have hr := e_768_6
  linear_combination hr

theorem publicBatchWrapper86_f11614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 31) = a (.wire 56 59) * a (.virt 10860) := by
  have c47967 := (publicBatchWrapper86_copies1498 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c47968 := (publicBatchWrapper86_copies1499 a h).1
  have c47969 := (publicBatchWrapper86_copies1499 a h).2.1
  have e_768_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_7
  simp only [← c47967, ← c47968, ← c47969] at e_768_7
  have hr := e_768_7
  linear_combination hr

theorem publicBatchWrapper86_f11615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 35) = a (.wire 56 59) * a (.virt 10861) := by
  have c47970 := (publicBatchWrapper86_copies1499 a h).2.2.1
  have c47971 := (publicBatchWrapper86_copies1499 a h).2.2.2.1
  have c47972 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.1
  have e_768_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_8
  simp only [← c47970, ← c47971, ← c47972] at e_768_8
  have hr := e_768_8
  linear_combination hr

theorem publicBatchWrapper86_f11616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 39) = a (.wire 56 59) * a (.virt 10862) := by
  have c47973 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.1
  have c47974 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.1
  have c47975 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.1
  have e_768_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_9
  simp only [← c47973, ← c47974, ← c47975] at e_768_9
  have hr := e_768_9
  linear_combination hr

theorem publicBatchWrapper86_f11617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 43) = a (.wire 56 59) * a (.virt 10863) := by
  have c47976 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.1
  have c47977 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.1
  have c47978 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_768_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_10
  simp only [← c47976, ← c47977, ← c47978] at e_768_10
  have hr := e_768_10
  linear_combination hr

theorem publicBatchWrapper86_f11618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 47) = a (.wire 56 59) * a (.virt 10864) := by
  have c47979 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c47980 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47981 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_11
  simp only [← c47979, ← c47980, ← c47981] at e_768_11
  have hr := e_768_11
  linear_combination hr

theorem publicBatchWrapper86_f11619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 51) = a (.wire 56 59) * a (.virt 10865) := by
  have c47982 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47983 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47984 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_12
  simp only [← c47982, ← c47983, ← c47984] at e_768_12
  have hr := e_768_12
  linear_combination hr

theorem publicBatchWrapper86_f11620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 55) = a (.wire 56 59) * a (.virt 10866) := by
  have c47985 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47986 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47987 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_13
  simp only [← c47985, ← c47986, ← c47987] at e_768_13
  have hr := e_768_13
  linear_combination hr

theorem publicBatchWrapper86_f11621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 59) = a (.wire 56 59) * a (.virt 10867) := by
  have c47988 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47989 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47990 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_14
  simp only [← c47988, ← c47989, ← c47990] at e_768_14
  have hr := e_768_14
  linear_combination hr

theorem publicBatchWrapper86_f11622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 63) = a (.wire 56 59) * a (.virt 10868) := by
  have c47991 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47992 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47993 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_15
  simp only [← c47991, ← c47992, ← c47993] at e_768_15
  have hr := e_768_15
  linear_combination hr

theorem publicBatchWrapper86_f11623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 67) = a (.wire 56 59) * a (.virt 10869) := by
  have c47994 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47995 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47996 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_768_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_16
  simp only [← c47994, ← c47995, ← c47996] at e_768_16
  have hr := e_768_16
  linear_combination hr

theorem publicBatchWrapper86_f11624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 71) = a (.wire 56 59) * a (.virt 10870) := by
  have c47997 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47998 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c47999 := (publicBatchWrapper86_copies1499 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_768_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_17
  simp only [← c47997, ← c47998, ← c47999] at e_768_17
  have hr := e_768_17
  linear_combination hr

theorem publicBatchWrapper86_f11625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 75) = a (.wire 56 59) * a (.virt 10871) := by
  have c48000 := (publicBatchWrapper86_copies1500 a h).1
  have c48001 := (publicBatchWrapper86_copies1500 a h).2.1
  have c48002 := (publicBatchWrapper86_copies1500 a h).2.2.1
  have e_768_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_18
  simp only [← c48000, ← c48001, ← c48002] at e_768_18
  have hr := e_768_18
  linear_combination hr

theorem publicBatchWrapper86_f11626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 768 79) = a (.wire 56 59) * a (.virt 10872) := by
  have c48003 := (publicBatchWrapper86_copies1500 a h).2.2.2.1
  have c48004 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.1
  have c48005 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.1
  have e_768_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row768 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_768_19
  simp only [← c48003, ← c48004, ← c48005] at e_768_19
  have hr := e_768_19
  linear_combination hr

theorem publicBatchWrapper86_f11627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 3) = a (.wire 56 59) * a (.virt 10873) := by
  have c48006 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.1
  have c48007 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.1
  have c48008 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.1
  have e_769_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_0
  simp only [← c48006, ← c48007, ← c48008] at e_769_0
  have hr := e_769_0
  linear_combination hr

theorem publicBatchWrapper86_f11628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 7) = a (.wire 56 59) * a (.virt 10874) := by
  have c48009 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.1
  have c48010 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48011 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_1
  simp only [← c48009, ← c48010, ← c48011] at e_769_1
  have hr := e_769_1
  linear_combination hr

theorem publicBatchWrapper86_f11629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 11) = a (.wire 56 59) * a (.virt 10875) := by
  have c48012 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48013 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48014 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_2
  simp only [← c48012, ← c48013, ← c48014] at e_769_2
  have hr := e_769_2
  linear_combination hr

theorem publicBatchWrapper86_f11630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 15) = a (.wire 56 59) * a (.virt 10876) := by
  have c48015 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48016 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48017 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_3
  simp only [← c48015, ← c48016, ← c48017] at e_769_3
  have hr := e_769_3
  linear_combination hr

theorem publicBatchWrapper86_f11631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 19) = a (.wire 56 59) * a (.virt 10877) := by
  have c48018 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48019 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48020 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_4
  simp only [← c48018, ← c48019, ← c48020] at e_769_4
  have hr := e_769_4
  linear_combination hr

theorem publicBatchWrapper86_f11632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 23) = a (.wire 56 59) * a (.virt 10878) := by
  have c48021 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48022 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48023 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_5
  simp only [← c48021, ← c48022, ← c48023] at e_769_5
  have hr := e_769_5
  linear_combination hr

theorem publicBatchWrapper86_f11633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 27) = a (.wire 56 59) * a (.virt 10879) := by
  have c48024 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48025 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48026 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_6
  simp only [← c48024, ← c48025, ← c48026] at e_769_6
  have hr := e_769_6
  linear_combination hr

theorem publicBatchWrapper86_f11634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 31) = a (.wire 56 59) * a (.virt 10880) := by
  have c48027 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48028 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48029 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_7
  simp only [← c48027, ← c48028, ← c48029] at e_769_7
  have hr := e_769_7
  linear_combination hr

theorem publicBatchWrapper86_f11635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 35) = a (.wire 56 59) * a (.virt 10881) := by
  have c48030 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48031 := (publicBatchWrapper86_copies1500 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48032 := (publicBatchWrapper86_copies1501 a h).1
  have e_769_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_8
  simp only [← c48030, ← c48031, ← c48032] at e_769_8
  have hr := e_769_8
  linear_combination hr

theorem publicBatchWrapper86_f11636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 39) = a (.wire 56 59) * a (.virt 10882) := by
  have c48033 := (publicBatchWrapper86_copies1501 a h).2.1
  have c48034 := (publicBatchWrapper86_copies1501 a h).2.2.1
  have c48035 := (publicBatchWrapper86_copies1501 a h).2.2.2.1
  have e_769_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_9
  simp only [← c48033, ← c48034, ← c48035] at e_769_9
  have hr := e_769_9
  linear_combination hr

theorem publicBatchWrapper86_f11637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 43) = a (.wire 56 59) * a (.virt 10883) := by
  have c48036 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.1
  have c48037 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.1
  have c48038 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.1
  have e_769_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_10
  simp only [← c48036, ← c48037, ← c48038] at e_769_10
  have hr := e_769_10
  linear_combination hr

theorem publicBatchWrapper86_f11638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 47) = a (.wire 56 59) * a (.virt 10884) := by
  have c48039 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.1
  have c48040 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.1
  have c48041 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.1
  have e_769_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_11
  simp only [← c48039, ← c48040, ← c48041] at e_769_11
  have hr := e_769_11
  linear_combination hr

theorem publicBatchWrapper86_f11639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 51) = a (.wire 56 59) * a (.virt 10885) := by
  have c48042 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48043 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48044 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_12
  simp only [← c48042, ← c48043, ← c48044] at e_769_12
  have hr := e_769_12
  linear_combination hr

theorem publicBatchWrapper86_f11640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 55) = a (.wire 56 59) * a (.virt 10886) := by
  have c48045 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48046 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48047 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_13
  simp only [← c48045, ← c48046, ← c48047] at e_769_13
  have hr := e_769_13
  linear_combination hr

theorem publicBatchWrapper86_f11641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 59) = a (.wire 56 59) * a (.virt 10887) := by
  have c48048 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48049 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48050 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_14
  simp only [← c48048, ← c48049, ← c48050] at e_769_14
  have hr := e_769_14
  linear_combination hr

theorem publicBatchWrapper86_f11642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 63) = a (.wire 56 59) * a (.virt 10888) := by
  have c48051 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48052 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48053 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_15
  simp only [← c48051, ← c48052, ← c48053] at e_769_15
  have hr := e_769_15
  linear_combination hr

theorem publicBatchWrapper86_f11643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 67) = a (.wire 56 59) * a (.virt 10889) := by
  have c48054 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48055 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48056 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_16
  simp only [← c48054, ← c48055, ← c48056] at e_769_16
  have hr := e_769_16
  linear_combination hr

theorem publicBatchWrapper86_f11644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 71) = a (.wire 56 59) * a (.virt 10890) := by
  have c48057 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48058 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48059 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_17
  simp only [← c48057, ← c48058, ← c48059] at e_769_17
  have hr := e_769_17
  linear_combination hr

theorem publicBatchWrapper86_f11645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 75) = a (.wire 56 59) * a (.virt 10891) := by
  have c48060 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48061 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48062 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_769_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_18
  simp only [← c48060, ← c48061, ← c48062] at e_769_18
  have hr := e_769_18
  linear_combination hr

theorem publicBatchWrapper86_f11646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 769 79) = a (.wire 56 59) * a (.virt 10892) := by
  have c48063 := (publicBatchWrapper86_copies1501 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48064 := (publicBatchWrapper86_copies1502 a h).1
  have c48065 := (publicBatchWrapper86_copies1502 a h).2.1
  have e_769_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row769 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_769_19
  simp only [← c48063, ← c48064, ← c48065] at e_769_19
  have hr := e_769_19
  linear_combination hr

theorem publicBatchWrapper86_f11647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 3) = a (.wire 56 59) * a (.virt 10893) := by
  have c48066 := (publicBatchWrapper86_copies1502 a h).2.2.1
  have c48067 := (publicBatchWrapper86_copies1502 a h).2.2.2.1
  have c48068 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.1
  have e_770_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_0
  simp only [← c48066, ← c48067, ← c48068] at e_770_0
  have hr := e_770_0
  linear_combination hr

theorem publicBatchWrapper86_f11648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 7) = a (.wire 56 59) * a (.virt 10894) := by
  have c48069 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.1
  have c48070 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.1
  have c48071 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.1
  have e_770_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_1
  simp only [← c48069, ← c48070, ← c48071] at e_770_1
  have hr := e_770_1
  linear_combination hr

theorem publicBatchWrapper86_f11649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 11) = a (.wire 56 59) * a (.virt 10895) := by
  have c48072 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.1
  have c48073 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.1
  have c48074 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_770_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_2
  simp only [← c48072, ← c48073, ← c48074] at e_770_2
  have hr := e_770_2
  linear_combination hr

theorem publicBatchWrapper86_f11650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 15) = a (.wire 56 59) * a (.virt 10896) := by
  have c48075 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48076 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48077 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_3
  simp only [← c48075, ← c48076, ← c48077] at e_770_3
  have hr := e_770_3
  linear_combination hr

theorem publicBatchWrapper86_f11651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 19) = a (.wire 56 59) * a (.virt 10897) := by
  have c48078 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48079 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48080 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_4
  simp only [← c48078, ← c48079, ← c48080] at e_770_4
  have hr := e_770_4
  linear_combination hr

theorem publicBatchWrapper86_f11652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 23) = a (.wire 56 59) * a (.virt 10898) := by
  have c48081 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48082 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48083 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_5
  simp only [← c48081, ← c48082, ← c48083] at e_770_5
  have hr := e_770_5
  linear_combination hr

theorem publicBatchWrapper86_f11653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 27) = a (.wire 56 59) * a (.virt 10899) := by
  have c48084 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48085 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48086 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_6
  simp only [← c48084, ← c48085, ← c48086] at e_770_6
  have hr := e_770_6
  linear_combination hr

theorem publicBatchWrapper86_f11654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 31) = a (.wire 56 59) * a (.virt 10900) := by
  have c48087 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48088 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48089 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_7
  simp only [← c48087, ← c48088, ← c48089] at e_770_7
  have hr := e_770_7
  linear_combination hr

theorem publicBatchWrapper86_f11655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 35) = a (.wire 56 59) * a (.virt 10901) := by
  have c48090 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48091 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48092 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_8
  simp only [← c48090, ← c48091, ← c48092] at e_770_8
  have hr := e_770_8
  linear_combination hr

theorem publicBatchWrapper86_f11656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 39) = a (.wire 56 59) * a (.virt 10902) := by
  have c48093 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48094 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48095 := (publicBatchWrapper86_copies1502 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_770_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_9
  simp only [← c48093, ← c48094, ← c48095] at e_770_9
  have hr := e_770_9
  linear_combination hr

theorem publicBatchWrapper86_f11657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 43) = a (.wire 56 59) * a (.virt 10903) := by
  have c48096 := (publicBatchWrapper86_copies1503 a h).1
  have c48097 := (publicBatchWrapper86_copies1503 a h).2.1
  have c48098 := (publicBatchWrapper86_copies1503 a h).2.2.1
  have e_770_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_10
  simp only [← c48096, ← c48097, ← c48098] at e_770_10
  have hr := e_770_10
  linear_combination hr

theorem publicBatchWrapper86_f11658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 47) = a (.wire 56 59) * a (.virt 10904) := by
  have c48099 := (publicBatchWrapper86_copies1503 a h).2.2.2.1
  have c48100 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.1
  have c48101 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.1
  have e_770_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_11
  simp only [← c48099, ← c48100, ← c48101] at e_770_11
  have hr := e_770_11
  linear_combination hr

theorem publicBatchWrapper86_f11659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 51) = a (.wire 56 59) * a (.virt 10905) := by
  have c48102 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.1
  have c48103 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.1
  have c48104 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.1
  have e_770_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_12
  simp only [← c48102, ← c48103, ← c48104] at e_770_12
  have hr := e_770_12
  linear_combination hr

theorem publicBatchWrapper86_f11660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 55) = a (.wire 56 59) * a (.virt 10906) := by
  have c48105 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.1
  have c48106 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48107 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_13
  simp only [← c48105, ← c48106, ← c48107] at e_770_13
  have hr := e_770_13
  linear_combination hr

theorem publicBatchWrapper86_f11661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 59) = a (.wire 56 59) * a (.virt 10907) := by
  have c48108 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48109 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48110 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_14
  simp only [← c48108, ← c48109, ← c48110] at e_770_14
  have hr := e_770_14
  linear_combination hr

theorem publicBatchWrapper86_f11662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 63) = a (.wire 56 59) * a (.virt 10908) := by
  have c48111 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48112 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48113 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_15
  simp only [← c48111, ← c48112, ← c48113] at e_770_15
  have hr := e_770_15
  linear_combination hr

theorem publicBatchWrapper86_f11663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 67) = a (.wire 56 59) * a (.virt 10909) := by
  have c48114 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48115 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48116 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_16
  simp only [← c48114, ← c48115, ← c48116] at e_770_16
  have hr := e_770_16
  linear_combination hr

theorem publicBatchWrapper86_f11664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 71) = a (.wire 56 59) * a (.virt 10910) := by
  have c48117 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48118 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48119 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_17
  simp only [← c48117, ← c48118, ← c48119] at e_770_17
  have hr := e_770_17
  linear_combination hr

theorem publicBatchWrapper86_f11665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 75) = a (.wire 56 59) * a (.virt 10911) := by
  have c48120 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48121 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48122 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_18
  simp only [← c48120, ← c48121, ← c48122] at e_770_18
  have hr := e_770_18
  linear_combination hr

theorem publicBatchWrapper86_f11666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 770 79) = a (.wire 56 59) * a (.virt 10912) := by
  have c48123 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48124 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48125 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_770_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row770 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_770_19
  simp only [← c48123, ← c48124, ← c48125] at e_770_19
  have hr := e_770_19
  linear_combination hr

theorem publicBatchWrapper86_f11667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 3) = a (.wire 56 59) * a (.virt 10913) := by
  have c48126 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48127 := (publicBatchWrapper86_copies1503 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48128 := (publicBatchWrapper86_copies1504 a h).1
  have e_771_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_0
  simp only [← c48126, ← c48127, ← c48128] at e_771_0
  have hr := e_771_0
  linear_combination hr

theorem publicBatchWrapper86_f11668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 7) = a (.wire 56 59) * a (.virt 10914) := by
  have c48129 := (publicBatchWrapper86_copies1504 a h).2.1
  have c48130 := (publicBatchWrapper86_copies1504 a h).2.2.1
  have c48131 := (publicBatchWrapper86_copies1504 a h).2.2.2.1
  have e_771_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_1
  simp only [← c48129, ← c48130, ← c48131] at e_771_1
  have hr := e_771_1
  linear_combination hr

theorem publicBatchWrapper86_f11669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 11) = a (.wire 56 59) * a (.virt 10915) := by
  have c48132 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.1
  have c48133 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.1
  have c48134 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.1
  have e_771_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_2
  simp only [← c48132, ← c48133, ← c48134] at e_771_2
  have hr := e_771_2
  linear_combination hr

theorem publicBatchWrapper86_f11670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 15) = a (.wire 56 59) * a (.virt 10916) := by
  have c48135 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.1
  have c48136 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.1
  have c48137 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.1
  have e_771_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_3
  simp only [← c48135, ← c48136, ← c48137] at e_771_3
  have hr := e_771_3
  linear_combination hr

theorem publicBatchWrapper86_f11671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 19) = a (.wire 56 59) * a (.virt 10917) := by
  have c48138 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48139 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48140 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_4
  simp only [← c48138, ← c48139, ← c48140] at e_771_4
  have hr := e_771_4
  linear_combination hr

theorem publicBatchWrapper86_f11672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 23) = a (.wire 56 59) * a (.virt 10918) := by
  have c48141 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48142 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48143 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_5
  simp only [← c48141, ← c48142, ← c48143] at e_771_5
  have hr := e_771_5
  linear_combination hr

theorem publicBatchWrapper86_f11673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 27) = a (.wire 56 59) * a (.virt 10919) := by
  have c48144 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48145 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48146 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_6
  simp only [← c48144, ← c48145, ← c48146] at e_771_6
  have hr := e_771_6
  linear_combination hr

theorem publicBatchWrapper86_f11674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 31) = a (.wire 56 59) * a (.virt 10920) := by
  have c48147 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48148 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48149 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_7
  simp only [← c48147, ← c48148, ← c48149] at e_771_7
  have hr := e_771_7
  linear_combination hr

theorem publicBatchWrapper86_f11675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 35) = a (.wire 56 59) * a (.virt 10921) := by
  have c48150 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48151 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48152 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_8
  simp only [← c48150, ← c48151, ← c48152] at e_771_8
  have hr := e_771_8
  linear_combination hr

theorem publicBatchWrapper86_f11676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 39) = a (.wire 56 59) * a (.virt 10922) := by
  have c48153 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48154 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48155 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_9
  simp only [← c48153, ← c48154, ← c48155] at e_771_9
  have hr := e_771_9
  linear_combination hr

theorem publicBatchWrapper86_f11677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 43) = a (.wire 56 59) * a (.virt 10923) := by
  have c48156 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48157 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48158 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_10
  simp only [← c48156, ← c48157, ← c48158] at e_771_10
  have hr := e_771_10
  linear_combination hr

theorem publicBatchWrapper86_f11678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 47) = a (.wire 56 59) * a (.virt 10924) := by
  have c48159 := (publicBatchWrapper86_copies1504 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48160 := (publicBatchWrapper86_copies1505 a h).1
  have c48161 := (publicBatchWrapper86_copies1505 a h).2.1
  have e_771_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_11
  simp only [← c48159, ← c48160, ← c48161] at e_771_11
  have hr := e_771_11
  linear_combination hr

theorem publicBatchWrapper86_f11679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 51) = a (.wire 56 59) * a (.virt 10925) := by
  have c48162 := (publicBatchWrapper86_copies1505 a h).2.2.1
  have c48163 := (publicBatchWrapper86_copies1505 a h).2.2.2.1
  have c48164 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.1
  have e_771_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_12
  simp only [← c48162, ← c48163, ← c48164] at e_771_12
  have hr := e_771_12
  linear_combination hr

theorem publicBatchWrapper86_f11680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 55) = a (.wire 56 59) * a (.virt 10926) := by
  have c48165 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.1
  have c48166 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.1
  have c48167 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.1
  have e_771_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_13
  simp only [← c48165, ← c48166, ← c48167] at e_771_13
  have hr := e_771_13
  linear_combination hr

theorem publicBatchWrapper86_f11681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 59) = a (.wire 56 59) * a (.virt 10927) := by
  have c48168 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.1
  have c48169 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.1
  have c48170 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_771_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_14
  simp only [← c48168, ← c48169, ← c48170] at e_771_14
  have hr := e_771_14
  linear_combination hr

theorem publicBatchWrapper86_f11682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 63) = a (.wire 56 59) * a (.virt 10928) := by
  have c48171 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48172 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48173 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_15
  simp only [← c48171, ← c48172, ← c48173] at e_771_15
  have hr := e_771_15
  linear_combination hr

theorem publicBatchWrapper86_f11683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 67) = a (.wire 56 59) * a (.virt 10929) := by
  have c48174 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48175 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48176 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_16
  simp only [← c48174, ← c48175, ← c48176] at e_771_16
  have hr := e_771_16
  linear_combination hr

theorem publicBatchWrapper86_f11684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 71) = a (.wire 56 59) * a (.virt 10930) := by
  have c48177 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48178 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48179 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_17
  simp only [← c48177, ← c48178, ← c48179] at e_771_17
  have hr := e_771_17
  linear_combination hr

theorem publicBatchWrapper86_f11685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 75) = a (.wire 56 59) * a (.virt 10931) := by
  have c48180 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48181 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48182 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_18
  simp only [← c48180, ← c48181, ← c48182] at e_771_18
  have hr := e_771_18
  linear_combination hr

theorem publicBatchWrapper86_f11686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 771 79) = a (.wire 56 59) * a (.virt 10932) := by
  have c48183 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48184 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48185 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_771_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row771 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_771_19
  simp only [← c48183, ← c48184, ← c48185] at e_771_19
  have hr := e_771_19
  linear_combination hr

theorem publicBatchWrapper86_f11687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 3) = a (.wire 56 59) * a (.virt 10933) := by
  have c48186 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48187 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48188 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_0
  simp only [← c48186, ← c48187, ← c48188] at e_772_0
  have hr := e_772_0
  linear_combination hr

theorem publicBatchWrapper86_f11688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 7) = a (.wire 56 59) * a (.virt 10934) := by
  have c48189 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48190 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48191 := (publicBatchWrapper86_copies1505 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_772_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_1
  simp only [← c48189, ← c48190, ← c48191] at e_772_1
  have hr := e_772_1
  linear_combination hr

theorem publicBatchWrapper86_f11689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 11) = a (.wire 56 59) * a (.virt 10935) := by
  have c48192 := (publicBatchWrapper86_copies1506 a h).1
  have c48193 := (publicBatchWrapper86_copies1506 a h).2.1
  have c48194 := (publicBatchWrapper86_copies1506 a h).2.2.1
  have e_772_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_2
  simp only [← c48192, ← c48193, ← c48194] at e_772_2
  have hr := e_772_2
  linear_combination hr

theorem publicBatchWrapper86_f11690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 15) = a (.wire 56 59) * a (.virt 10936) := by
  have c48195 := (publicBatchWrapper86_copies1506 a h).2.2.2.1
  have c48196 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.1
  have c48197 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.1
  have e_772_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_3
  simp only [← c48195, ← c48196, ← c48197] at e_772_3
  have hr := e_772_3
  linear_combination hr

theorem publicBatchWrapper86_f11691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 19) = a (.wire 56 59) * a (.virt 10937) := by
  have c48198 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.1
  have c48199 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.1
  have c48200 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.1
  have e_772_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_4
  simp only [← c48198, ← c48199, ← c48200] at e_772_4
  have hr := e_772_4
  linear_combination hr

theorem publicBatchWrapper86_f11692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 23) = a (.wire 56 59) * a (.virt 10938) := by
  have c48201 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.1
  have c48202 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48203 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_5
  simp only [← c48201, ← c48202, ← c48203] at e_772_5
  have hr := e_772_5
  linear_combination hr

theorem publicBatchWrapper86_f11693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 27) = a (.wire 56 59) * a (.virt 10939) := by
  have c48204 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48205 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48206 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_6
  simp only [← c48204, ← c48205, ← c48206] at e_772_6
  have hr := e_772_6
  linear_combination hr

theorem publicBatchWrapper86_f11694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 31) = a (.wire 56 59) * a (.virt 10940) := by
  have c48207 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48208 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48209 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_7
  simp only [← c48207, ← c48208, ← c48209] at e_772_7
  have hr := e_772_7
  linear_combination hr

theorem publicBatchWrapper86_f11695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 35) = a (.wire 56 59) * a (.virt 10941) := by
  have c48210 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48211 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48212 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_8
  simp only [← c48210, ← c48211, ← c48212] at e_772_8
  have hr := e_772_8
  linear_combination hr

theorem publicBatchWrapper86_f11696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 39) = a (.wire 56 59) * a (.virt 10942) := by
  have c48213 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48214 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48215 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_9
  simp only [← c48213, ← c48214, ← c48215] at e_772_9
  have hr := e_772_9
  linear_combination hr

theorem publicBatchWrapper86_f11697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 43) = a (.wire 56 59) * a (.virt 10943) := by
  have c48216 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48217 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48218 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_10
  simp only [← c48216, ← c48217, ← c48218] at e_772_10
  have hr := e_772_10
  linear_combination hr

theorem publicBatchWrapper86_f11698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 47) = a (.wire 56 59) * a (.virt 10944) := by
  have c48219 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48220 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48221 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_11
  simp only [← c48219, ← c48220, ← c48221] at e_772_11
  have hr := e_772_11
  linear_combination hr

theorem publicBatchWrapper86_f11699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 51) = a (.wire 56 59) * a (.virt 10945) := by
  have c48222 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48223 := (publicBatchWrapper86_copies1506 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48224 := (publicBatchWrapper86_copies1507 a h).1
  have e_772_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_12
  simp only [← c48222, ← c48223, ← c48224] at e_772_12
  have hr := e_772_12
  linear_combination hr

theorem publicBatchWrapper86_f11700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 55) = a (.wire 56 59) * a (.virt 10946) := by
  have c48225 := (publicBatchWrapper86_copies1507 a h).2.1
  have c48226 := (publicBatchWrapper86_copies1507 a h).2.2.1
  have c48227 := (publicBatchWrapper86_copies1507 a h).2.2.2.1
  have e_772_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_13
  simp only [← c48225, ← c48226, ← c48227] at e_772_13
  have hr := e_772_13
  linear_combination hr

theorem publicBatchWrapper86_f11701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 59) = a (.wire 56 59) * a (.virt 10947) := by
  have c48228 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.1
  have c48229 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.1
  have c48230 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.1
  have e_772_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_14
  simp only [← c48228, ← c48229, ← c48230] at e_772_14
  have hr := e_772_14
  linear_combination hr

theorem publicBatchWrapper86_f11702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 63) = a (.wire 56 59) * a (.virt 10948) := by
  have c48231 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.1
  have c48232 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.1
  have c48233 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.1
  have e_772_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_15
  simp only [← c48231, ← c48232, ← c48233] at e_772_15
  have hr := e_772_15
  linear_combination hr

theorem publicBatchWrapper86_f11703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 67) = a (.wire 56 59) * a (.virt 10949) := by
  have c48234 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48235 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48236 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_16
  simp only [← c48234, ← c48235, ← c48236] at e_772_16
  have hr := e_772_16
  linear_combination hr

theorem publicBatchWrapper86_f11704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 71) = a (.wire 56 59) * a (.virt 10950) := by
  have c48237 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48238 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48239 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_17
  simp only [← c48237, ← c48238, ← c48239] at e_772_17
  have hr := e_772_17
  linear_combination hr

theorem publicBatchWrapper86_f11705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 75) = a (.wire 56 59) * a (.virt 10951) := by
  have c48240 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48241 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48242 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_18
  simp only [← c48240, ← c48241, ← c48242] at e_772_18
  have hr := e_772_18
  linear_combination hr

theorem publicBatchWrapper86_f11706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 772 79) = a (.wire 56 59) * a (.virt 10952) := by
  have c48243 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48244 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48245 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_772_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row772 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_772_19
  simp only [← c48243, ← c48244, ← c48245] at e_772_19
  have hr := e_772_19
  linear_combination hr

theorem publicBatchWrapper86_f11707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 3) = a (.wire 56 59) * a (.virt 10953) := by
  have c48246 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48247 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48248 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_0
  simp only [← c48246, ← c48247, ← c48248] at e_773_0
  have hr := e_773_0
  linear_combination hr

theorem publicBatchWrapper86_f11708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 7) = a (.wire 56 59) * a (.virt 10954) := by
  have c48249 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48250 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48251 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_1
  simp only [← c48249, ← c48250, ← c48251] at e_773_1
  have hr := e_773_1
  linear_combination hr

theorem publicBatchWrapper86_f11709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 11) = a (.wire 56 59) * a (.virt 10955) := by
  have c48252 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48253 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48254 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_2
  simp only [← c48252, ← c48253, ← c48254] at e_773_2
  have hr := e_773_2
  linear_combination hr

theorem publicBatchWrapper86_f11710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 15) = a (.wire 56 59) * a (.virt 10956) := by
  have c48255 := (publicBatchWrapper86_copies1507 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48256 := (publicBatchWrapper86_copies1508 a h).1
  have c48257 := (publicBatchWrapper86_copies1508 a h).2.1
  have e_773_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_3
  simp only [← c48255, ← c48256, ← c48257] at e_773_3
  have hr := e_773_3
  linear_combination hr

theorem publicBatchWrapper86_f11711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 19) = a (.wire 56 59) * a (.virt 10957) := by
  have c48258 := (publicBatchWrapper86_copies1508 a h).2.2.1
  have c48259 := (publicBatchWrapper86_copies1508 a h).2.2.2.1
  have c48260 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.1
  have e_773_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_4
  simp only [← c48258, ← c48259, ← c48260] at e_773_4
  have hr := e_773_4
  linear_combination hr

theorem publicBatchWrapper86_f11712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 23) = a (.wire 56 59) * a (.virt 10958) := by
  have c48261 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.1
  have c48262 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.1
  have c48263 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.1
  have e_773_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_5
  simp only [← c48261, ← c48262, ← c48263] at e_773_5
  have hr := e_773_5
  linear_combination hr

theorem publicBatchWrapper86_f11713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 27) = a (.wire 56 59) * a (.virt 10959) := by
  have c48264 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.1
  have c48265 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.1
  have c48266 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_773_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_6
  simp only [← c48264, ← c48265, ← c48266] at e_773_6
  have hr := e_773_6
  linear_combination hr

theorem publicBatchWrapper86_f11714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 31) = a (.wire 56 59) * a (.virt 10960) := by
  have c48267 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48268 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48269 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_7
  simp only [← c48267, ← c48268, ← c48269] at e_773_7
  have hr := e_773_7
  linear_combination hr

theorem publicBatchWrapper86_f11715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 35) = a (.wire 56 59) * a (.virt 10961) := by
  have c48270 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48271 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48272 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_8
  simp only [← c48270, ← c48271, ← c48272] at e_773_8
  have hr := e_773_8
  linear_combination hr

theorem publicBatchWrapper86_f11716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 39) = a (.wire 56 59) * a (.virt 10962) := by
  have c48273 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48274 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48275 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_9
  simp only [← c48273, ← c48274, ← c48275] at e_773_9
  have hr := e_773_9
  linear_combination hr

theorem publicBatchWrapper86_f11717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 43) = a (.wire 56 59) * a (.virt 10963) := by
  have c48276 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48277 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48278 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_10
  simp only [← c48276, ← c48277, ← c48278] at e_773_10
  have hr := e_773_10
  linear_combination hr

theorem publicBatchWrapper86_f11718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 47) = a (.wire 56 59) * a (.virt 10964) := by
  have c48279 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48280 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48281 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_11
  simp only [← c48279, ← c48280, ← c48281] at e_773_11
  have hr := e_773_11
  linear_combination hr

theorem publicBatchWrapper86_f11719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 51) = a (.wire 56 59) * a (.virt 10965) := by
  have c48282 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48283 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48284 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_12
  simp only [← c48282, ← c48283, ← c48284] at e_773_12
  have hr := e_773_12
  linear_combination hr

theorem publicBatchWrapper86_f11720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 55) = a (.wire 56 59) * a (.virt 10966) := by
  have c48285 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48286 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48287 := (publicBatchWrapper86_copies1508 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_773_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_13
  simp only [← c48285, ← c48286, ← c48287] at e_773_13
  have hr := e_773_13
  linear_combination hr

theorem publicBatchWrapper86_f11721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 59) = a (.wire 56 59) * a (.virt 10967) := by
  have c48288 := (publicBatchWrapper86_copies1509 a h).1
  have c48289 := (publicBatchWrapper86_copies1509 a h).2.1
  have c48290 := (publicBatchWrapper86_copies1509 a h).2.2.1
  have e_773_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_14
  simp only [← c48288, ← c48289, ← c48290] at e_773_14
  have hr := e_773_14
  linear_combination hr

theorem publicBatchWrapper86_f11722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 63) = a (.wire 56 59) * a (.virt 10968) := by
  have c48291 := (publicBatchWrapper86_copies1509 a h).2.2.2.1
  have c48292 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.1
  have c48293 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.1
  have e_773_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_15
  simp only [← c48291, ← c48292, ← c48293] at e_773_15
  have hr := e_773_15
  linear_combination hr

theorem publicBatchWrapper86_f11723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 67) = a (.wire 56 59) * a (.virt 10969) := by
  have c48294 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.1
  have c48295 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.1
  have c48296 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.1
  have e_773_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_16
  simp only [← c48294, ← c48295, ← c48296] at e_773_16
  have hr := e_773_16
  linear_combination hr

theorem publicBatchWrapper86_f11724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 71) = a (.wire 58 15) * a (.virt 11010) := by
  have c48297 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.1
  have c48298 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48299 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_17
  simp only [← c48297, ← c48298, ← c48299] at e_773_17
  have hr := e_773_17
  linear_combination hr

theorem publicBatchWrapper86_f11725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 75) = a (.wire 58 15) * a (.virt 11011) := by
  have c48300 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48301 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48302 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_18
  simp only [← c48300, ← c48301, ← c48302] at e_773_18
  have hr := e_773_18
  linear_combination hr

theorem publicBatchWrapper86_f11726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 773 79) = a (.wire 58 15) * a (.virt 11012) := by
  have c48303 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48304 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48305 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_773_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row773 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_773_19
  simp only [← c48303, ← c48304, ← c48305] at e_773_19
  have hr := e_773_19
  linear_combination hr

theorem publicBatchWrapper86_f11727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 3) = a (.wire 58 15) * a (.virt 11013) := by
  have c48306 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48307 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48308 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_0
  simp only [← c48306, ← c48307, ← c48308] at e_774_0
  have hr := e_774_0
  linear_combination hr

theorem publicBatchWrapper86_f11728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 7) = a (.wire 58 15) * a (.virt 11014) := by
  have c48309 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48310 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48311 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_1
  simp only [← c48309, ← c48310, ← c48311] at e_774_1
  have hr := e_774_1
  linear_combination hr

theorem publicBatchWrapper86_f11729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 11) = a (.wire 58 15) * a (.virt 11015) := by
  have c48312 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48313 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48314 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_2
  simp only [← c48312, ← c48313, ← c48314] at e_774_2
  have hr := e_774_2
  linear_combination hr

theorem publicBatchWrapper86_f11730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 15) = a (.wire 58 15) * a (.virt 11016) := by
  have c48315 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48316 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48317 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_3
  simp only [← c48315, ← c48316, ← c48317] at e_774_3
  have hr := e_774_3
  linear_combination hr

theorem publicBatchWrapper86_f11731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 19) = a (.wire 58 15) * a (.virt 11017) := by
  have c48318 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48319 := (publicBatchWrapper86_copies1509 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48320 := (publicBatchWrapper86_copies1510 a h).1
  have e_774_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_4
  simp only [← c48318, ← c48319, ← c48320] at e_774_4
  have hr := e_774_4
  linear_combination hr

theorem publicBatchWrapper86_f11732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 23) = a (.wire 58 15) * a (.virt 11018) := by
  have c48321 := (publicBatchWrapper86_copies1510 a h).2.1
  have c48322 := (publicBatchWrapper86_copies1510 a h).2.2.1
  have c48323 := (publicBatchWrapper86_copies1510 a h).2.2.2.1
  have e_774_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_5
  simp only [← c48321, ← c48322, ← c48323] at e_774_5
  have hr := e_774_5
  linear_combination hr

theorem publicBatchWrapper86_f11733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 27) = a (.wire 58 15) * a (.virt 11019) := by
  have c48324 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.1
  have c48325 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.1
  have c48326 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.1
  have e_774_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_6
  simp only [← c48324, ← c48325, ← c48326] at e_774_6
  have hr := e_774_6
  linear_combination hr

theorem publicBatchWrapper86_f11734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 31) = a (.wire 58 15) * a (.virt 11020) := by
  have c48327 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.1
  have c48328 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.1
  have c48329 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.1
  have e_774_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_7
  simp only [← c48327, ← c48328, ← c48329] at e_774_7
  have hr := e_774_7
  linear_combination hr

theorem publicBatchWrapper86_f11735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 35) = a (.wire 58 15) * a (.virt 11021) := by
  have c48330 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48331 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48332 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_8
  simp only [← c48330, ← c48331, ← c48332] at e_774_8
  have hr := e_774_8
  linear_combination hr

theorem publicBatchWrapper86_f11736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 39) = a (.wire 58 15) * a (.virt 11022) := by
  have c48333 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48334 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48335 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_9
  simp only [← c48333, ← c48334, ← c48335] at e_774_9
  have hr := e_774_9
  linear_combination hr

theorem publicBatchWrapper86_f11737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 43) = a (.wire 58 15) * a (.virt 11023) := by
  have c48336 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48337 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48338 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_10
  simp only [← c48336, ← c48337, ← c48338] at e_774_10
  have hr := e_774_10
  linear_combination hr

theorem publicBatchWrapper86_f11738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 47) = a (.wire 58 15) * a (.virt 11024) := by
  have c48339 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48340 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48341 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_11
  simp only [← c48339, ← c48340, ← c48341] at e_774_11
  have hr := e_774_11
  linear_combination hr

theorem publicBatchWrapper86_f11739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 51) = a (.wire 58 15) * a (.virt 11025) := by
  have c48342 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48343 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48344 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_12
  simp only [← c48342, ← c48343, ← c48344] at e_774_12
  have hr := e_774_12
  linear_combination hr

theorem publicBatchWrapper86_f11740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 55) = a (.wire 58 15) * a (.virt 11026) := by
  have c48345 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48346 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48347 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_13
  simp only [← c48345, ← c48346, ← c48347] at e_774_13
  have hr := e_774_13
  linear_combination hr

theorem publicBatchWrapper86_f11741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 59) = a (.wire 58 15) * a (.virt 11027) := by
  have c48348 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48349 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48350 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_14
  simp only [← c48348, ← c48349, ← c48350] at e_774_14
  have hr := e_774_14
  linear_combination hr

theorem publicBatchWrapper86_f11742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 63) = a (.wire 58 15) * a (.virt 11028) := by
  have c48351 := (publicBatchWrapper86_copies1510 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48352 := (publicBatchWrapper86_copies1511 a h).1
  have c48353 := (publicBatchWrapper86_copies1511 a h).2.1
  have e_774_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_15
  simp only [← c48351, ← c48352, ← c48353] at e_774_15
  have hr := e_774_15
  linear_combination hr

theorem publicBatchWrapper86_f11743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 67) = a (.wire 58 15) * a (.virt 11029) := by
  have c48354 := (publicBatchWrapper86_copies1511 a h).2.2.1
  have c48355 := (publicBatchWrapper86_copies1511 a h).2.2.2.1
  have c48356 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.1
  have e_774_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_16
  simp only [← c48354, ← c48355, ← c48356] at e_774_16
  have hr := e_774_16
  linear_combination hr

theorem publicBatchWrapper86_f11744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 71) = a (.wire 58 15) * a (.virt 11030) := by
  have c48357 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.1
  have c48358 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.1
  have c48359 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.1
  have e_774_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_17
  simp only [← c48357, ← c48358, ← c48359] at e_774_17
  have hr := e_774_17
  linear_combination hr

theorem publicBatchWrapper86_f11745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 75) = a (.wire 58 15) * a (.virt 11031) := by
  have c48360 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.1
  have c48361 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.1
  have c48362 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_774_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_18
  simp only [← c48360, ← c48361, ← c48362] at e_774_18
  have hr := e_774_18
  linear_combination hr

theorem publicBatchWrapper86_f11746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 774 79) = a (.wire 58 15) * a (.virt 11032) := by
  have c48363 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48364 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48365 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_774_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row774 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_774_19
  simp only [← c48363, ← c48364, ← c48365] at e_774_19
  have hr := e_774_19
  linear_combination hr

theorem publicBatchWrapper86_f11747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 3) = a (.wire 58 15) * a (.virt 11033) := by
  have c48366 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48367 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48368 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_0
  simp only [← c48366, ← c48367, ← c48368] at e_775_0
  have hr := e_775_0
  linear_combination hr

theorem publicBatchWrapper86_f11748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 7) = a (.wire 58 15) * a (.virt 11034) := by
  have c48369 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48370 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48371 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_1
  simp only [← c48369, ← c48370, ← c48371] at e_775_1
  have hr := e_775_1
  linear_combination hr

theorem publicBatchWrapper86_f11749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 11) = a (.wire 58 15) * a (.virt 11035) := by
  have c48372 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48373 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48374 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_2
  simp only [← c48372, ← c48373, ← c48374] at e_775_2
  have hr := e_775_2
  linear_combination hr

theorem publicBatchWrapper86_f11750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 15) = a (.wire 58 15) * a (.virt 11036) := by
  have c48375 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48376 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48377 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_3
  simp only [← c48375, ← c48376, ← c48377] at e_775_3
  have hr := e_775_3
  linear_combination hr

theorem publicBatchWrapper86_f11751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 19) = a (.wire 58 15) * a (.virt 11037) := by
  have c48378 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48379 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48380 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_4
  simp only [← c48378, ← c48379, ← c48380] at e_775_4
  have hr := e_775_4
  linear_combination hr

theorem publicBatchWrapper86_f11752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 23) = a (.wire 58 15) * a (.virt 11038) := by
  have c48381 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48382 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48383 := (publicBatchWrapper86_copies1511 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_775_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_5
  simp only [← c48381, ← c48382, ← c48383] at e_775_5
  have hr := e_775_5
  linear_combination hr

theorem publicBatchWrapper86_f11753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 27) = a (.wire 58 15) * a (.virt 11039) := by
  have c48384 := (publicBatchWrapper86_copies1512 a h).1
  have c48385 := (publicBatchWrapper86_copies1512 a h).2.1
  have c48386 := (publicBatchWrapper86_copies1512 a h).2.2.1
  have e_775_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_6
  simp only [← c48384, ← c48385, ← c48386] at e_775_6
  have hr := e_775_6
  linear_combination hr

theorem publicBatchWrapper86_f11754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 31) = a (.wire 58 15) * a (.virt 11040) := by
  have c48387 := (publicBatchWrapper86_copies1512 a h).2.2.2.1
  have c48388 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.1
  have c48389 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.1
  have e_775_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_7
  simp only [← c48387, ← c48388, ← c48389] at e_775_7
  have hr := e_775_7
  linear_combination hr

theorem publicBatchWrapper86_f11755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 35) = a (.wire 58 15) * a (.virt 11041) := by
  have c48390 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.1
  have c48391 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.1
  have c48392 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.1
  have e_775_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_8
  simp only [← c48390, ← c48391, ← c48392] at e_775_8
  have hr := e_775_8
  linear_combination hr

theorem publicBatchWrapper86_f11756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 39) = a (.wire 58 15) * a (.virt 11042) := by
  have c48393 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.1
  have c48394 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48395 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_9
  simp only [← c48393, ← c48394, ← c48395] at e_775_9
  have hr := e_775_9
  linear_combination hr

theorem publicBatchWrapper86_f11757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 43) = a (.wire 58 15) * a (.virt 11043) := by
  have c48396 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48397 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48398 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_10
  simp only [← c48396, ← c48397, ← c48398] at e_775_10
  have hr := e_775_10
  linear_combination hr

theorem publicBatchWrapper86_f11758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 47) = a (.wire 58 15) * a (.virt 11044) := by
  have c48399 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48400 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48401 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_11
  simp only [← c48399, ← c48400, ← c48401] at e_775_11
  have hr := e_775_11
  linear_combination hr

theorem publicBatchWrapper86_f11759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 51) = a (.wire 58 15) * a (.virt 11045) := by
  have c48402 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48403 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48404 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_12
  simp only [← c48402, ← c48403, ← c48404] at e_775_12
  have hr := e_775_12
  linear_combination hr

theorem publicBatchWrapper86_f11760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 55) = a (.wire 58 15) * a (.virt 11046) := by
  have c48405 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48406 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48407 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_13
  simp only [← c48405, ← c48406, ← c48407] at e_775_13
  have hr := e_775_13
  linear_combination hr

theorem publicBatchWrapper86_f11761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 59) = a (.wire 58 15) * a (.virt 11047) := by
  have c48408 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48409 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48410 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_14
  simp only [← c48408, ← c48409, ← c48410] at e_775_14
  have hr := e_775_14
  linear_combination hr

theorem publicBatchWrapper86_f11762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 63) = a (.wire 58 15) * a (.virt 11048) := by
  have c48411 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48412 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48413 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_775_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_15
  simp only [← c48411, ← c48412, ← c48413] at e_775_15
  have hr := e_775_15
  linear_combination hr

theorem publicBatchWrapper86_f11763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 67) = a (.wire 58 15) * a (.virt 11049) := by
  have c48414 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48415 := (publicBatchWrapper86_copies1512 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48416 := (publicBatchWrapper86_copies1513 a h).1
  have e_775_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_16
  simp only [← c48414, ← c48415, ← c48416] at e_775_16
  have hr := e_775_16
  linear_combination hr

theorem publicBatchWrapper86_f11764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 71) = a (.wire 58 15) * a (.virt 11050) := by
  have c48417 := (publicBatchWrapper86_copies1513 a h).2.1
  have c48418 := (publicBatchWrapper86_copies1513 a h).2.2.1
  have c48419 := (publicBatchWrapper86_copies1513 a h).2.2.2.1
  have e_775_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_17
  simp only [← c48417, ← c48418, ← c48419] at e_775_17
  have hr := e_775_17
  linear_combination hr

theorem publicBatchWrapper86_f11765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 75) = a (.wire 58 15) * a (.virt 11051) := by
  have c48420 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.1
  have c48421 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.1
  have c48422 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.1
  have e_775_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_18
  simp only [← c48420, ← c48421, ← c48422] at e_775_18
  have hr := e_775_18
  linear_combination hr

theorem publicBatchWrapper86_f11766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 775 79) = a (.wire 58 15) * a (.virt 11052) := by
  have c48423 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.1
  have c48424 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.1
  have c48425 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.1
  have e_775_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row775 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_775_19
  simp only [← c48423, ← c48424, ← c48425] at e_775_19
  have hr := e_775_19
  linear_combination hr

theorem publicBatchWrapper86_f11767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 3) = a (.wire 58 15) * a (.virt 11053) := by
  have c48426 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48427 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48428 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_0
  simp only [← c48426, ← c48427, ← c48428] at e_776_0
  have hr := e_776_0
  linear_combination hr

theorem publicBatchWrapper86_f11768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 7) = a (.wire 58 15) * a (.virt 11054) := by
  have c48429 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48430 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48431 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_1
  simp only [← c48429, ← c48430, ← c48431] at e_776_1
  have hr := e_776_1
  linear_combination hr

theorem publicBatchWrapper86_f11769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 11) = a (.wire 58 15) * a (.virt 11055) := by
  have c48432 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48433 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48434 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_2
  simp only [← c48432, ← c48433, ← c48434] at e_776_2
  have hr := e_776_2
  linear_combination hr

theorem publicBatchWrapper86_f11770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 15) = a (.wire 58 15) * a (.virt 11056) := by
  have c48435 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48436 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48437 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_3
  simp only [← c48435, ← c48436, ← c48437] at e_776_3
  have hr := e_776_3
  linear_combination hr

theorem publicBatchWrapper86_f11771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 19) = a (.wire 58 15) * a (.virt 11057) := by
  have c48438 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48439 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48440 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_4
  simp only [← c48438, ← c48439, ← c48440] at e_776_4
  have hr := e_776_4
  linear_combination hr

theorem publicBatchWrapper86_f11772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 23) = a (.wire 58 15) * a (.virt 11058) := by
  have c48441 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48442 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48443 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_5
  simp only [← c48441, ← c48442, ← c48443] at e_776_5
  have hr := e_776_5
  linear_combination hr

theorem publicBatchWrapper86_f11773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 27) = a (.wire 58 15) * a (.virt 11059) := by
  have c48444 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48445 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48446 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_6
  simp only [← c48444, ← c48445, ← c48446] at e_776_6
  have hr := e_776_6
  linear_combination hr

theorem publicBatchWrapper86_f11774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 31) = a (.wire 58 15) * a (.virt 11060) := by
  have c48447 := (publicBatchWrapper86_copies1513 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48448 := (publicBatchWrapper86_copies1514 a h).1
  have c48449 := (publicBatchWrapper86_copies1514 a h).2.1
  have e_776_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_7
  simp only [← c48447, ← c48448, ← c48449] at e_776_7
  have hr := e_776_7
  linear_combination hr

theorem publicBatchWrapper86_f11775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 35) = a (.wire 58 15) * a (.virt 11061) := by
  have c48450 := (publicBatchWrapper86_copies1514 a h).2.2.1
  have c48451 := (publicBatchWrapper86_copies1514 a h).2.2.2.1
  have c48452 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.1
  have e_776_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_8
  simp only [← c48450, ← c48451, ← c48452] at e_776_8
  have hr := e_776_8
  linear_combination hr

theorem publicBatchWrapper86_f11776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 39) = a (.wire 58 15) * a (.virt 11062) := by
  have c48453 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.1
  have c48454 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.1
  have c48455 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.1
  have e_776_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_9
  simp only [← c48453, ← c48454, ← c48455] at e_776_9
  have hr := e_776_9
  linear_combination hr

theorem publicBatchWrapper86_f11777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 43) = a (.wire 58 15) * a (.virt 11063) := by
  have c48456 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.1
  have c48457 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.1
  have c48458 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_776_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_10
  simp only [← c48456, ← c48457, ← c48458] at e_776_10
  have hr := e_776_10
  linear_combination hr

theorem publicBatchWrapper86_f11778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 47) = a (.wire 58 15) * a (.virt 11064) := by
  have c48459 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48460 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48461 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_11
  simp only [← c48459, ← c48460, ← c48461] at e_776_11
  have hr := e_776_11
  linear_combination hr

theorem publicBatchWrapper86_f11779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 51) = a (.wire 58 15) * a (.virt 11065) := by
  have c48462 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48463 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48464 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_12
  simp only [← c48462, ← c48463, ← c48464] at e_776_12
  have hr := e_776_12
  linear_combination hr

theorem publicBatchWrapper86_f11780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 55) = a (.wire 58 15) * a (.virt 11066) := by
  have c48465 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48466 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48467 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_13
  simp only [← c48465, ← c48466, ← c48467] at e_776_13
  have hr := e_776_13
  linear_combination hr

theorem publicBatchWrapper86_f11781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 59) = a (.wire 58 15) * a (.virt 11067) := by
  have c48468 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48469 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48470 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_14
  simp only [← c48468, ← c48469, ← c48470] at e_776_14
  have hr := e_776_14
  linear_combination hr

theorem publicBatchWrapper86_f11782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 63) = a (.wire 58 15) * a (.virt 11068) := by
  have c48471 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48472 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48473 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_15
  simp only [← c48471, ← c48472, ← c48473] at e_776_15
  have hr := e_776_15
  linear_combination hr

theorem publicBatchWrapper86_f11783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 67) = a (.wire 58 15) * a (.virt 11069) := by
  have c48474 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48475 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48476 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_776_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_16
  simp only [← c48474, ← c48475, ← c48476] at e_776_16
  have hr := e_776_16
  linear_combination hr

theorem publicBatchWrapper86_f11784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 71) = a (.wire 58 15) * a (.virt 11070) := by
  have c48477 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48478 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48479 := (publicBatchWrapper86_copies1514 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_776_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_17
  simp only [← c48477, ← c48478, ← c48479] at e_776_17
  have hr := e_776_17
  linear_combination hr

theorem publicBatchWrapper86_f11785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 75) = a (.wire 58 15) * a (.virt 11071) := by
  have c48480 := (publicBatchWrapper86_copies1515 a h).1
  have c48481 := (publicBatchWrapper86_copies1515 a h).2.1
  have c48482 := (publicBatchWrapper86_copies1515 a h).2.2.1
  have e_776_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_18
  simp only [← c48480, ← c48481, ← c48482] at e_776_18
  have hr := e_776_18
  linear_combination hr

theorem publicBatchWrapper86_f11786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 776 79) = a (.wire 58 15) * a (.virt 11072) := by
  have c48483 := (publicBatchWrapper86_copies1515 a h).2.2.2.1
  have c48484 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.1
  have c48485 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.1
  have e_776_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row776 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_776_19
  simp only [← c48483, ← c48484, ← c48485] at e_776_19
  have hr := e_776_19
  linear_combination hr

theorem publicBatchWrapper86_f11787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 3) = a (.wire 58 15) * a (.virt 11073) := by
  have c48486 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.1
  have c48487 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.1
  have c48488 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.1
  have e_777_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_0
  simp only [← c48486, ← c48487, ← c48488] at e_777_0
  have hr := e_777_0
  linear_combination hr

theorem publicBatchWrapper86_f11788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 7) = a (.wire 58 15) * a (.virt 11074) := by
  have c48489 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.1
  have c48490 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48491 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_1
  simp only [← c48489, ← c48490, ← c48491] at e_777_1
  have hr := e_777_1
  linear_combination hr

theorem publicBatchWrapper86_f11789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 11) = a (.wire 58 15) * a (.virt 11075) := by
  have c48492 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48493 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48494 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_2
  simp only [← c48492, ← c48493, ← c48494] at e_777_2
  have hr := e_777_2
  linear_combination hr

theorem publicBatchWrapper86_f11790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 15) = a (.wire 58 15) * a (.virt 11076) := by
  have c48495 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48496 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48497 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_3
  simp only [← c48495, ← c48496, ← c48497] at e_777_3
  have hr := e_777_3
  linear_combination hr

theorem publicBatchWrapper86_f11791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 19) = a (.wire 58 15) * a (.virt 11077) := by
  have c48498 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48499 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48500 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_4
  simp only [← c48498, ← c48499, ← c48500] at e_777_4
  have hr := e_777_4
  linear_combination hr

theorem publicBatchWrapper86_f11792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 23) = a (.wire 58 15) * a (.virt 11078) := by
  have c48501 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48502 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48503 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_5
  simp only [← c48501, ← c48502, ← c48503] at e_777_5
  have hr := e_777_5
  linear_combination hr

theorem publicBatchWrapper86_f11793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 27) = a (.wire 58 15) * a (.virt 11079) := by
  have c48504 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48505 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48506 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_6
  simp only [← c48504, ← c48505, ← c48506] at e_777_6
  have hr := e_777_6
  linear_combination hr

theorem publicBatchWrapper86_f11794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 31) = a (.wire 58 15) * a (.virt 11080) := by
  have c48507 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48508 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48509 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_7
  simp only [← c48507, ← c48508, ← c48509] at e_777_7
  have hr := e_777_7
  linear_combination hr

theorem publicBatchWrapper86_f11795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 35) = a (.wire 58 15) * a (.virt 11081) := by
  have c48510 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48511 := (publicBatchWrapper86_copies1515 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48512 := (publicBatchWrapper86_copies1516 a h).1
  have e_777_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_8
  simp only [← c48510, ← c48511, ← c48512] at e_777_8
  have hr := e_777_8
  linear_combination hr

theorem publicBatchWrapper86_f11796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 39) = a (.wire 58 15) * a (.virt 11082) := by
  have c48513 := (publicBatchWrapper86_copies1516 a h).2.1
  have c48514 := (publicBatchWrapper86_copies1516 a h).2.2.1
  have c48515 := (publicBatchWrapper86_copies1516 a h).2.2.2.1
  have e_777_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_9
  simp only [← c48513, ← c48514, ← c48515] at e_777_9
  have hr := e_777_9
  linear_combination hr

theorem publicBatchWrapper86_f11797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 43) = a (.wire 58 15) * a (.virt 11083) := by
  have c48516 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.1
  have c48517 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.1
  have c48518 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.1
  have e_777_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_10
  simp only [← c48516, ← c48517, ← c48518] at e_777_10
  have hr := e_777_10
  linear_combination hr

theorem publicBatchWrapper86_f11798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 47) = a (.wire 58 15) * a (.virt 11084) := by
  have c48519 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.1
  have c48520 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.1
  have c48521 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.1
  have e_777_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_11
  simp only [← c48519, ← c48520, ← c48521] at e_777_11
  have hr := e_777_11
  linear_combination hr

theorem publicBatchWrapper86_f11799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 51) = a (.wire 58 15) * a (.virt 11085) := by
  have c48522 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48523 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48524 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_12
  simp only [← c48522, ← c48523, ← c48524] at e_777_12
  have hr := e_777_12
  linear_combination hr

theorem publicBatchWrapper86_f11800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 55) = a (.wire 58 15) * a (.virt 11086) := by
  have c48525 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48526 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48527 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_13
  simp only [← c48525, ← c48526, ← c48527] at e_777_13
  have hr := e_777_13
  linear_combination hr

theorem publicBatchWrapper86_f11801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 59) = a (.wire 58 15) * a (.virt 11087) := by
  have c48528 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48529 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48530 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_14
  simp only [← c48528, ← c48529, ← c48530] at e_777_14
  have hr := e_777_14
  linear_combination hr

theorem publicBatchWrapper86_f11802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 63) = a (.wire 58 15) * a (.virt 11088) := by
  have c48531 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48532 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48533 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_15
  simp only [← c48531, ← c48532, ← c48533] at e_777_15
  have hr := e_777_15
  linear_combination hr

theorem publicBatchWrapper86_f11803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 67) = a (.wire 58 15) * a (.virt 11089) := by
  have c48534 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48535 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48536 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_16
  simp only [← c48534, ← c48535, ← c48536] at e_777_16
  have hr := e_777_16
  linear_combination hr

theorem publicBatchWrapper86_f11804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 71) = a (.wire 58 15) * a (.virt 11090) := by
  have c48537 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48538 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48539 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_17
  simp only [← c48537, ← c48538, ← c48539] at e_777_17
  have hr := e_777_17
  linear_combination hr

theorem publicBatchWrapper86_f11805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 75) = a (.wire 58 15) * a (.virt 11091) := by
  have c48540 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48541 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48542 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_777_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_18
  simp only [← c48540, ← c48541, ← c48542] at e_777_18
  have hr := e_777_18
  linear_combination hr

theorem publicBatchWrapper86_f11806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 777 79) = a (.wire 58 15) * a (.virt 11092) := by
  have c48543 := (publicBatchWrapper86_copies1516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48544 := (publicBatchWrapper86_copies1517 a h).1
  have c48545 := (publicBatchWrapper86_copies1517 a h).2.1
  have e_777_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row777 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_777_19
  simp only [← c48543, ← c48544, ← c48545] at e_777_19
  have hr := e_777_19
  linear_combination hr

theorem publicBatchWrapper86_f11807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 3) = a (.wire 58 15) * a (.virt 11093) := by
  have c48546 := (publicBatchWrapper86_copies1517 a h).2.2.1
  have c48547 := (publicBatchWrapper86_copies1517 a h).2.2.2.1
  have c48548 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.1
  have e_778_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_0
  simp only [← c48546, ← c48547, ← c48548] at e_778_0
  have hr := e_778_0
  linear_combination hr

theorem publicBatchWrapper86_f11808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 7) = a (.wire 58 15) * a (.virt 11094) := by
  have c48549 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.1
  have c48550 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.1
  have c48551 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.1
  have e_778_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_1
  simp only [← c48549, ← c48550, ← c48551] at e_778_1
  have hr := e_778_1
  linear_combination hr

theorem publicBatchWrapper86_f11809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 11) = a (.wire 58 15) * a (.virt 11095) := by
  have c48552 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.1
  have c48553 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.1
  have c48554 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_778_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_2
  simp only [← c48552, ← c48553, ← c48554] at e_778_2
  have hr := e_778_2
  linear_combination hr

theorem publicBatchWrapper86_f11810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 15) = a (.wire 58 15) * a (.virt 11096) := by
  have c48555 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48556 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48557 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_3
  simp only [← c48555, ← c48556, ← c48557] at e_778_3
  have hr := e_778_3
  linear_combination hr

theorem publicBatchWrapper86_f11811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 19) = a (.wire 58 15) * a (.virt 11097) := by
  have c48558 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48559 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48560 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_4
  simp only [← c48558, ← c48559, ← c48560] at e_778_4
  have hr := e_778_4
  linear_combination hr

theorem publicBatchWrapper86_f11812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 23) = a (.wire 58 15) * a (.virt 11098) := by
  have c48561 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48562 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48563 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_5
  simp only [← c48561, ← c48562, ← c48563] at e_778_5
  have hr := e_778_5
  linear_combination hr

theorem publicBatchWrapper86_f11813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 27) = a (.wire 58 15) * a (.virt 11099) := by
  have c48564 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48565 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48566 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_6
  simp only [← c48564, ← c48565, ← c48566] at e_778_6
  have hr := e_778_6
  linear_combination hr

theorem publicBatchWrapper86_f11814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 31) = a (.wire 58 15) * a (.virt 11100) := by
  have c48567 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48568 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48569 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_7
  simp only [← c48567, ← c48568, ← c48569] at e_778_7
  have hr := e_778_7
  linear_combination hr

theorem publicBatchWrapper86_f11815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 35) = a (.wire 58 15) * a (.virt 11101) := by
  have c48570 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48571 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48572 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_8
  simp only [← c48570, ← c48571, ← c48572] at e_778_8
  have hr := e_778_8
  linear_combination hr

theorem publicBatchWrapper86_f11816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 39) = a (.wire 58 15) * a (.virt 11102) := by
  have c48573 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48574 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48575 := (publicBatchWrapper86_copies1517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_778_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_9
  simp only [← c48573, ← c48574, ← c48575] at e_778_9
  have hr := e_778_9
  linear_combination hr

theorem publicBatchWrapper86_f11817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 43) = a (.wire 58 15) * a (.virt 11103) := by
  have c48576 := (publicBatchWrapper86_copies1518 a h).1
  have c48577 := (publicBatchWrapper86_copies1518 a h).2.1
  have c48578 := (publicBatchWrapper86_copies1518 a h).2.2.1
  have e_778_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_10
  simp only [← c48576, ← c48577, ← c48578] at e_778_10
  have hr := e_778_10
  linear_combination hr

theorem publicBatchWrapper86_f11818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 47) = a (.wire 58 15) * a (.virt 11104) := by
  have c48579 := (publicBatchWrapper86_copies1518 a h).2.2.2.1
  have c48580 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.1
  have c48581 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.1
  have e_778_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_11
  simp only [← c48579, ← c48580, ← c48581] at e_778_11
  have hr := e_778_11
  linear_combination hr

theorem publicBatchWrapper86_f11819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 51) = a (.wire 58 15) * a (.virt 11105) := by
  have c48582 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.1
  have c48583 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.1
  have c48584 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.1
  have e_778_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_12
  simp only [← c48582, ← c48583, ← c48584] at e_778_12
  have hr := e_778_12
  linear_combination hr

theorem publicBatchWrapper86_f11820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 55) = a (.wire 58 15) * a (.virt 11106) := by
  have c48585 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.1
  have c48586 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48587 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_13
  simp only [← c48585, ← c48586, ← c48587] at e_778_13
  have hr := e_778_13
  linear_combination hr

theorem publicBatchWrapper86_f11821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 59) = a (.wire 58 15) * a (.virt 11107) := by
  have c48588 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48589 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48590 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_14
  simp only [← c48588, ← c48589, ← c48590] at e_778_14
  have hr := e_778_14
  linear_combination hr

theorem publicBatchWrapper86_f11822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 63) = a (.wire 58 15) * a (.virt 11108) := by
  have c48591 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48592 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48593 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_15
  simp only [← c48591, ← c48592, ← c48593] at e_778_15
  have hr := e_778_15
  linear_combination hr

theorem publicBatchWrapper86_f11823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 67) = a (.wire 58 15) * a (.virt 11109) := by
  have c48594 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48595 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48596 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_16
  simp only [← c48594, ← c48595, ← c48596] at e_778_16
  have hr := e_778_16
  linear_combination hr

theorem publicBatchWrapper86_f11824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 71) = a (.wire 58 15) * a (.virt 11110) := by
  have c48597 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48598 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48599 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_17
  simp only [← c48597, ← c48598, ← c48599] at e_778_17
  have hr := e_778_17
  linear_combination hr

theorem publicBatchWrapper86_f11825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 75) = a (.wire 58 15) * a (.virt 11111) := by
  have c48600 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48601 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48602 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_18
  simp only [← c48600, ← c48601, ← c48602] at e_778_18
  have hr := e_778_18
  linear_combination hr

end Plonky2Spec.Generated
