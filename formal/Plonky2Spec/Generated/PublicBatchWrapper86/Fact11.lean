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

theorem publicBatchWrapper86_f9826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 79) = a (.wire 44 63) * a (.virt 8632) := by
  have c42603 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42604 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42605 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_19
  simp only [← c42603, ← c42604, ← c42605] at e_678_19
  have hr := e_678_19
  linear_combination hr

theorem publicBatchWrapper86_f9827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 3) = a (.wire 44 63) * a (.virt 8633) := by
  have c42606 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42607 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42608 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_0
  simp only [← c42606, ← c42607, ← c42608] at e_679_0
  have hr := e_679_0
  linear_combination hr

theorem publicBatchWrapper86_f9828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 7) = a (.wire 44 63) * a (.virt 8634) := by
  have c42609 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42610 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42611 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_1
  simp only [← c42609, ← c42610, ← c42611] at e_679_1
  have hr := e_679_1
  linear_combination hr

theorem publicBatchWrapper86_f9829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 11) = a (.wire 44 63) * a (.virt 8635) := by
  have c42612 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42613 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42614 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_2
  simp only [← c42612, ← c42613, ← c42614] at e_679_2
  have hr := e_679_2
  linear_combination hr

theorem publicBatchWrapper86_f9830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 15) = a (.wire 44 63) * a (.virt 8636) := by
  have c42615 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42616 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42617 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_3
  simp only [← c42615, ← c42616, ← c42617] at e_679_3
  have hr := e_679_3
  linear_combination hr

theorem publicBatchWrapper86_f9831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 19) = a (.wire 44 63) * a (.virt 8637) := by
  have c42618 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42619 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42620 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_4
  simp only [← c42618, ← c42619, ← c42620] at e_679_4
  have hr := e_679_4
  linear_combination hr

theorem publicBatchWrapper86_f9832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 23) = a (.wire 44 63) * a (.virt 8638) := by
  have c42621 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42622 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42623 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_679_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_5
  simp only [← c42621, ← c42622, ← c42623] at e_679_5
  have hr := e_679_5
  linear_combination hr

theorem publicBatchWrapper86_f9833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 27) = a (.wire 44 63) * a (.virt 8639) := by
  have c42624 := (publicBatchWrapper86_copies1332 a h).1
  have c42625 := (publicBatchWrapper86_copies1332 a h).2.1
  have c42626 := (publicBatchWrapper86_copies1332 a h).2.2.1
  have e_679_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_6
  simp only [← c42624, ← c42625, ← c42626] at e_679_6
  have hr := e_679_6
  linear_combination hr

theorem publicBatchWrapper86_f9834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 31) = a (.wire 44 63) * a (.virt 8640) := by
  have c42627 := (publicBatchWrapper86_copies1332 a h).2.2.2.1
  have c42628 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.1
  have c42629 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.1
  have e_679_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_7
  simp only [← c42627, ← c42628, ← c42629] at e_679_7
  have hr := e_679_7
  linear_combination hr

theorem publicBatchWrapper86_f9835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 35) = a (.wire 44 63) * a (.virt 8641) := by
  have c42630 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.1
  have c42631 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.1
  have c42632 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.1
  have e_679_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_8
  simp only [← c42630, ← c42631, ← c42632] at e_679_8
  have hr := e_679_8
  linear_combination hr

theorem publicBatchWrapper86_f9836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 39) = a (.wire 44 63) * a (.virt 8642) := by
  have c42633 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.1
  have c42634 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42635 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_9
  simp only [← c42633, ← c42634, ← c42635] at e_679_9
  have hr := e_679_9
  linear_combination hr

theorem publicBatchWrapper86_f9837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 43) = a (.wire 44 63) * a (.virt 8643) := by
  have c42636 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42637 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42638 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_10
  simp only [← c42636, ← c42637, ← c42638] at e_679_10
  have hr := e_679_10
  linear_combination hr

theorem publicBatchWrapper86_f9838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 47) = a (.wire 44 63) * a (.virt 8644) := by
  have c42639 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42640 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42641 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_11
  simp only [← c42639, ← c42640, ← c42641] at e_679_11
  have hr := e_679_11
  linear_combination hr

theorem publicBatchWrapper86_f9839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 51) = a (.wire 44 63) * a (.virt 8645) := by
  have c42642 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42643 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42644 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_12
  simp only [← c42642, ← c42643, ← c42644] at e_679_12
  have hr := e_679_12
  linear_combination hr

theorem publicBatchWrapper86_f9840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 55) = a (.wire 44 63) * a (.virt 8646) := by
  have c42645 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42646 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42647 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_13
  simp only [← c42645, ← c42646, ← c42647] at e_679_13
  have hr := e_679_13
  linear_combination hr

theorem publicBatchWrapper86_f9841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 59) = a (.wire 44 63) * a (.virt 8647) := by
  have c42648 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42649 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42650 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_14
  simp only [← c42648, ← c42649, ← c42650] at e_679_14
  have hr := e_679_14
  linear_combination hr

theorem publicBatchWrapper86_f9842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 63) = a (.wire 44 63) * a (.virt 8648) := by
  have c42651 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42652 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42653 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_679_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_15
  simp only [← c42651, ← c42652, ← c42653] at e_679_15
  have hr := e_679_15
  linear_combination hr

theorem publicBatchWrapper86_f9843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 67) = a (.wire 44 63) * a (.virt 8649) := by
  have c42654 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42655 := (publicBatchWrapper86_copies1332 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42656 := (publicBatchWrapper86_copies1333 a h).1
  have e_679_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_16
  simp only [← c42654, ← c42655, ← c42656] at e_679_16
  have hr := e_679_16
  linear_combination hr

theorem publicBatchWrapper86_f9844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 71) = a (.wire 44 63) * a (.virt 8650) := by
  have c42657 := (publicBatchWrapper86_copies1333 a h).2.1
  have c42658 := (publicBatchWrapper86_copies1333 a h).2.2.1
  have c42659 := (publicBatchWrapper86_copies1333 a h).2.2.2.1
  have e_679_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_17
  simp only [← c42657, ← c42658, ← c42659] at e_679_17
  have hr := e_679_17
  linear_combination hr

theorem publicBatchWrapper86_f9845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 75) = a (.wire 44 63) * a (.virt 8651) := by
  have c42660 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.1
  have c42661 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.1
  have c42662 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.1
  have e_679_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_18
  simp only [← c42660, ← c42661, ← c42662] at e_679_18
  have hr := e_679_18
  linear_combination hr

theorem publicBatchWrapper86_f9846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 679 79) = a (.wire 44 63) * a (.virt 8652) := by
  have c42663 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.1
  have c42664 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.1
  have c42665 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.1
  have e_679_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row679 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_679_19
  simp only [← c42663, ← c42664, ← c42665] at e_679_19
  have hr := e_679_19
  linear_combination hr

theorem publicBatchWrapper86_f9847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 3) = a (.wire 44 63) * a (.virt 8653) := by
  have c42666 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42667 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42668 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_0
  simp only [← c42666, ← c42667, ← c42668] at e_680_0
  have hr := e_680_0
  linear_combination hr

theorem publicBatchWrapper86_f9848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 7) = a (.wire 44 63) * a (.virt 8654) := by
  have c42669 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42670 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42671 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_1
  simp only [← c42669, ← c42670, ← c42671] at e_680_1
  have hr := e_680_1
  linear_combination hr

theorem publicBatchWrapper86_f9849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 11) = a (.wire 44 63) * a (.virt 8655) := by
  have c42672 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42673 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42674 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_2
  simp only [← c42672, ← c42673, ← c42674] at e_680_2
  have hr := e_680_2
  linear_combination hr

theorem publicBatchWrapper86_f9850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 15) = a (.wire 44 63) * a (.virt 8656) := by
  have c42675 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42676 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42677 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_3
  simp only [← c42675, ← c42676, ← c42677] at e_680_3
  have hr := e_680_3
  linear_combination hr

theorem publicBatchWrapper86_f9851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 19) = a (.wire 44 63) * a (.virt 8657) := by
  have c42678 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42679 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42680 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_4
  simp only [← c42678, ← c42679, ← c42680] at e_680_4
  have hr := e_680_4
  linear_combination hr

theorem publicBatchWrapper86_f9852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 23) = a (.wire 44 63) * a (.virt 8658) := by
  have c42681 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42682 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42683 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_5
  simp only [← c42681, ← c42682, ← c42683] at e_680_5
  have hr := e_680_5
  linear_combination hr

theorem publicBatchWrapper86_f9853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 27) = a (.wire 44 63) * a (.virt 8659) := by
  have c42684 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42685 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42686 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_6
  simp only [← c42684, ← c42685, ← c42686] at e_680_6
  have hr := e_680_6
  linear_combination hr

theorem publicBatchWrapper86_f9854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 31) = a (.wire 44 63) * a (.virt 8660) := by
  have c42687 := (publicBatchWrapper86_copies1333 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42688 := (publicBatchWrapper86_copies1334 a h).1
  have c42689 := (publicBatchWrapper86_copies1334 a h).2.1
  have e_680_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_7
  simp only [← c42687, ← c42688, ← c42689] at e_680_7
  have hr := e_680_7
  linear_combination hr

theorem publicBatchWrapper86_f9855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 35) = a (.wire 44 63) * a (.virt 8661) := by
  have c42690 := (publicBatchWrapper86_copies1334 a h).2.2.1
  have c42691 := (publicBatchWrapper86_copies1334 a h).2.2.2.1
  have c42692 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.1
  have e_680_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_8
  simp only [← c42690, ← c42691, ← c42692] at e_680_8
  have hr := e_680_8
  linear_combination hr

theorem publicBatchWrapper86_f9856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 39) = a (.wire 44 63) * a (.virt 8662) := by
  have c42693 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.1
  have c42694 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.1
  have c42695 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.1
  have e_680_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_9
  simp only [← c42693, ← c42694, ← c42695] at e_680_9
  have hr := e_680_9
  linear_combination hr

theorem publicBatchWrapper86_f9857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 43) = a (.wire 44 63) * a (.virt 8663) := by
  have c42696 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.1
  have c42697 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.1
  have c42698 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_680_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_10
  simp only [← c42696, ← c42697, ← c42698] at e_680_10
  have hr := e_680_10
  linear_combination hr

theorem publicBatchWrapper86_f9858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 47) = a (.wire 44 63) * a (.virt 8664) := by
  have c42699 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42700 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42701 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_11
  simp only [← c42699, ← c42700, ← c42701] at e_680_11
  have hr := e_680_11
  linear_combination hr

theorem publicBatchWrapper86_f9859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 51) = a (.wire 44 63) * a (.virt 8665) := by
  have c42702 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42703 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42704 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_12
  simp only [← c42702, ← c42703, ← c42704] at e_680_12
  have hr := e_680_12
  linear_combination hr

theorem publicBatchWrapper86_f9860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 55) = a (.wire 44 63) * a (.virt 8666) := by
  have c42705 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42706 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42707 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_13
  simp only [← c42705, ← c42706, ← c42707] at e_680_13
  have hr := e_680_13
  linear_combination hr

theorem publicBatchWrapper86_f9861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 59) = a (.wire 44 63) * a (.virt 8667) := by
  have c42708 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42709 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42710 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_14
  simp only [← c42708, ← c42709, ← c42710] at e_680_14
  have hr := e_680_14
  linear_combination hr

theorem publicBatchWrapper86_f9862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 63) = a (.wire 44 63) * a (.virt 8668) := by
  have c42711 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42712 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42713 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_15
  simp only [← c42711, ← c42712, ← c42713] at e_680_15
  have hr := e_680_15
  linear_combination hr

theorem publicBatchWrapper86_f9863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 67) = a (.wire 44 63) * a (.virt 8669) := by
  have c42714 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42715 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42716 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_680_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_16
  simp only [← c42714, ← c42715, ← c42716] at e_680_16
  have hr := e_680_16
  linear_combination hr

theorem publicBatchWrapper86_f9864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 71) = a (.wire 44 63) * a (.virt 8670) := by
  have c42717 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42718 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42719 := (publicBatchWrapper86_copies1334 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_680_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_17
  simp only [← c42717, ← c42718, ← c42719] at e_680_17
  have hr := e_680_17
  linear_combination hr

theorem publicBatchWrapper86_f9865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 75) = a (.wire 44 63) * a (.virt 8671) := by
  have c42720 := (publicBatchWrapper86_copies1335 a h).1
  have c42721 := (publicBatchWrapper86_copies1335 a h).2.1
  have c42722 := (publicBatchWrapper86_copies1335 a h).2.2.1
  have e_680_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_18
  simp only [← c42720, ← c42721, ← c42722] at e_680_18
  have hr := e_680_18
  linear_combination hr

theorem publicBatchWrapper86_f9866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 680 79) = a (.wire 44 63) * a (.virt 8672) := by
  have c42723 := (publicBatchWrapper86_copies1335 a h).2.2.2.1
  have c42724 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.1
  have c42725 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.1
  have e_680_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row680 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_680_19
  simp only [← c42723, ← c42724, ← c42725] at e_680_19
  have hr := e_680_19
  linear_combination hr

theorem publicBatchWrapper86_f9867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 3) = a (.wire 44 63) * a (.virt 8673) := by
  have c42726 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.1
  have c42727 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.1
  have c42728 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.1
  have e_681_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_0
  simp only [← c42726, ← c42727, ← c42728] at e_681_0
  have hr := e_681_0
  linear_combination hr

theorem publicBatchWrapper86_f9868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 7) = a (.wire 44 63) * a (.virt 8674) := by
  have c42729 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.1
  have c42730 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42731 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_1
  simp only [← c42729, ← c42730, ← c42731] at e_681_1
  have hr := e_681_1
  linear_combination hr

theorem publicBatchWrapper86_f9869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 11) = a (.wire 44 63) * a (.virt 8675) := by
  have c42732 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42733 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42734 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_2
  simp only [← c42732, ← c42733, ← c42734] at e_681_2
  have hr := e_681_2
  linear_combination hr

theorem publicBatchWrapper86_f9870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 15) = a (.wire 44 63) * a (.virt 8676) := by
  have c42735 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42736 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42737 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_3
  simp only [← c42735, ← c42736, ← c42737] at e_681_3
  have hr := e_681_3
  linear_combination hr

theorem publicBatchWrapper86_f9871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 19) = a (.wire 44 63) * a (.virt 8677) := by
  have c42738 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42739 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42740 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_4
  simp only [← c42738, ← c42739, ← c42740] at e_681_4
  have hr := e_681_4
  linear_combination hr

theorem publicBatchWrapper86_f9872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 23) = a (.wire 44 63) * a (.virt 8678) := by
  have c42741 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42742 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42743 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_5
  simp only [← c42741, ← c42742, ← c42743] at e_681_5
  have hr := e_681_5
  linear_combination hr

theorem publicBatchWrapper86_f9873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 27) = a (.wire 44 63) * a (.virt 8679) := by
  have c42744 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42745 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42746 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_6
  simp only [← c42744, ← c42745, ← c42746] at e_681_6
  have hr := e_681_6
  linear_combination hr

theorem publicBatchWrapper86_f9874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 31) = a (.wire 44 63) * a (.virt 8680) := by
  have c42747 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42748 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42749 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_7
  simp only [← c42747, ← c42748, ← c42749] at e_681_7
  have hr := e_681_7
  linear_combination hr

theorem publicBatchWrapper86_f9875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 35) = a (.wire 44 63) * a (.virt 8681) := by
  have c42750 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42751 := (publicBatchWrapper86_copies1335 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42752 := (publicBatchWrapper86_copies1336 a h).1
  have e_681_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_8
  simp only [← c42750, ← c42751, ← c42752] at e_681_8
  have hr := e_681_8
  linear_combination hr

theorem publicBatchWrapper86_f9876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 39) = a (.wire 44 63) * a (.virt 8682) := by
  have c42753 := (publicBatchWrapper86_copies1336 a h).2.1
  have c42754 := (publicBatchWrapper86_copies1336 a h).2.2.1
  have c42755 := (publicBatchWrapper86_copies1336 a h).2.2.2.1
  have e_681_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_9
  simp only [← c42753, ← c42754, ← c42755] at e_681_9
  have hr := e_681_9
  linear_combination hr

theorem publicBatchWrapper86_f9877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 43) = a (.wire 44 63) * a (.virt 8683) := by
  have c42756 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.1
  have c42757 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.1
  have c42758 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.1
  have e_681_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_10
  simp only [← c42756, ← c42757, ← c42758] at e_681_10
  have hr := e_681_10
  linear_combination hr

theorem publicBatchWrapper86_f9878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 47) = a (.wire 44 63) * a (.virt 8684) := by
  have c42759 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.1
  have c42760 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.1
  have c42761 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.1
  have e_681_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_11
  simp only [← c42759, ← c42760, ← c42761] at e_681_11
  have hr := e_681_11
  linear_combination hr

theorem publicBatchWrapper86_f9879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 51) = a (.wire 44 63) * a (.virt 8685) := by
  have c42762 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42763 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42764 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_12
  simp only [← c42762, ← c42763, ← c42764] at e_681_12
  have hr := e_681_12
  linear_combination hr

theorem publicBatchWrapper86_f9880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 55) = a (.wire 44 63) * a (.virt 8686) := by
  have c42765 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42766 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42767 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_13
  simp only [← c42765, ← c42766, ← c42767] at e_681_13
  have hr := e_681_13
  linear_combination hr

theorem publicBatchWrapper86_f9881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 59) = a (.wire 44 63) * a (.virt 8687) := by
  have c42768 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42769 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42770 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_14
  simp only [← c42768, ← c42769, ← c42770] at e_681_14
  have hr := e_681_14
  linear_combination hr

theorem publicBatchWrapper86_f9882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 63) = a (.wire 44 63) * a (.virt 8688) := by
  have c42771 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42772 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42773 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_15
  simp only [← c42771, ← c42772, ← c42773] at e_681_15
  have hr := e_681_15
  linear_combination hr

theorem publicBatchWrapper86_f9883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 67) = a (.wire 44 63) * a (.virt 8689) := by
  have c42774 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42775 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42776 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_16
  simp only [← c42774, ← c42775, ← c42776] at e_681_16
  have hr := e_681_16
  linear_combination hr

theorem publicBatchWrapper86_f9884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 71) = a (.wire 44 63) * a (.virt 8690) := by
  have c42777 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42778 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42779 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_17
  simp only [← c42777, ← c42778, ← c42779] at e_681_17
  have hr := e_681_17
  linear_combination hr

theorem publicBatchWrapper86_f9885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 75) = a (.wire 44 63) * a (.virt 8691) := by
  have c42780 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42781 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42782 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_681_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_18
  simp only [← c42780, ← c42781, ← c42782] at e_681_18
  have hr := e_681_18
  linear_combination hr

theorem publicBatchWrapper86_f9886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 681 79) = a (.wire 44 63) * a (.virt 8692) := by
  have c42783 := (publicBatchWrapper86_copies1336 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42784 := (publicBatchWrapper86_copies1337 a h).1
  have c42785 := (publicBatchWrapper86_copies1337 a h).2.1
  have e_681_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row681 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_681_19
  simp only [← c42783, ← c42784, ← c42785] at e_681_19
  have hr := e_681_19
  linear_combination hr

theorem publicBatchWrapper86_f9887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 3) = a (.wire 44 63) * a (.virt 8693) := by
  have c42786 := (publicBatchWrapper86_copies1337 a h).2.2.1
  have c42787 := (publicBatchWrapper86_copies1337 a h).2.2.2.1
  have c42788 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.1
  have e_682_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_0
  simp only [← c42786, ← c42787, ← c42788] at e_682_0
  have hr := e_682_0
  linear_combination hr

theorem publicBatchWrapper86_f9888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 7) = a (.wire 44 63) * a (.virt 8694) := by
  have c42789 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.1
  have c42790 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.1
  have c42791 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.1
  have e_682_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_1
  simp only [← c42789, ← c42790, ← c42791] at e_682_1
  have hr := e_682_1
  linear_combination hr

theorem publicBatchWrapper86_f9889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 11) = a (.wire 44 63) * a (.virt 8695) := by
  have c42792 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.1
  have c42793 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.1
  have c42794 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_682_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_2
  simp only [← c42792, ← c42793, ← c42794] at e_682_2
  have hr := e_682_2
  linear_combination hr

theorem publicBatchWrapper86_f9890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 15) = a (.wire 44 63) * a (.virt 8696) := by
  have c42795 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42796 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42797 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_3
  simp only [← c42795, ← c42796, ← c42797] at e_682_3
  have hr := e_682_3
  linear_combination hr

theorem publicBatchWrapper86_f9891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 19) = a (.wire 44 63) * a (.virt 8697) := by
  have c42798 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42799 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42800 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_4
  simp only [← c42798, ← c42799, ← c42800] at e_682_4
  have hr := e_682_4
  linear_combination hr

theorem publicBatchWrapper86_f9892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 23) = a (.wire 44 63) * a (.virt 8698) := by
  have c42801 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42802 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42803 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_5
  simp only [← c42801, ← c42802, ← c42803] at e_682_5
  have hr := e_682_5
  linear_combination hr

theorem publicBatchWrapper86_f9893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 27) = a (.wire 44 63) * a (.virt 8699) := by
  have c42804 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42805 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42806 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_6
  simp only [← c42804, ← c42805, ← c42806] at e_682_6
  have hr := e_682_6
  linear_combination hr

theorem publicBatchWrapper86_f9894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 31) = a (.wire 44 63) * a (.virt 8700) := by
  have c42807 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42808 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42809 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_7
  simp only [← c42807, ← c42808, ← c42809] at e_682_7
  have hr := e_682_7
  linear_combination hr

theorem publicBatchWrapper86_f9895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 35) = a (.wire 44 63) * a (.virt 8701) := by
  have c42810 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42811 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42812 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_8
  simp only [← c42810, ← c42811, ← c42812] at e_682_8
  have hr := e_682_8
  linear_combination hr

theorem publicBatchWrapper86_f9896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 39) = a (.wire 44 63) * a (.virt 8702) := by
  have c42813 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42814 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42815 := (publicBatchWrapper86_copies1337 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_682_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_9
  simp only [← c42813, ← c42814, ← c42815] at e_682_9
  have hr := e_682_9
  linear_combination hr

theorem publicBatchWrapper86_f9897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 43) = a (.wire 44 63) * a (.virt 8703) := by
  have c42816 := (publicBatchWrapper86_copies1338 a h).1
  have c42817 := (publicBatchWrapper86_copies1338 a h).2.1
  have c42818 := (publicBatchWrapper86_copies1338 a h).2.2.1
  have e_682_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_10
  simp only [← c42816, ← c42817, ← c42818] at e_682_10
  have hr := e_682_10
  linear_combination hr

theorem publicBatchWrapper86_f9898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 47) = a (.wire 44 63) * a (.virt 8704) := by
  have c42819 := (publicBatchWrapper86_copies1338 a h).2.2.2.1
  have c42820 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.1
  have c42821 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.1
  have e_682_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_11
  simp only [← c42819, ← c42820, ← c42821] at e_682_11
  have hr := e_682_11
  linear_combination hr

theorem publicBatchWrapper86_f9899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 51) = a (.wire 44 63) * a (.virt 8705) := by
  have c42822 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.1
  have c42823 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.1
  have c42824 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.1
  have e_682_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_12
  simp only [← c42822, ← c42823, ← c42824] at e_682_12
  have hr := e_682_12
  linear_combination hr

theorem publicBatchWrapper86_f9900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 55) = a (.wire 44 63) * a (.virt 8706) := by
  have c42825 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.1
  have c42826 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42827 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_13
  simp only [← c42825, ← c42826, ← c42827] at e_682_13
  have hr := e_682_13
  linear_combination hr

theorem publicBatchWrapper86_f9901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 59) = a (.wire 44 63) * a (.virt 8707) := by
  have c42828 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42829 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42830 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_14
  simp only [← c42828, ← c42829, ← c42830] at e_682_14
  have hr := e_682_14
  linear_combination hr

theorem publicBatchWrapper86_f9902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 63) = a (.wire 44 63) * a (.virt 8708) := by
  have c42831 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42832 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42833 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_15
  simp only [← c42831, ← c42832, ← c42833] at e_682_15
  have hr := e_682_15
  linear_combination hr

theorem publicBatchWrapper86_f9903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 67) = a (.wire 44 63) * a (.virt 8709) := by
  have c42834 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42835 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42836 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_16
  simp only [← c42834, ← c42835, ← c42836] at e_682_16
  have hr := e_682_16
  linear_combination hr

theorem publicBatchWrapper86_f9904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 71) = a (.wire 44 63) * a (.virt 8710) := by
  have c42837 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42838 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42839 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_17
  simp only [← c42837, ← c42838, ← c42839] at e_682_17
  have hr := e_682_17
  linear_combination hr

theorem publicBatchWrapper86_f9905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 75) = a (.wire 44 63) * a (.virt 8711) := by
  have c42840 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42841 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42842 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_18
  simp only [← c42840, ← c42841, ← c42842] at e_682_18
  have hr := e_682_18
  linear_combination hr

theorem publicBatchWrapper86_f9906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 682 79) = a (.wire 44 63) * a (.virt 8712) := by
  have c42843 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42844 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42845 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_682_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row682 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_682_19
  simp only [← c42843, ← c42844, ← c42845] at e_682_19
  have hr := e_682_19
  linear_combination hr

theorem publicBatchWrapper86_f9907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 3) = a (.wire 44 63) * a (.virt 8713) := by
  have c42846 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42847 := (publicBatchWrapper86_copies1338 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42848 := (publicBatchWrapper86_copies1339 a h).1
  have e_683_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_0
  simp only [← c42846, ← c42847, ← c42848] at e_683_0
  have hr := e_683_0
  linear_combination hr

theorem publicBatchWrapper86_f9908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 7) = a (.wire 44 63) * a (.virt 8714) := by
  have c42849 := (publicBatchWrapper86_copies1339 a h).2.1
  have c42850 := (publicBatchWrapper86_copies1339 a h).2.2.1
  have c42851 := (publicBatchWrapper86_copies1339 a h).2.2.2.1
  have e_683_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_1
  simp only [← c42849, ← c42850, ← c42851] at e_683_1
  have hr := e_683_1
  linear_combination hr

theorem publicBatchWrapper86_f9909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 11) = a (.wire 44 63) * a (.virt 8715) := by
  have c42852 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.1
  have c42853 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.1
  have c42854 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.1
  have e_683_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_2
  simp only [← c42852, ← c42853, ← c42854] at e_683_2
  have hr := e_683_2
  linear_combination hr

theorem publicBatchWrapper86_f9910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 15) = a (.wire 44 63) * a (.virt 8716) := by
  have c42855 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.1
  have c42856 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.1
  have c42857 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.1
  have e_683_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_3
  simp only [← c42855, ← c42856, ← c42857] at e_683_3
  have hr := e_683_3
  linear_combination hr

theorem publicBatchWrapper86_f9911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 19) = a (.wire 44 63) * a (.virt 8717) := by
  have c42858 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42859 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42860 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_4
  simp only [← c42858, ← c42859, ← c42860] at e_683_4
  have hr := e_683_4
  linear_combination hr

theorem publicBatchWrapper86_f9912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 23) = a (.wire 44 63) * a (.virt 8718) := by
  have c42861 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42862 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42863 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_5
  simp only [← c42861, ← c42862, ← c42863] at e_683_5
  have hr := e_683_5
  linear_combination hr

theorem publicBatchWrapper86_f9913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 27) = a (.wire 44 63) * a (.virt 8719) := by
  have c42864 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42865 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42866 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_6
  simp only [← c42864, ← c42865, ← c42866] at e_683_6
  have hr := e_683_6
  linear_combination hr

theorem publicBatchWrapper86_f9914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 31) = a (.wire 44 63) * a (.virt 8720) := by
  have c42867 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42868 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42869 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_7
  simp only [← c42867, ← c42868, ← c42869] at e_683_7
  have hr := e_683_7
  linear_combination hr

theorem publicBatchWrapper86_f9915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 35) = a (.wire 44 63) * a (.virt 8721) := by
  have c42870 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42871 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42872 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_8
  simp only [← c42870, ← c42871, ← c42872] at e_683_8
  have hr := e_683_8
  linear_combination hr

theorem publicBatchWrapper86_f9916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 39) = a (.wire 44 63) * a (.virt 8722) := by
  have c42873 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42874 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42875 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_9
  simp only [← c42873, ← c42874, ← c42875] at e_683_9
  have hr := e_683_9
  linear_combination hr

theorem publicBatchWrapper86_f9917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 43) = a (.wire 44 63) * a (.virt 8723) := by
  have c42876 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42877 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42878 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_10
  simp only [← c42876, ← c42877, ← c42878] at e_683_10
  have hr := e_683_10
  linear_combination hr

theorem publicBatchWrapper86_f9918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 47) = a (.wire 44 63) * a (.virt 8724) := by
  have c42879 := (publicBatchWrapper86_copies1339 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42880 := (publicBatchWrapper86_copies1340 a h).1
  have c42881 := (publicBatchWrapper86_copies1340 a h).2.1
  have e_683_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_11
  simp only [← c42879, ← c42880, ← c42881] at e_683_11
  have hr := e_683_11
  linear_combination hr

theorem publicBatchWrapper86_f9919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 51) = a (.wire 44 63) * a (.virt 8725) := by
  have c42882 := (publicBatchWrapper86_copies1340 a h).2.2.1
  have c42883 := (publicBatchWrapper86_copies1340 a h).2.2.2.1
  have c42884 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.1
  have e_683_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_12
  simp only [← c42882, ← c42883, ← c42884] at e_683_12
  have hr := e_683_12
  linear_combination hr

theorem publicBatchWrapper86_f9920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 55) = a (.wire 44 63) * a (.virt 8726) := by
  have c42885 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.1
  have c42886 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.1
  have c42887 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.1
  have e_683_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_13
  simp only [← c42885, ← c42886, ← c42887] at e_683_13
  have hr := e_683_13
  linear_combination hr

theorem publicBatchWrapper86_f9921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 59) = a (.wire 44 63) * a (.virt 8727) := by
  have c42888 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.1
  have c42889 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.1
  have c42890 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_683_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_14
  simp only [← c42888, ← c42889, ← c42890] at e_683_14
  have hr := e_683_14
  linear_combination hr

theorem publicBatchWrapper86_f9922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 63) = a (.wire 44 63) * a (.virt 8728) := by
  have c42891 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42892 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42893 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_15
  simp only [← c42891, ← c42892, ← c42893] at e_683_15
  have hr := e_683_15
  linear_combination hr

theorem publicBatchWrapper86_f9923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 67) = a (.wire 44 63) * a (.virt 8729) := by
  have c42894 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42895 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42896 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_16
  simp only [← c42894, ← c42895, ← c42896] at e_683_16
  have hr := e_683_16
  linear_combination hr

theorem publicBatchWrapper86_f9924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 71) = a (.wire 44 63) * a (.virt 8730) := by
  have c42897 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42898 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42899 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_17
  simp only [← c42897, ← c42898, ← c42899] at e_683_17
  have hr := e_683_17
  linear_combination hr

theorem publicBatchWrapper86_f9925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 75) = a (.wire 44 63) * a (.virt 8731) := by
  have c42900 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42901 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42902 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_18
  simp only [← c42900, ← c42901, ← c42902] at e_683_18
  have hr := e_683_18
  linear_combination hr

theorem publicBatchWrapper86_f9926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 683 79) = a (.wire 44 63) * a (.virt 8732) := by
  have c42903 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42904 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42905 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_683_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row683 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_683_19
  simp only [← c42903, ← c42904, ← c42905] at e_683_19
  have hr := e_683_19
  linear_combination hr

theorem publicBatchWrapper86_f9927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 3) = a (.wire 44 63) * a (.virt 8733) := by
  have c42906 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42907 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42908 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_0
  simp only [← c42906, ← c42907, ← c42908] at e_684_0
  have hr := e_684_0
  linear_combination hr

theorem publicBatchWrapper86_f9928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 7) = a (.wire 44 63) * a (.virt 8734) := by
  have c42909 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42910 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42911 := (publicBatchWrapper86_copies1340 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_684_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_1
  simp only [← c42909, ← c42910, ← c42911] at e_684_1
  have hr := e_684_1
  linear_combination hr

theorem publicBatchWrapper86_f9929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 11) = a (.wire 44 63) * a (.virt 8735) := by
  have c42912 := (publicBatchWrapper86_copies1341 a h).1
  have c42913 := (publicBatchWrapper86_copies1341 a h).2.1
  have c42914 := (publicBatchWrapper86_copies1341 a h).2.2.1
  have e_684_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_2
  simp only [← c42912, ← c42913, ← c42914] at e_684_2
  have hr := e_684_2
  linear_combination hr

theorem publicBatchWrapper86_f9930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 15) = a (.wire 44 63) * a (.virt 8736) := by
  have c42915 := (publicBatchWrapper86_copies1341 a h).2.2.2.1
  have c42916 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.1
  have c42917 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.1
  have e_684_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_3
  simp only [← c42915, ← c42916, ← c42917] at e_684_3
  have hr := e_684_3
  linear_combination hr

theorem publicBatchWrapper86_f9931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 19) = a (.wire 44 63) * a (.virt 8737) := by
  have c42918 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.1
  have c42919 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.1
  have c42920 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.1
  have e_684_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_4
  simp only [← c42918, ← c42919, ← c42920] at e_684_4
  have hr := e_684_4
  linear_combination hr

theorem publicBatchWrapper86_f9932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 23) = a (.wire 44 63) * a (.virt 8738) := by
  have c42921 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.1
  have c42922 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42923 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_5
  simp only [← c42921, ← c42922, ← c42923] at e_684_5
  have hr := e_684_5
  linear_combination hr

theorem publicBatchWrapper86_f9933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 27) = a (.wire 44 63) * a (.virt 8739) := by
  have c42924 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42925 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42926 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_6
  simp only [← c42924, ← c42925, ← c42926] at e_684_6
  have hr := e_684_6
  linear_combination hr

theorem publicBatchWrapper86_f9934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 31) = a (.wire 44 63) * a (.virt 8740) := by
  have c42927 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42928 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42929 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_7
  simp only [← c42927, ← c42928, ← c42929] at e_684_7
  have hr := e_684_7
  linear_combination hr

theorem publicBatchWrapper86_f9935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 35) = a (.wire 44 63) * a (.virt 8741) := by
  have c42930 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42931 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42932 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_8
  simp only [← c42930, ← c42931, ← c42932] at e_684_8
  have hr := e_684_8
  linear_combination hr

theorem publicBatchWrapper86_f9936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 39) = a (.wire 44 63) * a (.virt 8742) := by
  have c42933 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42934 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42935 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_9
  simp only [← c42933, ← c42934, ← c42935] at e_684_9
  have hr := e_684_9
  linear_combination hr

theorem publicBatchWrapper86_f9937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 43) = a (.wire 44 63) * a (.virt 8743) := by
  have c42936 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42937 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42938 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_10
  simp only [← c42936, ← c42937, ← c42938] at e_684_10
  have hr := e_684_10
  linear_combination hr

theorem publicBatchWrapper86_f9938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 47) = a (.wire 44 63) * a (.virt 8744) := by
  have c42939 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42940 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42941 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_11
  simp only [← c42939, ← c42940, ← c42941] at e_684_11
  have hr := e_684_11
  linear_combination hr

theorem publicBatchWrapper86_f9939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 51) = a (.wire 44 63) * a (.virt 8745) := by
  have c42942 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42943 := (publicBatchWrapper86_copies1341 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42944 := (publicBatchWrapper86_copies1342 a h).1
  have e_684_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_12
  simp only [← c42942, ← c42943, ← c42944] at e_684_12
  have hr := e_684_12
  linear_combination hr

theorem publicBatchWrapper86_f9940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 55) = a (.wire 44 63) * a (.virt 8746) := by
  have c42945 := (publicBatchWrapper86_copies1342 a h).2.1
  have c42946 := (publicBatchWrapper86_copies1342 a h).2.2.1
  have c42947 := (publicBatchWrapper86_copies1342 a h).2.2.2.1
  have e_684_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_13
  simp only [← c42945, ← c42946, ← c42947] at e_684_13
  have hr := e_684_13
  linear_combination hr

theorem publicBatchWrapper86_f9941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 59) = a (.wire 44 63) * a (.virt 8747) := by
  have c42948 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.1
  have c42949 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.1
  have c42950 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.1
  have e_684_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_14
  simp only [← c42948, ← c42949, ← c42950] at e_684_14
  have hr := e_684_14
  linear_combination hr

theorem publicBatchWrapper86_f9942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 63) = a (.wire 44 63) * a (.virt 8748) := by
  have c42951 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.1
  have c42952 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.1
  have c42953 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.1
  have e_684_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_15
  simp only [← c42951, ← c42952, ← c42953] at e_684_15
  have hr := e_684_15
  linear_combination hr

theorem publicBatchWrapper86_f9943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 67) = a (.wire 44 63) * a (.virt 8749) := by
  have c42954 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42955 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42956 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_16
  simp only [← c42954, ← c42955, ← c42956] at e_684_16
  have hr := e_684_16
  linear_combination hr

theorem publicBatchWrapper86_f9944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 71) = a (.wire 44 63) * a (.virt 8750) := by
  have c42957 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42958 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42959 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_17
  simp only [← c42957, ← c42958, ← c42959] at e_684_17
  have hr := e_684_17
  linear_combination hr

theorem publicBatchWrapper86_f9945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 75) = a (.wire 44 63) * a (.virt 8751) := by
  have c42960 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42961 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42962 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_18
  simp only [← c42960, ← c42961, ← c42962] at e_684_18
  have hr := e_684_18
  linear_combination hr

theorem publicBatchWrapper86_f9946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 684 79) = a (.wire 44 63) * a (.virt 8752) := by
  have c42963 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42964 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42965 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_684_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row684 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_684_19
  simp only [← c42963, ← c42964, ← c42965] at e_684_19
  have hr := e_684_19
  linear_combination hr

theorem publicBatchWrapper86_f9947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 3) = a (.wire 44 63) * a (.virt 8753) := by
  have c42966 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42967 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42968 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_0
  simp only [← c42966, ← c42967, ← c42968] at e_685_0
  have hr := e_685_0
  linear_combination hr

theorem publicBatchWrapper86_f9948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 7) = a (.wire 44 63) * a (.virt 8754) := by
  have c42969 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42970 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42971 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_1
  simp only [← c42969, ← c42970, ← c42971] at e_685_1
  have hr := e_685_1
  linear_combination hr

theorem publicBatchWrapper86_f9949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 11) = a (.wire 44 63) * a (.virt 8755) := by
  have c42972 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42973 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42974 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_2
  simp only [← c42972, ← c42973, ← c42974] at e_685_2
  have hr := e_685_2
  linear_combination hr

theorem publicBatchWrapper86_f9950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 15) = a (.wire 44 63) * a (.virt 8756) := by
  have c42975 := (publicBatchWrapper86_copies1342 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42976 := (publicBatchWrapper86_copies1343 a h).1
  have c42977 := (publicBatchWrapper86_copies1343 a h).2.1
  have e_685_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_3
  simp only [← c42975, ← c42976, ← c42977] at e_685_3
  have hr := e_685_3
  linear_combination hr

theorem publicBatchWrapper86_f9951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 19) = a (.wire 44 63) * a (.virt 8757) := by
  have c42978 := (publicBatchWrapper86_copies1343 a h).2.2.1
  have c42979 := (publicBatchWrapper86_copies1343 a h).2.2.2.1
  have c42980 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.1
  have e_685_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_4
  simp only [← c42978, ← c42979, ← c42980] at e_685_4
  have hr := e_685_4
  linear_combination hr

theorem publicBatchWrapper86_f9952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 23) = a (.wire 44 63) * a (.virt 8758) := by
  have c42981 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.1
  have c42982 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.1
  have c42983 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.1
  have e_685_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_5
  simp only [← c42981, ← c42982, ← c42983] at e_685_5
  have hr := e_685_5
  linear_combination hr

theorem publicBatchWrapper86_f9953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 27) = a (.wire 44 63) * a (.virt 8759) := by
  have c42984 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.1
  have c42985 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.1
  have c42986 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_685_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_6
  simp only [← c42984, ← c42985, ← c42986] at e_685_6
  have hr := e_685_6
  linear_combination hr

theorem publicBatchWrapper86_f9954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 31) = a (.wire 44 63) * a (.virt 8760) := by
  have c42987 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42988 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42989 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_7
  simp only [← c42987, ← c42988, ← c42989] at e_685_7
  have hr := e_685_7
  linear_combination hr

theorem publicBatchWrapper86_f9955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 35) = a (.wire 44 63) * a (.virt 8761) := by
  have c42990 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42991 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42992 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_8
  simp only [← c42990, ← c42991, ← c42992] at e_685_8
  have hr := e_685_8
  linear_combination hr

theorem publicBatchWrapper86_f9956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 39) = a (.wire 44 63) * a (.virt 8762) := by
  have c42993 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42994 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42995 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_9
  simp only [← c42993, ← c42994, ← c42995] at e_685_9
  have hr := e_685_9
  linear_combination hr

theorem publicBatchWrapper86_f9957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 43) = a (.wire 44 63) * a (.virt 8763) := by
  have c42996 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42997 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42998 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_10
  simp only [← c42996, ← c42997, ← c42998] at e_685_10
  have hr := e_685_10
  linear_combination hr

theorem publicBatchWrapper86_f9958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 47) = a (.wire 44 63) * a (.virt 8764) := by
  have c42999 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43000 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43001 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_11
  simp only [← c42999, ← c43000, ← c43001] at e_685_11
  have hr := e_685_11
  linear_combination hr

theorem publicBatchWrapper86_f9959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 51) = a (.wire 44 63) * a (.virt 8765) := by
  have c43002 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43003 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43004 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_12
  simp only [← c43002, ← c43003, ← c43004] at e_685_12
  have hr := e_685_12
  linear_combination hr

theorem publicBatchWrapper86_f9960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 55) = a (.wire 44 63) * a (.virt 8766) := by
  have c43005 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43006 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43007 := (publicBatchWrapper86_copies1343 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_685_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_13
  simp only [← c43005, ← c43006, ← c43007] at e_685_13
  have hr := e_685_13
  linear_combination hr

theorem publicBatchWrapper86_f9961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 59) = a (.wire 44 63) * a (.virt 8767) := by
  have c43008 := (publicBatchWrapper86_copies1344 a h).1
  have c43009 := (publicBatchWrapper86_copies1344 a h).2.1
  have c43010 := (publicBatchWrapper86_copies1344 a h).2.2.1
  have e_685_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_14
  simp only [← c43008, ← c43009, ← c43010] at e_685_14
  have hr := e_685_14
  linear_combination hr

theorem publicBatchWrapper86_f9962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 63) = a (.wire 44 63) * a (.virt 8768) := by
  have c43011 := (publicBatchWrapper86_copies1344 a h).2.2.2.1
  have c43012 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.1
  have c43013 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.1
  have e_685_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_15
  simp only [← c43011, ← c43012, ← c43013] at e_685_15
  have hr := e_685_15
  linear_combination hr

theorem publicBatchWrapper86_f9963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 67) = a (.wire 44 63) * a (.virt 8769) := by
  have c43014 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.1
  have c43015 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.1
  have c43016 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.1
  have e_685_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_16
  simp only [← c43014, ← c43015, ← c43016] at e_685_16
  have hr := e_685_16
  linear_combination hr

theorem publicBatchWrapper86_f9964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 71) = a (.wire 47 19) * a (.virt 8810) := by
  have c43017 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.1
  have c43018 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43019 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_17
  simp only [← c43017, ← c43018, ← c43019] at e_685_17
  have hr := e_685_17
  linear_combination hr

theorem publicBatchWrapper86_f9965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 75) = a (.wire 47 19) * a (.virt 8811) := by
  have c43020 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43021 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43022 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_18
  simp only [← c43020, ← c43021, ← c43022] at e_685_18
  have hr := e_685_18
  linear_combination hr

theorem publicBatchWrapper86_f9966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 685 79) = a (.wire 47 19) * a (.virt 8812) := by
  have c43023 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43024 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43025 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_685_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row685 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_685_19
  simp only [← c43023, ← c43024, ← c43025] at e_685_19
  have hr := e_685_19
  linear_combination hr

theorem publicBatchWrapper86_f9967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 3) = a (.wire 47 19) * a (.virt 8813) := by
  have c43026 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43027 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43028 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_0
  simp only [← c43026, ← c43027, ← c43028] at e_686_0
  have hr := e_686_0
  linear_combination hr

theorem publicBatchWrapper86_f9968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 7) = a (.wire 47 19) * a (.virt 8814) := by
  have c43029 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43030 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43031 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_1
  simp only [← c43029, ← c43030, ← c43031] at e_686_1
  have hr := e_686_1
  linear_combination hr

theorem publicBatchWrapper86_f9969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 11) = a (.wire 47 19) * a (.virt 8815) := by
  have c43032 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43033 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43034 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_2
  simp only [← c43032, ← c43033, ← c43034] at e_686_2
  have hr := e_686_2
  linear_combination hr

theorem publicBatchWrapper86_f9970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 15) = a (.wire 47 19) * a (.virt 8816) := by
  have c43035 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43036 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43037 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_3
  simp only [← c43035, ← c43036, ← c43037] at e_686_3
  have hr := e_686_3
  linear_combination hr

theorem publicBatchWrapper86_f9971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 19) = a (.wire 47 19) * a (.virt 8817) := by
  have c43038 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43039 := (publicBatchWrapper86_copies1344 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43040 := (publicBatchWrapper86_copies1345 a h).1
  have e_686_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_4
  simp only [← c43038, ← c43039, ← c43040] at e_686_4
  have hr := e_686_4
  linear_combination hr

theorem publicBatchWrapper86_f9972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 23) = a (.wire 47 19) * a (.virt 8818) := by
  have c43041 := (publicBatchWrapper86_copies1345 a h).2.1
  have c43042 := (publicBatchWrapper86_copies1345 a h).2.2.1
  have c43043 := (publicBatchWrapper86_copies1345 a h).2.2.2.1
  have e_686_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_5
  simp only [← c43041, ← c43042, ← c43043] at e_686_5
  have hr := e_686_5
  linear_combination hr

theorem publicBatchWrapper86_f9973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 27) = a (.wire 47 19) * a (.virt 8819) := by
  have c43044 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.1
  have c43045 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.1
  have c43046 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.1
  have e_686_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_6
  simp only [← c43044, ← c43045, ← c43046] at e_686_6
  have hr := e_686_6
  linear_combination hr

theorem publicBatchWrapper86_f9974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 31) = a (.wire 47 19) * a (.virt 8820) := by
  have c43047 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.1
  have c43048 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.1
  have c43049 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.1
  have e_686_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_7
  simp only [← c43047, ← c43048, ← c43049] at e_686_7
  have hr := e_686_7
  linear_combination hr

theorem publicBatchWrapper86_f9975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 35) = a (.wire 47 19) * a (.virt 8821) := by
  have c43050 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43051 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43052 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_8
  simp only [← c43050, ← c43051, ← c43052] at e_686_8
  have hr := e_686_8
  linear_combination hr

theorem publicBatchWrapper86_f9976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 39) = a (.wire 47 19) * a (.virt 8822) := by
  have c43053 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43054 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43055 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_9
  simp only [← c43053, ← c43054, ← c43055] at e_686_9
  have hr := e_686_9
  linear_combination hr

theorem publicBatchWrapper86_f9977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 43) = a (.wire 47 19) * a (.virt 8823) := by
  have c43056 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43057 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43058 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_10
  simp only [← c43056, ← c43057, ← c43058] at e_686_10
  have hr := e_686_10
  linear_combination hr

theorem publicBatchWrapper86_f9978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 47) = a (.wire 47 19) * a (.virt 8824) := by
  have c43059 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43060 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43061 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_11
  simp only [← c43059, ← c43060, ← c43061] at e_686_11
  have hr := e_686_11
  linear_combination hr

theorem publicBatchWrapper86_f9979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 51) = a (.wire 47 19) * a (.virt 8825) := by
  have c43062 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43063 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43064 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_12
  simp only [← c43062, ← c43063, ← c43064] at e_686_12
  have hr := e_686_12
  linear_combination hr

theorem publicBatchWrapper86_f9980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 55) = a (.wire 47 19) * a (.virt 8826) := by
  have c43065 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43066 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43067 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_13
  simp only [← c43065, ← c43066, ← c43067] at e_686_13
  have hr := e_686_13
  linear_combination hr

theorem publicBatchWrapper86_f9981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 59) = a (.wire 47 19) * a (.virt 8827) := by
  have c43068 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43069 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43070 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_14
  simp only [← c43068, ← c43069, ← c43070] at e_686_14
  have hr := e_686_14
  linear_combination hr

theorem publicBatchWrapper86_f9982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 63) = a (.wire 47 19) * a (.virt 8828) := by
  have c43071 := (publicBatchWrapper86_copies1345 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43072 := (publicBatchWrapper86_copies1346 a h).1
  have c43073 := (publicBatchWrapper86_copies1346 a h).2.1
  have e_686_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_15
  simp only [← c43071, ← c43072, ← c43073] at e_686_15
  have hr := e_686_15
  linear_combination hr

theorem publicBatchWrapper86_f9983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 67) = a (.wire 47 19) * a (.virt 8829) := by
  have c43074 := (publicBatchWrapper86_copies1346 a h).2.2.1
  have c43075 := (publicBatchWrapper86_copies1346 a h).2.2.2.1
  have c43076 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.1
  have e_686_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_16
  simp only [← c43074, ← c43075, ← c43076] at e_686_16
  have hr := e_686_16
  linear_combination hr

theorem publicBatchWrapper86_f9984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 71) = a (.wire 47 19) * a (.virt 8830) := by
  have c43077 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.1
  have c43078 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.1
  have c43079 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.1
  have e_686_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_17
  simp only [← c43077, ← c43078, ← c43079] at e_686_17
  have hr := e_686_17
  linear_combination hr

theorem publicBatchWrapper86_f9985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 75) = a (.wire 47 19) * a (.virt 8831) := by
  have c43080 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.1
  have c43081 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.1
  have c43082 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_686_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_18
  simp only [← c43080, ← c43081, ← c43082] at e_686_18
  have hr := e_686_18
  linear_combination hr

theorem publicBatchWrapper86_f9986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 686 79) = a (.wire 47 19) * a (.virt 8832) := by
  have c43083 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43084 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43085 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_686_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row686 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_686_19
  simp only [← c43083, ← c43084, ← c43085] at e_686_19
  have hr := e_686_19
  linear_combination hr

theorem publicBatchWrapper86_f9987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 3) = a (.wire 47 19) * a (.virt 8833) := by
  have c43086 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43087 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43088 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_0
  simp only [← c43086, ← c43087, ← c43088] at e_687_0
  have hr := e_687_0
  linear_combination hr

theorem publicBatchWrapper86_f9988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 7) = a (.wire 47 19) * a (.virt 8834) := by
  have c43089 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43090 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43091 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_1
  simp only [← c43089, ← c43090, ← c43091] at e_687_1
  have hr := e_687_1
  linear_combination hr

theorem publicBatchWrapper86_f9989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 11) = a (.wire 47 19) * a (.virt 8835) := by
  have c43092 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43093 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43094 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_2
  simp only [← c43092, ← c43093, ← c43094] at e_687_2
  have hr := e_687_2
  linear_combination hr

theorem publicBatchWrapper86_f9990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 15) = a (.wire 47 19) * a (.virt 8836) := by
  have c43095 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43096 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43097 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_3
  simp only [← c43095, ← c43096, ← c43097] at e_687_3
  have hr := e_687_3
  linear_combination hr

theorem publicBatchWrapper86_f9991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 19) = a (.wire 47 19) * a (.virt 8837) := by
  have c43098 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43099 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43100 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_4
  simp only [← c43098, ← c43099, ← c43100] at e_687_4
  have hr := e_687_4
  linear_combination hr

theorem publicBatchWrapper86_f9992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 23) = a (.wire 47 19) * a (.virt 8838) := by
  have c43101 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43102 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43103 := (publicBatchWrapper86_copies1346 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_687_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_5
  simp only [← c43101, ← c43102, ← c43103] at e_687_5
  have hr := e_687_5
  linear_combination hr

theorem publicBatchWrapper86_f9993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 27) = a (.wire 47 19) * a (.virt 8839) := by
  have c43104 := (publicBatchWrapper86_copies1347 a h).1
  have c43105 := (publicBatchWrapper86_copies1347 a h).2.1
  have c43106 := (publicBatchWrapper86_copies1347 a h).2.2.1
  have e_687_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_6
  simp only [← c43104, ← c43105, ← c43106] at e_687_6
  have hr := e_687_6
  linear_combination hr

theorem publicBatchWrapper86_f9994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 31) = a (.wire 47 19) * a (.virt 8840) := by
  have c43107 := (publicBatchWrapper86_copies1347 a h).2.2.2.1
  have c43108 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.1
  have c43109 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.1
  have e_687_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_7
  simp only [← c43107, ← c43108, ← c43109] at e_687_7
  have hr := e_687_7
  linear_combination hr

theorem publicBatchWrapper86_f9995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 35) = a (.wire 47 19) * a (.virt 8841) := by
  have c43110 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.1
  have c43111 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.1
  have c43112 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.1
  have e_687_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_8
  simp only [← c43110, ← c43111, ← c43112] at e_687_8
  have hr := e_687_8
  linear_combination hr

theorem publicBatchWrapper86_f9996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 39) = a (.wire 47 19) * a (.virt 8842) := by
  have c43113 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.1
  have c43114 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43115 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_9
  simp only [← c43113, ← c43114, ← c43115] at e_687_9
  have hr := e_687_9
  linear_combination hr

theorem publicBatchWrapper86_f9997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 43) = a (.wire 47 19) * a (.virt 8843) := by
  have c43116 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43117 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43118 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_10
  simp only [← c43116, ← c43117, ← c43118] at e_687_10
  have hr := e_687_10
  linear_combination hr

theorem publicBatchWrapper86_f9998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 47) = a (.wire 47 19) * a (.virt 8844) := by
  have c43119 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43120 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43121 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_11
  simp only [← c43119, ← c43120, ← c43121] at e_687_11
  have hr := e_687_11
  linear_combination hr

theorem publicBatchWrapper86_f9999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 51) = a (.wire 47 19) * a (.virt 8845) := by
  have c43122 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43123 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43124 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_12
  simp only [← c43122, ← c43123, ← c43124] at e_687_12
  have hr := e_687_12
  linear_combination hr

theorem publicBatchWrapper86_f10000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 55) = a (.wire 47 19) * a (.virt 8846) := by
  have c43125 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43126 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43127 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_13
  simp only [← c43125, ← c43126, ← c43127] at e_687_13
  have hr := e_687_13
  linear_combination hr

theorem publicBatchWrapper86_f10001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 59) = a (.wire 47 19) * a (.virt 8847) := by
  have c43128 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43129 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43130 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_14
  simp only [← c43128, ← c43129, ← c43130] at e_687_14
  have hr := e_687_14
  linear_combination hr

theorem publicBatchWrapper86_f10002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 63) = a (.wire 47 19) * a (.virt 8848) := by
  have c43131 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43132 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43133 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_687_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_15
  simp only [← c43131, ← c43132, ← c43133] at e_687_15
  have hr := e_687_15
  linear_combination hr

theorem publicBatchWrapper86_f10003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 67) = a (.wire 47 19) * a (.virt 8849) := by
  have c43134 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43135 := (publicBatchWrapper86_copies1347 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43136 := (publicBatchWrapper86_copies1348 a h).1
  have e_687_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_16
  simp only [← c43134, ← c43135, ← c43136] at e_687_16
  have hr := e_687_16
  linear_combination hr

theorem publicBatchWrapper86_f10004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 71) = a (.wire 47 19) * a (.virt 8850) := by
  have c43137 := (publicBatchWrapper86_copies1348 a h).2.1
  have c43138 := (publicBatchWrapper86_copies1348 a h).2.2.1
  have c43139 := (publicBatchWrapper86_copies1348 a h).2.2.2.1
  have e_687_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_17
  simp only [← c43137, ← c43138, ← c43139] at e_687_17
  have hr := e_687_17
  linear_combination hr

theorem publicBatchWrapper86_f10005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 75) = a (.wire 47 19) * a (.virt 8851) := by
  have c43140 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.1
  have c43141 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.1
  have c43142 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.1
  have e_687_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_18
  simp only [← c43140, ← c43141, ← c43142] at e_687_18
  have hr := e_687_18
  linear_combination hr

theorem publicBatchWrapper86_f10006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 687 79) = a (.wire 47 19) * a (.virt 8852) := by
  have c43143 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.1
  have c43144 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.1
  have c43145 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.1
  have e_687_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row687 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_687_19
  simp only [← c43143, ← c43144, ← c43145] at e_687_19
  have hr := e_687_19
  linear_combination hr

theorem publicBatchWrapper86_f10007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 3) = a (.wire 47 19) * a (.virt 8853) := by
  have c43146 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43147 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43148 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_0
  simp only [← c43146, ← c43147, ← c43148] at e_688_0
  have hr := e_688_0
  linear_combination hr

theorem publicBatchWrapper86_f10008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 7) = a (.wire 47 19) * a (.virt 8854) := by
  have c43149 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43150 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43151 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_1
  simp only [← c43149, ← c43150, ← c43151] at e_688_1
  have hr := e_688_1
  linear_combination hr

theorem publicBatchWrapper86_f10009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 11) = a (.wire 47 19) * a (.virt 8855) := by
  have c43152 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43153 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43154 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_2
  simp only [← c43152, ← c43153, ← c43154] at e_688_2
  have hr := e_688_2
  linear_combination hr

theorem publicBatchWrapper86_f10010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 15) = a (.wire 47 19) * a (.virt 8856) := by
  have c43155 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43156 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43157 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_3
  simp only [← c43155, ← c43156, ← c43157] at e_688_3
  have hr := e_688_3
  linear_combination hr

theorem publicBatchWrapper86_f10011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 19) = a (.wire 47 19) * a (.virt 8857) := by
  have c43158 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43159 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43160 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_4
  simp only [← c43158, ← c43159, ← c43160] at e_688_4
  have hr := e_688_4
  linear_combination hr

theorem publicBatchWrapper86_f10012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 23) = a (.wire 47 19) * a (.virt 8858) := by
  have c43161 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43162 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43163 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_5
  simp only [← c43161, ← c43162, ← c43163] at e_688_5
  have hr := e_688_5
  linear_combination hr

theorem publicBatchWrapper86_f10013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 27) = a (.wire 47 19) * a (.virt 8859) := by
  have c43164 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43165 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43166 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_6
  simp only [← c43164, ← c43165, ← c43166] at e_688_6
  have hr := e_688_6
  linear_combination hr

theorem publicBatchWrapper86_f10014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 31) = a (.wire 47 19) * a (.virt 8860) := by
  have c43167 := (publicBatchWrapper86_copies1348 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43168 := (publicBatchWrapper86_copies1349 a h).1
  have c43169 := (publicBatchWrapper86_copies1349 a h).2.1
  have e_688_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_7
  simp only [← c43167, ← c43168, ← c43169] at e_688_7
  have hr := e_688_7
  linear_combination hr

theorem publicBatchWrapper86_f10015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 35) = a (.wire 47 19) * a (.virt 8861) := by
  have c43170 := (publicBatchWrapper86_copies1349 a h).2.2.1
  have c43171 := (publicBatchWrapper86_copies1349 a h).2.2.2.1
  have c43172 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.1
  have e_688_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_8
  simp only [← c43170, ← c43171, ← c43172] at e_688_8
  have hr := e_688_8
  linear_combination hr

theorem publicBatchWrapper86_f10016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 39) = a (.wire 47 19) * a (.virt 8862) := by
  have c43173 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.1
  have c43174 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.1
  have c43175 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.1
  have e_688_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_9
  simp only [← c43173, ← c43174, ← c43175] at e_688_9
  have hr := e_688_9
  linear_combination hr

theorem publicBatchWrapper86_f10017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 43) = a (.wire 47 19) * a (.virt 8863) := by
  have c43176 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.1
  have c43177 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.1
  have c43178 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_688_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_10
  simp only [← c43176, ← c43177, ← c43178] at e_688_10
  have hr := e_688_10
  linear_combination hr

theorem publicBatchWrapper86_f10018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 47) = a (.wire 47 19) * a (.virt 8864) := by
  have c43179 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43180 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43181 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_11
  simp only [← c43179, ← c43180, ← c43181] at e_688_11
  have hr := e_688_11
  linear_combination hr

theorem publicBatchWrapper86_f10019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 51) = a (.wire 47 19) * a (.virt 8865) := by
  have c43182 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43183 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43184 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_12
  simp only [← c43182, ← c43183, ← c43184] at e_688_12
  have hr := e_688_12
  linear_combination hr

theorem publicBatchWrapper86_f10020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 55) = a (.wire 47 19) * a (.virt 8866) := by
  have c43185 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43186 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43187 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_13
  simp only [← c43185, ← c43186, ← c43187] at e_688_13
  have hr := e_688_13
  linear_combination hr

theorem publicBatchWrapper86_f10021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 59) = a (.wire 47 19) * a (.virt 8867) := by
  have c43188 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43189 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43190 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_14
  simp only [← c43188, ← c43189, ← c43190] at e_688_14
  have hr := e_688_14
  linear_combination hr

theorem publicBatchWrapper86_f10022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 63) = a (.wire 47 19) * a (.virt 8868) := by
  have c43191 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43192 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43193 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_15
  simp only [← c43191, ← c43192, ← c43193] at e_688_15
  have hr := e_688_15
  linear_combination hr

theorem publicBatchWrapper86_f10023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 67) = a (.wire 47 19) * a (.virt 8869) := by
  have c43194 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43195 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43196 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_688_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_16
  simp only [← c43194, ← c43195, ← c43196] at e_688_16
  have hr := e_688_16
  linear_combination hr

theorem publicBatchWrapper86_f10024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 71) = a (.wire 47 19) * a (.virt 8870) := by
  have c43197 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43198 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43199 := (publicBatchWrapper86_copies1349 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_688_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_17
  simp only [← c43197, ← c43198, ← c43199] at e_688_17
  have hr := e_688_17
  linear_combination hr

theorem publicBatchWrapper86_f10025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 75) = a (.wire 47 19) * a (.virt 8871) := by
  have c43200 := (publicBatchWrapper86_copies1350 a h).1
  have c43201 := (publicBatchWrapper86_copies1350 a h).2.1
  have c43202 := (publicBatchWrapper86_copies1350 a h).2.2.1
  have e_688_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_18
  simp only [← c43200, ← c43201, ← c43202] at e_688_18
  have hr := e_688_18
  linear_combination hr

theorem publicBatchWrapper86_f10026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 688 79) = a (.wire 47 19) * a (.virt 8872) := by
  have c43203 := (publicBatchWrapper86_copies1350 a h).2.2.2.1
  have c43204 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.1
  have c43205 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.1
  have e_688_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row688 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_688_19
  simp only [← c43203, ← c43204, ← c43205] at e_688_19
  have hr := e_688_19
  linear_combination hr

theorem publicBatchWrapper86_f10027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 3) = a (.wire 47 19) * a (.virt 8873) := by
  have c43206 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.1
  have c43207 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.1
  have c43208 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.1
  have e_689_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_0
  simp only [← c43206, ← c43207, ← c43208] at e_689_0
  have hr := e_689_0
  linear_combination hr

theorem publicBatchWrapper86_f10028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 7) = a (.wire 47 19) * a (.virt 8874) := by
  have c43209 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.1
  have c43210 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43211 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_1
  simp only [← c43209, ← c43210, ← c43211] at e_689_1
  have hr := e_689_1
  linear_combination hr

theorem publicBatchWrapper86_f10029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 11) = a (.wire 47 19) * a (.virt 8875) := by
  have c43212 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43213 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43214 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_2
  simp only [← c43212, ← c43213, ← c43214] at e_689_2
  have hr := e_689_2
  linear_combination hr

theorem publicBatchWrapper86_f10030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 15) = a (.wire 47 19) * a (.virt 8876) := by
  have c43215 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43216 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43217 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_3
  simp only [← c43215, ← c43216, ← c43217] at e_689_3
  have hr := e_689_3
  linear_combination hr

theorem publicBatchWrapper86_f10031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 19) = a (.wire 47 19) * a (.virt 8877) := by
  have c43218 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43219 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43220 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_4
  simp only [← c43218, ← c43219, ← c43220] at e_689_4
  have hr := e_689_4
  linear_combination hr

theorem publicBatchWrapper86_f10032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 23) = a (.wire 47 19) * a (.virt 8878) := by
  have c43221 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43222 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43223 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_5
  simp only [← c43221, ← c43222, ← c43223] at e_689_5
  have hr := e_689_5
  linear_combination hr

theorem publicBatchWrapper86_f10033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 27) = a (.wire 47 19) * a (.virt 8879) := by
  have c43224 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43225 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43226 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_6
  simp only [← c43224, ← c43225, ← c43226] at e_689_6
  have hr := e_689_6
  linear_combination hr

theorem publicBatchWrapper86_f10034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 31) = a (.wire 47 19) * a (.virt 8880) := by
  have c43227 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43228 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43229 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_7
  simp only [← c43227, ← c43228, ← c43229] at e_689_7
  have hr := e_689_7
  linear_combination hr

theorem publicBatchWrapper86_f10035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 35) = a (.wire 47 19) * a (.virt 8881) := by
  have c43230 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43231 := (publicBatchWrapper86_copies1350 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43232 := (publicBatchWrapper86_copies1351 a h).1
  have e_689_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_8
  simp only [← c43230, ← c43231, ← c43232] at e_689_8
  have hr := e_689_8
  linear_combination hr

theorem publicBatchWrapper86_f10036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 39) = a (.wire 47 19) * a (.virt 8882) := by
  have c43233 := (publicBatchWrapper86_copies1351 a h).2.1
  have c43234 := (publicBatchWrapper86_copies1351 a h).2.2.1
  have c43235 := (publicBatchWrapper86_copies1351 a h).2.2.2.1
  have e_689_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_9
  simp only [← c43233, ← c43234, ← c43235] at e_689_9
  have hr := e_689_9
  linear_combination hr

theorem publicBatchWrapper86_f10037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 43) = a (.wire 47 19) * a (.virt 8883) := by
  have c43236 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.1
  have c43237 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.1
  have c43238 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.1
  have e_689_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_10
  simp only [← c43236, ← c43237, ← c43238] at e_689_10
  have hr := e_689_10
  linear_combination hr

theorem publicBatchWrapper86_f10038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 47) = a (.wire 47 19) * a (.virt 8884) := by
  have c43239 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.1
  have c43240 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.1
  have c43241 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.1
  have e_689_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_11
  simp only [← c43239, ← c43240, ← c43241] at e_689_11
  have hr := e_689_11
  linear_combination hr

theorem publicBatchWrapper86_f10039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 51) = a (.wire 47 19) * a (.virt 8885) := by
  have c43242 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43243 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43244 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_12
  simp only [← c43242, ← c43243, ← c43244] at e_689_12
  have hr := e_689_12
  linear_combination hr

theorem publicBatchWrapper86_f10040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 55) = a (.wire 47 19) * a (.virt 8886) := by
  have c43245 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43246 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43247 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_13
  simp only [← c43245, ← c43246, ← c43247] at e_689_13
  have hr := e_689_13
  linear_combination hr

theorem publicBatchWrapper86_f10041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 59) = a (.wire 47 19) * a (.virt 8887) := by
  have c43248 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43249 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43250 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_14
  simp only [← c43248, ← c43249, ← c43250] at e_689_14
  have hr := e_689_14
  linear_combination hr

theorem publicBatchWrapper86_f10042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 63) = a (.wire 47 19) * a (.virt 8888) := by
  have c43251 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43252 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43253 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_15
  simp only [← c43251, ← c43252, ← c43253] at e_689_15
  have hr := e_689_15
  linear_combination hr

theorem publicBatchWrapper86_f10043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 67) = a (.wire 47 19) * a (.virt 8889) := by
  have c43254 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43255 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43256 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_16
  simp only [← c43254, ← c43255, ← c43256] at e_689_16
  have hr := e_689_16
  linear_combination hr

theorem publicBatchWrapper86_f10044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 71) = a (.wire 47 19) * a (.virt 8890) := by
  have c43257 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43258 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43259 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_17
  simp only [← c43257, ← c43258, ← c43259] at e_689_17
  have hr := e_689_17
  linear_combination hr

theorem publicBatchWrapper86_f10045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 75) = a (.wire 47 19) * a (.virt 8891) := by
  have c43260 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43261 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43262 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_689_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_18
  simp only [← c43260, ← c43261, ← c43262] at e_689_18
  have hr := e_689_18
  linear_combination hr

theorem publicBatchWrapper86_f10046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 689 79) = a (.wire 47 19) * a (.virt 8892) := by
  have c43263 := (publicBatchWrapper86_copies1351 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43264 := (publicBatchWrapper86_copies1352 a h).1
  have c43265 := (publicBatchWrapper86_copies1352 a h).2.1
  have e_689_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row689 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_689_19
  simp only [← c43263, ← c43264, ← c43265] at e_689_19
  have hr := e_689_19
  linear_combination hr

theorem publicBatchWrapper86_f10047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 3) = a (.wire 47 19) * a (.virt 8893) := by
  have c43266 := (publicBatchWrapper86_copies1352 a h).2.2.1
  have c43267 := (publicBatchWrapper86_copies1352 a h).2.2.2.1
  have c43268 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.1
  have e_690_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_0
  simp only [← c43266, ← c43267, ← c43268] at e_690_0
  have hr := e_690_0
  linear_combination hr

theorem publicBatchWrapper86_f10048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 7) = a (.wire 47 19) * a (.virt 8894) := by
  have c43269 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.1
  have c43270 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.1
  have c43271 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.1
  have e_690_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_1
  simp only [← c43269, ← c43270, ← c43271] at e_690_1
  have hr := e_690_1
  linear_combination hr

theorem publicBatchWrapper86_f10049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 11) = a (.wire 47 19) * a (.virt 8895) := by
  have c43272 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.1
  have c43273 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.1
  have c43274 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_690_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_2
  simp only [← c43272, ← c43273, ← c43274] at e_690_2
  have hr := e_690_2
  linear_combination hr

theorem publicBatchWrapper86_f10050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 15) = a (.wire 47 19) * a (.virt 8896) := by
  have c43275 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43276 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43277 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_3
  simp only [← c43275, ← c43276, ← c43277] at e_690_3
  have hr := e_690_3
  linear_combination hr

theorem publicBatchWrapper86_f10051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 19) = a (.wire 47 19) * a (.virt 8897) := by
  have c43278 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43279 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43280 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_4
  simp only [← c43278, ← c43279, ← c43280] at e_690_4
  have hr := e_690_4
  linear_combination hr

theorem publicBatchWrapper86_f10052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 23) = a (.wire 47 19) * a (.virt 8898) := by
  have c43281 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43282 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43283 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_5
  simp only [← c43281, ← c43282, ← c43283] at e_690_5
  have hr := e_690_5
  linear_combination hr

theorem publicBatchWrapper86_f10053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 27) = a (.wire 47 19) * a (.virt 8899) := by
  have c43284 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43285 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43286 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_6
  simp only [← c43284, ← c43285, ← c43286] at e_690_6
  have hr := e_690_6
  linear_combination hr

theorem publicBatchWrapper86_f10054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 31) = a (.wire 47 19) * a (.virt 8900) := by
  have c43287 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43288 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43289 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_7
  simp only [← c43287, ← c43288, ← c43289] at e_690_7
  have hr := e_690_7
  linear_combination hr

theorem publicBatchWrapper86_f10055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 35) = a (.wire 47 19) * a (.virt 8901) := by
  have c43290 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43291 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43292 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_8
  simp only [← c43290, ← c43291, ← c43292] at e_690_8
  have hr := e_690_8
  linear_combination hr

theorem publicBatchWrapper86_f10056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 39) = a (.wire 47 19) * a (.virt 8902) := by
  have c43293 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43294 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43295 := (publicBatchWrapper86_copies1352 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_690_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_9
  simp only [← c43293, ← c43294, ← c43295] at e_690_9
  have hr := e_690_9
  linear_combination hr

theorem publicBatchWrapper86_f10057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 43) = a (.wire 47 19) * a (.virt 8903) := by
  have c43296 := (publicBatchWrapper86_copies1353 a h).1
  have c43297 := (publicBatchWrapper86_copies1353 a h).2.1
  have c43298 := (publicBatchWrapper86_copies1353 a h).2.2.1
  have e_690_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_10
  simp only [← c43296, ← c43297, ← c43298] at e_690_10
  have hr := e_690_10
  linear_combination hr

theorem publicBatchWrapper86_f10058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 47) = a (.wire 47 19) * a (.virt 8904) := by
  have c43299 := (publicBatchWrapper86_copies1353 a h).2.2.2.1
  have c43300 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.1
  have c43301 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.1
  have e_690_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_11
  simp only [← c43299, ← c43300, ← c43301] at e_690_11
  have hr := e_690_11
  linear_combination hr

theorem publicBatchWrapper86_f10059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 51) = a (.wire 47 19) * a (.virt 8905) := by
  have c43302 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.1
  have c43303 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.1
  have c43304 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.1
  have e_690_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_12
  simp only [← c43302, ← c43303, ← c43304] at e_690_12
  have hr := e_690_12
  linear_combination hr

theorem publicBatchWrapper86_f10060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 55) = a (.wire 47 19) * a (.virt 8906) := by
  have c43305 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.1
  have c43306 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43307 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_13
  simp only [← c43305, ← c43306, ← c43307] at e_690_13
  have hr := e_690_13
  linear_combination hr

theorem publicBatchWrapper86_f10061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 59) = a (.wire 47 19) * a (.virt 8907) := by
  have c43308 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43309 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43310 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_14
  simp only [← c43308, ← c43309, ← c43310] at e_690_14
  have hr := e_690_14
  linear_combination hr

theorem publicBatchWrapper86_f10062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 63) = a (.wire 47 19) * a (.virt 8908) := by
  have c43311 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43312 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43313 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_15
  simp only [← c43311, ← c43312, ← c43313] at e_690_15
  have hr := e_690_15
  linear_combination hr

theorem publicBatchWrapper86_f10063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 67) = a (.wire 47 19) * a (.virt 8909) := by
  have c43314 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43315 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43316 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_16
  simp only [← c43314, ← c43315, ← c43316] at e_690_16
  have hr := e_690_16
  linear_combination hr

theorem publicBatchWrapper86_f10064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 71) = a (.wire 47 19) * a (.virt 8910) := by
  have c43317 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43318 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43319 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_17
  simp only [← c43317, ← c43318, ← c43319] at e_690_17
  have hr := e_690_17
  linear_combination hr

theorem publicBatchWrapper86_f10065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 75) = a (.wire 47 19) * a (.virt 8911) := by
  have c43320 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43321 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43322 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_18
  simp only [← c43320, ← c43321, ← c43322] at e_690_18
  have hr := e_690_18
  linear_combination hr

theorem publicBatchWrapper86_f10066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 690 79) = a (.wire 47 19) * a (.virt 8912) := by
  have c43323 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43324 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43325 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_690_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row690 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_690_19
  simp only [← c43323, ← c43324, ← c43325] at e_690_19
  have hr := e_690_19
  linear_combination hr

theorem publicBatchWrapper86_f10067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 3) = a (.wire 47 19) * a (.virt 8913) := by
  have c43326 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43327 := (publicBatchWrapper86_copies1353 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43328 := (publicBatchWrapper86_copies1354 a h).1
  have e_691_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_0
  simp only [← c43326, ← c43327, ← c43328] at e_691_0
  have hr := e_691_0
  linear_combination hr

theorem publicBatchWrapper86_f10068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 7) = a (.wire 47 19) * a (.virt 8914) := by
  have c43329 := (publicBatchWrapper86_copies1354 a h).2.1
  have c43330 := (publicBatchWrapper86_copies1354 a h).2.2.1
  have c43331 := (publicBatchWrapper86_copies1354 a h).2.2.2.1
  have e_691_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_1
  simp only [← c43329, ← c43330, ← c43331] at e_691_1
  have hr := e_691_1
  linear_combination hr

theorem publicBatchWrapper86_f10069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 11) = a (.wire 47 19) * a (.virt 8915) := by
  have c43332 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.1
  have c43333 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.1
  have c43334 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.1
  have e_691_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_2
  simp only [← c43332, ← c43333, ← c43334] at e_691_2
  have hr := e_691_2
  linear_combination hr

theorem publicBatchWrapper86_f10070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 15) = a (.wire 47 19) * a (.virt 8916) := by
  have c43335 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.1
  have c43336 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.1
  have c43337 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.1
  have e_691_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_3
  simp only [← c43335, ← c43336, ← c43337] at e_691_3
  have hr := e_691_3
  linear_combination hr

theorem publicBatchWrapper86_f10071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 19) = a (.wire 47 19) * a (.virt 8917) := by
  have c43338 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43339 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43340 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_4
  simp only [← c43338, ← c43339, ← c43340] at e_691_4
  have hr := e_691_4
  linear_combination hr

theorem publicBatchWrapper86_f10072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 23) = a (.wire 47 19) * a (.virt 8918) := by
  have c43341 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43342 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43343 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_5
  simp only [← c43341, ← c43342, ← c43343] at e_691_5
  have hr := e_691_5
  linear_combination hr

theorem publicBatchWrapper86_f10073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 27) = a (.wire 47 19) * a (.virt 8919) := by
  have c43344 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43345 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43346 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_6
  simp only [← c43344, ← c43345, ← c43346] at e_691_6
  have hr := e_691_6
  linear_combination hr

theorem publicBatchWrapper86_f10074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 31) = a (.wire 47 19) * a (.virt 8920) := by
  have c43347 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43348 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43349 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_7
  simp only [← c43347, ← c43348, ← c43349] at e_691_7
  have hr := e_691_7
  linear_combination hr

theorem publicBatchWrapper86_f10075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 35) = a (.wire 47 19) * a (.virt 8921) := by
  have c43350 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43351 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43352 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_8
  simp only [← c43350, ← c43351, ← c43352] at e_691_8
  have hr := e_691_8
  linear_combination hr

theorem publicBatchWrapper86_f10076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 39) = a (.wire 47 19) * a (.virt 8922) := by
  have c43353 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43354 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43355 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_9
  simp only [← c43353, ← c43354, ← c43355] at e_691_9
  have hr := e_691_9
  linear_combination hr

theorem publicBatchWrapper86_f10077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 43) = a (.wire 47 19) * a (.virt 8923) := by
  have c43356 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43357 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43358 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_10
  simp only [← c43356, ← c43357, ← c43358] at e_691_10
  have hr := e_691_10
  linear_combination hr

theorem publicBatchWrapper86_f10078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 47) = a (.wire 47 19) * a (.virt 8924) := by
  have c43359 := (publicBatchWrapper86_copies1354 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43360 := (publicBatchWrapper86_copies1355 a h).1
  have c43361 := (publicBatchWrapper86_copies1355 a h).2.1
  have e_691_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_11
  simp only [← c43359, ← c43360, ← c43361] at e_691_11
  have hr := e_691_11
  linear_combination hr

theorem publicBatchWrapper86_f10079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 51) = a (.wire 47 19) * a (.virt 8925) := by
  have c43362 := (publicBatchWrapper86_copies1355 a h).2.2.1
  have c43363 := (publicBatchWrapper86_copies1355 a h).2.2.2.1
  have c43364 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.1
  have e_691_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_12
  simp only [← c43362, ← c43363, ← c43364] at e_691_12
  have hr := e_691_12
  linear_combination hr

theorem publicBatchWrapper86_f10080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 55) = a (.wire 47 19) * a (.virt 8926) := by
  have c43365 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.1
  have c43366 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.1
  have c43367 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.1
  have e_691_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_13
  simp only [← c43365, ← c43366, ← c43367] at e_691_13
  have hr := e_691_13
  linear_combination hr

theorem publicBatchWrapper86_f10081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 59) = a (.wire 47 19) * a (.virt 8927) := by
  have c43368 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.1
  have c43369 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.1
  have c43370 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_691_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_14
  simp only [← c43368, ← c43369, ← c43370] at e_691_14
  have hr := e_691_14
  linear_combination hr

theorem publicBatchWrapper86_f10082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 63) = a (.wire 47 19) * a (.virt 8928) := by
  have c43371 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43372 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43373 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_15
  simp only [← c43371, ← c43372, ← c43373] at e_691_15
  have hr := e_691_15
  linear_combination hr

theorem publicBatchWrapper86_f10083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 67) = a (.wire 47 19) * a (.virt 8929) := by
  have c43374 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43375 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43376 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_16
  simp only [← c43374, ← c43375, ← c43376] at e_691_16
  have hr := e_691_16
  linear_combination hr

theorem publicBatchWrapper86_f10084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 71) = a (.wire 47 19) * a (.virt 8930) := by
  have c43377 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43378 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43379 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_17
  simp only [← c43377, ← c43378, ← c43379] at e_691_17
  have hr := e_691_17
  linear_combination hr

theorem publicBatchWrapper86_f10085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 75) = a (.wire 47 19) * a (.virt 8931) := by
  have c43380 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43381 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43382 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_18
  simp only [← c43380, ← c43381, ← c43382] at e_691_18
  have hr := e_691_18
  linear_combination hr

theorem publicBatchWrapper86_f10086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 691 79) = a (.wire 47 19) * a (.virt 8932) := by
  have c43383 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43384 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43385 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_691_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row691 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_691_19
  simp only [← c43383, ← c43384, ← c43385] at e_691_19
  have hr := e_691_19
  linear_combination hr

theorem publicBatchWrapper86_f10087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 3) = a (.wire 47 19) * a (.virt 8933) := by
  have c43386 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43387 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43388 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_0
  simp only [← c43386, ← c43387, ← c43388] at e_692_0
  have hr := e_692_0
  linear_combination hr

theorem publicBatchWrapper86_f10088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 7) = a (.wire 47 19) * a (.virt 8934) := by
  have c43389 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43390 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43391 := (publicBatchWrapper86_copies1355 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_692_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_1
  simp only [← c43389, ← c43390, ← c43391] at e_692_1
  have hr := e_692_1
  linear_combination hr

theorem publicBatchWrapper86_f10089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 11) = a (.wire 47 19) * a (.virt 8935) := by
  have c43392 := (publicBatchWrapper86_copies1356 a h).1
  have c43393 := (publicBatchWrapper86_copies1356 a h).2.1
  have c43394 := (publicBatchWrapper86_copies1356 a h).2.2.1
  have e_692_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_2
  simp only [← c43392, ← c43393, ← c43394] at e_692_2
  have hr := e_692_2
  linear_combination hr

theorem publicBatchWrapper86_f10090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 15) = a (.wire 47 19) * a (.virt 8936) := by
  have c43395 := (publicBatchWrapper86_copies1356 a h).2.2.2.1
  have c43396 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.1
  have c43397 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.1
  have e_692_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_3
  simp only [← c43395, ← c43396, ← c43397] at e_692_3
  have hr := e_692_3
  linear_combination hr

theorem publicBatchWrapper86_f10091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 19) = a (.wire 47 19) * a (.virt 8937) := by
  have c43398 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.1
  have c43399 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.1
  have c43400 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.1
  have e_692_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_4
  simp only [← c43398, ← c43399, ← c43400] at e_692_4
  have hr := e_692_4
  linear_combination hr

theorem publicBatchWrapper86_f10092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 23) = a (.wire 47 19) * a (.virt 8938) := by
  have c43401 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.1
  have c43402 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43403 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_5
  simp only [← c43401, ← c43402, ← c43403] at e_692_5
  have hr := e_692_5
  linear_combination hr

theorem publicBatchWrapper86_f10093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 27) = a (.wire 47 19) * a (.virt 8939) := by
  have c43404 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43405 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43406 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_6
  simp only [← c43404, ← c43405, ← c43406] at e_692_6
  have hr := e_692_6
  linear_combination hr

theorem publicBatchWrapper86_f10094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 31) = a (.wire 47 19) * a (.virt 8940) := by
  have c43407 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43408 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43409 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_7
  simp only [← c43407, ← c43408, ← c43409] at e_692_7
  have hr := e_692_7
  linear_combination hr

theorem publicBatchWrapper86_f10095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 35) = a (.wire 47 19) * a (.virt 8941) := by
  have c43410 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43411 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43412 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_8
  simp only [← c43410, ← c43411, ← c43412] at e_692_8
  have hr := e_692_8
  linear_combination hr

theorem publicBatchWrapper86_f10096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 39) = a (.wire 47 19) * a (.virt 8942) := by
  have c43413 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43414 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43415 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_9
  simp only [← c43413, ← c43414, ← c43415] at e_692_9
  have hr := e_692_9
  linear_combination hr

theorem publicBatchWrapper86_f10097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 43) = a (.wire 47 19) * a (.virt 8943) := by
  have c43416 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43417 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43418 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_10
  simp only [← c43416, ← c43417, ← c43418] at e_692_10
  have hr := e_692_10
  linear_combination hr

theorem publicBatchWrapper86_f10098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 47) = a (.wire 47 19) * a (.virt 8944) := by
  have c43419 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43420 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43421 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_11
  simp only [← c43419, ← c43420, ← c43421] at e_692_11
  have hr := e_692_11
  linear_combination hr

theorem publicBatchWrapper86_f10099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 51) = a (.wire 47 19) * a (.virt 8945) := by
  have c43422 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43423 := (publicBatchWrapper86_copies1356 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43424 := (publicBatchWrapper86_copies1357 a h).1
  have e_692_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_12
  simp only [← c43422, ← c43423, ← c43424] at e_692_12
  have hr := e_692_12
  linear_combination hr

theorem publicBatchWrapper86_f10100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 55) = a (.wire 47 19) * a (.virt 8946) := by
  have c43425 := (publicBatchWrapper86_copies1357 a h).2.1
  have c43426 := (publicBatchWrapper86_copies1357 a h).2.2.1
  have c43427 := (publicBatchWrapper86_copies1357 a h).2.2.2.1
  have e_692_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_13
  simp only [← c43425, ← c43426, ← c43427] at e_692_13
  have hr := e_692_13
  linear_combination hr

theorem publicBatchWrapper86_f10101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 59) = a (.wire 47 19) * a (.virt 8947) := by
  have c43428 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.1
  have c43429 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.1
  have c43430 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.1
  have e_692_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_14
  simp only [← c43428, ← c43429, ← c43430] at e_692_14
  have hr := e_692_14
  linear_combination hr

theorem publicBatchWrapper86_f10102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 63) = a (.wire 47 19) * a (.virt 8948) := by
  have c43431 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.1
  have c43432 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.1
  have c43433 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.1
  have e_692_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_15
  simp only [← c43431, ← c43432, ← c43433] at e_692_15
  have hr := e_692_15
  linear_combination hr

theorem publicBatchWrapper86_f10103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 67) = a (.wire 47 19) * a (.virt 8949) := by
  have c43434 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43435 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43436 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_16
  simp only [← c43434, ← c43435, ← c43436] at e_692_16
  have hr := e_692_16
  linear_combination hr

theorem publicBatchWrapper86_f10104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 71) = a (.wire 47 19) * a (.virt 8950) := by
  have c43437 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43438 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43439 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_17
  simp only [← c43437, ← c43438, ← c43439] at e_692_17
  have hr := e_692_17
  linear_combination hr

theorem publicBatchWrapper86_f10105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 75) = a (.wire 47 19) * a (.virt 8951) := by
  have c43440 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43441 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43442 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_18
  simp only [← c43440, ← c43441, ← c43442] at e_692_18
  have hr := e_692_18
  linear_combination hr

theorem publicBatchWrapper86_f10106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 692 79) = a (.wire 47 19) * a (.virt 8952) := by
  have c43443 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43444 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43445 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_692_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row692 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_692_19
  simp only [← c43443, ← c43444, ← c43445] at e_692_19
  have hr := e_692_19
  linear_combination hr

theorem publicBatchWrapper86_f10107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 3) = a (.wire 47 19) * a (.virt 8953) := by
  have c43446 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43447 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43448 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_0
  simp only [← c43446, ← c43447, ← c43448] at e_693_0
  have hr := e_693_0
  linear_combination hr

theorem publicBatchWrapper86_f10108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 7) = a (.wire 47 19) * a (.virt 8954) := by
  have c43449 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43450 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43451 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_1
  simp only [← c43449, ← c43450, ← c43451] at e_693_1
  have hr := e_693_1
  linear_combination hr

theorem publicBatchWrapper86_f10109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 11) = a (.wire 47 19) * a (.virt 8955) := by
  have c43452 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43453 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43454 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_2
  simp only [← c43452, ← c43453, ← c43454] at e_693_2
  have hr := e_693_2
  linear_combination hr

theorem publicBatchWrapper86_f10110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 15) = a (.wire 47 19) * a (.virt 8956) := by
  have c43455 := (publicBatchWrapper86_copies1357 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43456 := (publicBatchWrapper86_copies1358 a h).1
  have c43457 := (publicBatchWrapper86_copies1358 a h).2.1
  have e_693_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_3
  simp only [← c43455, ← c43456, ← c43457] at e_693_3
  have hr := e_693_3
  linear_combination hr

theorem publicBatchWrapper86_f10111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 19) = a (.wire 47 19) * a (.virt 8957) := by
  have c43458 := (publicBatchWrapper86_copies1358 a h).2.2.1
  have c43459 := (publicBatchWrapper86_copies1358 a h).2.2.2.1
  have c43460 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.1
  have e_693_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_4
  simp only [← c43458, ← c43459, ← c43460] at e_693_4
  have hr := e_693_4
  linear_combination hr

theorem publicBatchWrapper86_f10112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 23) = a (.wire 47 19) * a (.virt 8958) := by
  have c43461 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.1
  have c43462 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.1
  have c43463 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.1
  have e_693_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_5
  simp only [← c43461, ← c43462, ← c43463] at e_693_5
  have hr := e_693_5
  linear_combination hr

theorem publicBatchWrapper86_f10113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 27) = a (.wire 47 19) * a (.virt 8959) := by
  have c43464 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.1
  have c43465 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.1
  have c43466 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_693_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_6
  simp only [← c43464, ← c43465, ← c43466] at e_693_6
  have hr := e_693_6
  linear_combination hr

theorem publicBatchWrapper86_f10114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 31) = a (.wire 47 19) * a (.virt 8960) := by
  have c43467 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43468 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43469 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_7
  simp only [← c43467, ← c43468, ← c43469] at e_693_7
  have hr := e_693_7
  linear_combination hr

theorem publicBatchWrapper86_f10115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 35) = a (.wire 47 19) * a (.virt 8961) := by
  have c43470 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43471 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43472 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_8
  simp only [← c43470, ← c43471, ← c43472] at e_693_8
  have hr := e_693_8
  linear_combination hr

theorem publicBatchWrapper86_f10116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 39) = a (.wire 47 19) * a (.virt 8962) := by
  have c43473 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43474 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43475 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_9
  simp only [← c43473, ← c43474, ← c43475] at e_693_9
  have hr := e_693_9
  linear_combination hr

theorem publicBatchWrapper86_f10117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 43) = a (.wire 47 19) * a (.virt 8963) := by
  have c43476 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43477 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43478 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_10
  simp only [← c43476, ← c43477, ← c43478] at e_693_10
  have hr := e_693_10
  linear_combination hr

theorem publicBatchWrapper86_f10118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 47) = a (.wire 47 19) * a (.virt 8964) := by
  have c43479 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43480 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43481 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_11
  simp only [← c43479, ← c43480, ← c43481] at e_693_11
  have hr := e_693_11
  linear_combination hr

theorem publicBatchWrapper86_f10119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 51) = a (.wire 47 19) * a (.virt 8965) := by
  have c43482 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43483 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43484 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_12
  simp only [← c43482, ← c43483, ← c43484] at e_693_12
  have hr := e_693_12
  linear_combination hr

theorem publicBatchWrapper86_f10120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 55) = a (.wire 47 19) * a (.virt 8966) := by
  have c43485 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43486 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43487 := (publicBatchWrapper86_copies1358 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_693_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_13
  simp only [← c43485, ← c43486, ← c43487] at e_693_13
  have hr := e_693_13
  linear_combination hr

theorem publicBatchWrapper86_f10121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 59) = a (.wire 47 19) * a (.virt 8967) := by
  have c43488 := (publicBatchWrapper86_copies1359 a h).1
  have c43489 := (publicBatchWrapper86_copies1359 a h).2.1
  have c43490 := (publicBatchWrapper86_copies1359 a h).2.2.1
  have e_693_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_14
  simp only [← c43488, ← c43489, ← c43490] at e_693_14
  have hr := e_693_14
  linear_combination hr

theorem publicBatchWrapper86_f10122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 63) = a (.wire 47 19) * a (.virt 8968) := by
  have c43491 := (publicBatchWrapper86_copies1359 a h).2.2.2.1
  have c43492 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.1
  have c43493 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.1
  have e_693_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_15
  simp only [← c43491, ← c43492, ← c43493] at e_693_15
  have hr := e_693_15
  linear_combination hr

theorem publicBatchWrapper86_f10123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 67) = a (.wire 47 19) * a (.virt 8969) := by
  have c43494 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.1
  have c43495 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.1
  have c43496 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.1
  have e_693_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_16
  simp only [← c43494, ← c43495, ← c43496] at e_693_16
  have hr := e_693_16
  linear_combination hr

theorem publicBatchWrapper86_f10124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 71) = a (.wire 47 55) * a (.virt 9010) := by
  have c43497 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.1
  have c43498 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43499 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_17
  simp only [← c43497, ← c43498, ← c43499] at e_693_17
  have hr := e_693_17
  linear_combination hr

theorem publicBatchWrapper86_f10125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 75) = a (.wire 47 55) * a (.virt 9011) := by
  have c43500 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43501 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43502 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_18
  simp only [← c43500, ← c43501, ← c43502] at e_693_18
  have hr := e_693_18
  linear_combination hr

theorem publicBatchWrapper86_f10126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 693 79) = a (.wire 47 55) * a (.virt 9012) := by
  have c43503 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43504 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43505 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_693_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row693 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_693_19
  simp only [← c43503, ← c43504, ← c43505] at e_693_19
  have hr := e_693_19
  linear_combination hr

theorem publicBatchWrapper86_f10127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 3) = a (.wire 47 55) * a (.virt 9013) := by
  have c43506 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43507 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43508 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_0
  simp only [← c43506, ← c43507, ← c43508] at e_694_0
  have hr := e_694_0
  linear_combination hr

theorem publicBatchWrapper86_f10128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 7) = a (.wire 47 55) * a (.virt 9014) := by
  have c43509 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43510 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43511 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_1
  simp only [← c43509, ← c43510, ← c43511] at e_694_1
  have hr := e_694_1
  linear_combination hr

theorem publicBatchWrapper86_f10129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 11) = a (.wire 47 55) * a (.virt 9015) := by
  have c43512 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43513 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43514 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_2
  simp only [← c43512, ← c43513, ← c43514] at e_694_2
  have hr := e_694_2
  linear_combination hr

theorem publicBatchWrapper86_f10130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 15) = a (.wire 47 55) * a (.virt 9016) := by
  have c43515 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43516 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43517 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_3
  simp only [← c43515, ← c43516, ← c43517] at e_694_3
  have hr := e_694_3
  linear_combination hr

theorem publicBatchWrapper86_f10131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 19) = a (.wire 47 55) * a (.virt 9017) := by
  have c43518 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43519 := (publicBatchWrapper86_copies1359 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43520 := (publicBatchWrapper86_copies1360 a h).1
  have e_694_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_4
  simp only [← c43518, ← c43519, ← c43520] at e_694_4
  have hr := e_694_4
  linear_combination hr

theorem publicBatchWrapper86_f10132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 23) = a (.wire 47 55) * a (.virt 9018) := by
  have c43521 := (publicBatchWrapper86_copies1360 a h).2.1
  have c43522 := (publicBatchWrapper86_copies1360 a h).2.2.1
  have c43523 := (publicBatchWrapper86_copies1360 a h).2.2.2.1
  have e_694_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_5
  simp only [← c43521, ← c43522, ← c43523] at e_694_5
  have hr := e_694_5
  linear_combination hr

theorem publicBatchWrapper86_f10133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 27) = a (.wire 47 55) * a (.virt 9019) := by
  have c43524 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.1
  have c43525 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.1
  have c43526 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.1
  have e_694_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_6
  simp only [← c43524, ← c43525, ← c43526] at e_694_6
  have hr := e_694_6
  linear_combination hr

theorem publicBatchWrapper86_f10134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 31) = a (.wire 47 55) * a (.virt 9020) := by
  have c43527 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.1
  have c43528 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.1
  have c43529 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.1
  have e_694_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_7
  simp only [← c43527, ← c43528, ← c43529] at e_694_7
  have hr := e_694_7
  linear_combination hr

theorem publicBatchWrapper86_f10135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 35) = a (.wire 47 55) * a (.virt 9021) := by
  have c43530 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43531 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43532 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_8
  simp only [← c43530, ← c43531, ← c43532] at e_694_8
  have hr := e_694_8
  linear_combination hr

theorem publicBatchWrapper86_f10136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 39) = a (.wire 47 55) * a (.virt 9022) := by
  have c43533 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43534 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43535 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_9
  simp only [← c43533, ← c43534, ← c43535] at e_694_9
  have hr := e_694_9
  linear_combination hr

theorem publicBatchWrapper86_f10137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 43) = a (.wire 47 55) * a (.virt 9023) := by
  have c43536 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43537 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43538 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_10
  simp only [← c43536, ← c43537, ← c43538] at e_694_10
  have hr := e_694_10
  linear_combination hr

theorem publicBatchWrapper86_f10138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 47) = a (.wire 47 55) * a (.virt 9024) := by
  have c43539 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43540 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43541 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_11
  simp only [← c43539, ← c43540, ← c43541] at e_694_11
  have hr := e_694_11
  linear_combination hr

theorem publicBatchWrapper86_f10139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 51) = a (.wire 47 55) * a (.virt 9025) := by
  have c43542 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43543 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43544 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_12
  simp only [← c43542, ← c43543, ← c43544] at e_694_12
  have hr := e_694_12
  linear_combination hr

theorem publicBatchWrapper86_f10140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 55) = a (.wire 47 55) * a (.virt 9026) := by
  have c43545 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43546 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43547 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_13
  simp only [← c43545, ← c43546, ← c43547] at e_694_13
  have hr := e_694_13
  linear_combination hr

theorem publicBatchWrapper86_f10141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 59) = a (.wire 47 55) * a (.virt 9027) := by
  have c43548 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43549 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43550 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_14
  simp only [← c43548, ← c43549, ← c43550] at e_694_14
  have hr := e_694_14
  linear_combination hr

theorem publicBatchWrapper86_f10142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 63) = a (.wire 47 55) * a (.virt 9028) := by
  have c43551 := (publicBatchWrapper86_copies1360 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43552 := (publicBatchWrapper86_copies1361 a h).1
  have c43553 := (publicBatchWrapper86_copies1361 a h).2.1
  have e_694_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_15
  simp only [← c43551, ← c43552, ← c43553] at e_694_15
  have hr := e_694_15
  linear_combination hr

theorem publicBatchWrapper86_f10143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 67) = a (.wire 47 55) * a (.virt 9029) := by
  have c43554 := (publicBatchWrapper86_copies1361 a h).2.2.1
  have c43555 := (publicBatchWrapper86_copies1361 a h).2.2.2.1
  have c43556 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.1
  have e_694_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_16
  simp only [← c43554, ← c43555, ← c43556] at e_694_16
  have hr := e_694_16
  linear_combination hr

theorem publicBatchWrapper86_f10144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 71) = a (.wire 47 55) * a (.virt 9030) := by
  have c43557 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.1
  have c43558 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.1
  have c43559 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.1
  have e_694_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_17
  simp only [← c43557, ← c43558, ← c43559] at e_694_17
  have hr := e_694_17
  linear_combination hr

theorem publicBatchWrapper86_f10145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 75) = a (.wire 47 55) * a (.virt 9031) := by
  have c43560 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.1
  have c43561 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.1
  have c43562 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_694_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_18
  simp only [← c43560, ← c43561, ← c43562] at e_694_18
  have hr := e_694_18
  linear_combination hr

theorem publicBatchWrapper86_f10146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 694 79) = a (.wire 47 55) * a (.virt 9032) := by
  have c43563 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43564 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43565 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_694_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row694 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_694_19
  simp only [← c43563, ← c43564, ← c43565] at e_694_19
  have hr := e_694_19
  linear_combination hr

theorem publicBatchWrapper86_f10147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 3) = a (.wire 47 55) * a (.virt 9033) := by
  have c43566 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43567 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43568 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_0
  simp only [← c43566, ← c43567, ← c43568] at e_695_0
  have hr := e_695_0
  linear_combination hr

theorem publicBatchWrapper86_f10148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 7) = a (.wire 47 55) * a (.virt 9034) := by
  have c43569 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43570 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43571 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_1
  simp only [← c43569, ← c43570, ← c43571] at e_695_1
  have hr := e_695_1
  linear_combination hr

theorem publicBatchWrapper86_f10149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 11) = a (.wire 47 55) * a (.virt 9035) := by
  have c43572 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43573 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43574 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_2
  simp only [← c43572, ← c43573, ← c43574] at e_695_2
  have hr := e_695_2
  linear_combination hr

theorem publicBatchWrapper86_f10150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 15) = a (.wire 47 55) * a (.virt 9036) := by
  have c43575 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43576 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43577 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_3
  simp only [← c43575, ← c43576, ← c43577] at e_695_3
  have hr := e_695_3
  linear_combination hr

theorem publicBatchWrapper86_f10151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 19) = a (.wire 47 55) * a (.virt 9037) := by
  have c43578 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43579 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43580 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_4
  simp only [← c43578, ← c43579, ← c43580] at e_695_4
  have hr := e_695_4
  linear_combination hr

theorem publicBatchWrapper86_f10152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 23) = a (.wire 47 55) * a (.virt 9038) := by
  have c43581 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43582 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43583 := (publicBatchWrapper86_copies1361 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_695_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_5
  simp only [← c43581, ← c43582, ← c43583] at e_695_5
  have hr := e_695_5
  linear_combination hr

theorem publicBatchWrapper86_f10153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 27) = a (.wire 47 55) * a (.virt 9039) := by
  have c43584 := (publicBatchWrapper86_copies1362 a h).1
  have c43585 := (publicBatchWrapper86_copies1362 a h).2.1
  have c43586 := (publicBatchWrapper86_copies1362 a h).2.2.1
  have e_695_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_6
  simp only [← c43584, ← c43585, ← c43586] at e_695_6
  have hr := e_695_6
  linear_combination hr

theorem publicBatchWrapper86_f10154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 31) = a (.wire 47 55) * a (.virt 9040) := by
  have c43587 := (publicBatchWrapper86_copies1362 a h).2.2.2.1
  have c43588 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.1
  have c43589 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.1
  have e_695_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_7
  simp only [← c43587, ← c43588, ← c43589] at e_695_7
  have hr := e_695_7
  linear_combination hr

theorem publicBatchWrapper86_f10155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 35) = a (.wire 47 55) * a (.virt 9041) := by
  have c43590 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.1
  have c43591 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.1
  have c43592 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.1
  have e_695_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_8
  simp only [← c43590, ← c43591, ← c43592] at e_695_8
  have hr := e_695_8
  linear_combination hr

theorem publicBatchWrapper86_f10156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 39) = a (.wire 47 55) * a (.virt 9042) := by
  have c43593 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.1
  have c43594 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43595 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_9
  simp only [← c43593, ← c43594, ← c43595] at e_695_9
  have hr := e_695_9
  linear_combination hr

theorem publicBatchWrapper86_f10157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 43) = a (.wire 47 55) * a (.virt 9043) := by
  have c43596 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43597 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43598 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_10
  simp only [← c43596, ← c43597, ← c43598] at e_695_10
  have hr := e_695_10
  linear_combination hr

theorem publicBatchWrapper86_f10158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 47) = a (.wire 47 55) * a (.virt 9044) := by
  have c43599 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43600 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43601 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_11
  simp only [← c43599, ← c43600, ← c43601] at e_695_11
  have hr := e_695_11
  linear_combination hr

theorem publicBatchWrapper86_f10159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 51) = a (.wire 47 55) * a (.virt 9045) := by
  have c43602 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43603 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43604 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_12
  simp only [← c43602, ← c43603, ← c43604] at e_695_12
  have hr := e_695_12
  linear_combination hr

theorem publicBatchWrapper86_f10160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 55) = a (.wire 47 55) * a (.virt 9046) := by
  have c43605 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43606 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43607 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_13
  simp only [← c43605, ← c43606, ← c43607] at e_695_13
  have hr := e_695_13
  linear_combination hr

theorem publicBatchWrapper86_f10161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 59) = a (.wire 47 55) * a (.virt 9047) := by
  have c43608 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43609 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43610 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_14
  simp only [← c43608, ← c43609, ← c43610] at e_695_14
  have hr := e_695_14
  linear_combination hr

theorem publicBatchWrapper86_f10162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 63) = a (.wire 47 55) * a (.virt 9048) := by
  have c43611 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43612 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43613 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_695_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_15
  simp only [← c43611, ← c43612, ← c43613] at e_695_15
  have hr := e_695_15
  linear_combination hr

theorem publicBatchWrapper86_f10163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 67) = a (.wire 47 55) * a (.virt 9049) := by
  have c43614 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43615 := (publicBatchWrapper86_copies1362 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43616 := (publicBatchWrapper86_copies1363 a h).1
  have e_695_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_16
  simp only [← c43614, ← c43615, ← c43616] at e_695_16
  have hr := e_695_16
  linear_combination hr

theorem publicBatchWrapper86_f10164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 71) = a (.wire 47 55) * a (.virt 9050) := by
  have c43617 := (publicBatchWrapper86_copies1363 a h).2.1
  have c43618 := (publicBatchWrapper86_copies1363 a h).2.2.1
  have c43619 := (publicBatchWrapper86_copies1363 a h).2.2.2.1
  have e_695_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_17
  simp only [← c43617, ← c43618, ← c43619] at e_695_17
  have hr := e_695_17
  linear_combination hr

theorem publicBatchWrapper86_f10165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 75) = a (.wire 47 55) * a (.virt 9051) := by
  have c43620 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.1
  have c43621 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.1
  have c43622 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.1
  have e_695_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_18
  simp only [← c43620, ← c43621, ← c43622] at e_695_18
  have hr := e_695_18
  linear_combination hr

theorem publicBatchWrapper86_f10166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 695 79) = a (.wire 47 55) * a (.virt 9052) := by
  have c43623 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.1
  have c43624 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.1
  have c43625 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.1
  have e_695_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row695 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_695_19
  simp only [← c43623, ← c43624, ← c43625] at e_695_19
  have hr := e_695_19
  linear_combination hr

theorem publicBatchWrapper86_f10167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 3) = a (.wire 47 55) * a (.virt 9053) := by
  have c43626 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43627 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43628 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_0
  simp only [← c43626, ← c43627, ← c43628] at e_696_0
  have hr := e_696_0
  linear_combination hr

theorem publicBatchWrapper86_f10168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 7) = a (.wire 47 55) * a (.virt 9054) := by
  have c43629 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43630 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43631 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_1
  simp only [← c43629, ← c43630, ← c43631] at e_696_1
  have hr := e_696_1
  linear_combination hr

theorem publicBatchWrapper86_f10169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 11) = a (.wire 47 55) * a (.virt 9055) := by
  have c43632 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43633 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43634 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_2
  simp only [← c43632, ← c43633, ← c43634] at e_696_2
  have hr := e_696_2
  linear_combination hr

theorem publicBatchWrapper86_f10170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 15) = a (.wire 47 55) * a (.virt 9056) := by
  have c43635 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43636 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43637 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_3
  simp only [← c43635, ← c43636, ← c43637] at e_696_3
  have hr := e_696_3
  linear_combination hr

theorem publicBatchWrapper86_f10171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 19) = a (.wire 47 55) * a (.virt 9057) := by
  have c43638 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43639 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43640 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_4
  simp only [← c43638, ← c43639, ← c43640] at e_696_4
  have hr := e_696_4
  linear_combination hr

theorem publicBatchWrapper86_f10172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 23) = a (.wire 47 55) * a (.virt 9058) := by
  have c43641 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43642 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43643 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_5
  simp only [← c43641, ← c43642, ← c43643] at e_696_5
  have hr := e_696_5
  linear_combination hr

theorem publicBatchWrapper86_f10173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 27) = a (.wire 47 55) * a (.virt 9059) := by
  have c43644 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43645 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43646 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_6
  simp only [← c43644, ← c43645, ← c43646] at e_696_6
  have hr := e_696_6
  linear_combination hr

theorem publicBatchWrapper86_f10174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 31) = a (.wire 47 55) * a (.virt 9060) := by
  have c43647 := (publicBatchWrapper86_copies1363 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43648 := (publicBatchWrapper86_copies1364 a h).1
  have c43649 := (publicBatchWrapper86_copies1364 a h).2.1
  have e_696_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_7
  simp only [← c43647, ← c43648, ← c43649] at e_696_7
  have hr := e_696_7
  linear_combination hr

theorem publicBatchWrapper86_f10175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 35) = a (.wire 47 55) * a (.virt 9061) := by
  have c43650 := (publicBatchWrapper86_copies1364 a h).2.2.1
  have c43651 := (publicBatchWrapper86_copies1364 a h).2.2.2.1
  have c43652 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.1
  have e_696_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_8
  simp only [← c43650, ← c43651, ← c43652] at e_696_8
  have hr := e_696_8
  linear_combination hr

theorem publicBatchWrapper86_f10176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 39) = a (.wire 47 55) * a (.virt 9062) := by
  have c43653 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.1
  have c43654 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.1
  have c43655 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.1
  have e_696_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_9
  simp only [← c43653, ← c43654, ← c43655] at e_696_9
  have hr := e_696_9
  linear_combination hr

theorem publicBatchWrapper86_f10177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 43) = a (.wire 47 55) * a (.virt 9063) := by
  have c43656 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.1
  have c43657 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.1
  have c43658 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_696_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_10
  simp only [← c43656, ← c43657, ← c43658] at e_696_10
  have hr := e_696_10
  linear_combination hr

theorem publicBatchWrapper86_f10178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 47) = a (.wire 47 55) * a (.virt 9064) := by
  have c43659 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43660 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43661 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_11
  simp only [← c43659, ← c43660, ← c43661] at e_696_11
  have hr := e_696_11
  linear_combination hr

theorem publicBatchWrapper86_f10179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 51) = a (.wire 47 55) * a (.virt 9065) := by
  have c43662 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43663 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43664 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_12
  simp only [← c43662, ← c43663, ← c43664] at e_696_12
  have hr := e_696_12
  linear_combination hr

theorem publicBatchWrapper86_f10180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 55) = a (.wire 47 55) * a (.virt 9066) := by
  have c43665 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43666 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43667 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_13
  simp only [← c43665, ← c43666, ← c43667] at e_696_13
  have hr := e_696_13
  linear_combination hr

theorem publicBatchWrapper86_f10181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 59) = a (.wire 47 55) * a (.virt 9067) := by
  have c43668 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43669 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43670 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_14
  simp only [← c43668, ← c43669, ← c43670] at e_696_14
  have hr := e_696_14
  linear_combination hr

theorem publicBatchWrapper86_f10182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 63) = a (.wire 47 55) * a (.virt 9068) := by
  have c43671 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43672 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43673 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_15
  simp only [← c43671, ← c43672, ← c43673] at e_696_15
  have hr := e_696_15
  linear_combination hr

theorem publicBatchWrapper86_f10183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 67) = a (.wire 47 55) * a (.virt 9069) := by
  have c43674 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43675 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43676 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_696_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_16
  simp only [← c43674, ← c43675, ← c43676] at e_696_16
  have hr := e_696_16
  linear_combination hr

theorem publicBatchWrapper86_f10184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 71) = a (.wire 47 55) * a (.virt 9070) := by
  have c43677 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43678 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43679 := (publicBatchWrapper86_copies1364 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_696_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_17
  simp only [← c43677, ← c43678, ← c43679] at e_696_17
  have hr := e_696_17
  linear_combination hr

theorem publicBatchWrapper86_f10185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 75) = a (.wire 47 55) * a (.virt 9071) := by
  have c43680 := (publicBatchWrapper86_copies1365 a h).1
  have c43681 := (publicBatchWrapper86_copies1365 a h).2.1
  have c43682 := (publicBatchWrapper86_copies1365 a h).2.2.1
  have e_696_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_18
  simp only [← c43680, ← c43681, ← c43682] at e_696_18
  have hr := e_696_18
  linear_combination hr

theorem publicBatchWrapper86_f10186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 696 79) = a (.wire 47 55) * a (.virt 9072) := by
  have c43683 := (publicBatchWrapper86_copies1365 a h).2.2.2.1
  have c43684 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.1
  have c43685 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.1
  have e_696_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row696 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_696_19
  simp only [← c43683, ← c43684, ← c43685] at e_696_19
  have hr := e_696_19
  linear_combination hr

theorem publicBatchWrapper86_f10187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 3) = a (.wire 47 55) * a (.virt 9073) := by
  have c43686 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.1
  have c43687 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.1
  have c43688 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.1
  have e_697_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_0
  simp only [← c43686, ← c43687, ← c43688] at e_697_0
  have hr := e_697_0
  linear_combination hr

theorem publicBatchWrapper86_f10188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 7) = a (.wire 47 55) * a (.virt 9074) := by
  have c43689 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.1
  have c43690 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43691 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_1
  simp only [← c43689, ← c43690, ← c43691] at e_697_1
  have hr := e_697_1
  linear_combination hr

theorem publicBatchWrapper86_f10189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 11) = a (.wire 47 55) * a (.virt 9075) := by
  have c43692 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43693 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43694 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_2
  simp only [← c43692, ← c43693, ← c43694] at e_697_2
  have hr := e_697_2
  linear_combination hr

theorem publicBatchWrapper86_f10190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 15) = a (.wire 47 55) * a (.virt 9076) := by
  have c43695 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43696 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43697 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_3
  simp only [← c43695, ← c43696, ← c43697] at e_697_3
  have hr := e_697_3
  linear_combination hr

theorem publicBatchWrapper86_f10191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 19) = a (.wire 47 55) * a (.virt 9077) := by
  have c43698 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43699 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43700 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_4
  simp only [← c43698, ← c43699, ← c43700] at e_697_4
  have hr := e_697_4
  linear_combination hr

theorem publicBatchWrapper86_f10192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 23) = a (.wire 47 55) * a (.virt 9078) := by
  have c43701 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43702 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43703 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_5
  simp only [← c43701, ← c43702, ← c43703] at e_697_5
  have hr := e_697_5
  linear_combination hr

theorem publicBatchWrapper86_f10193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 27) = a (.wire 47 55) * a (.virt 9079) := by
  have c43704 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43705 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43706 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_6
  simp only [← c43704, ← c43705, ← c43706] at e_697_6
  have hr := e_697_6
  linear_combination hr

theorem publicBatchWrapper86_f10194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 31) = a (.wire 47 55) * a (.virt 9080) := by
  have c43707 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43708 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43709 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_7
  simp only [← c43707, ← c43708, ← c43709] at e_697_7
  have hr := e_697_7
  linear_combination hr

theorem publicBatchWrapper86_f10195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 35) = a (.wire 47 55) * a (.virt 9081) := by
  have c43710 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43711 := (publicBatchWrapper86_copies1365 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43712 := (publicBatchWrapper86_copies1366 a h).1
  have e_697_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_8
  simp only [← c43710, ← c43711, ← c43712] at e_697_8
  have hr := e_697_8
  linear_combination hr

theorem publicBatchWrapper86_f10196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 39) = a (.wire 47 55) * a (.virt 9082) := by
  have c43713 := (publicBatchWrapper86_copies1366 a h).2.1
  have c43714 := (publicBatchWrapper86_copies1366 a h).2.2.1
  have c43715 := (publicBatchWrapper86_copies1366 a h).2.2.2.1
  have e_697_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_9
  simp only [← c43713, ← c43714, ← c43715] at e_697_9
  have hr := e_697_9
  linear_combination hr

theorem publicBatchWrapper86_f10197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 43) = a (.wire 47 55) * a (.virt 9083) := by
  have c43716 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.1
  have c43717 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.1
  have c43718 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.1
  have e_697_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_10
  simp only [← c43716, ← c43717, ← c43718] at e_697_10
  have hr := e_697_10
  linear_combination hr

theorem publicBatchWrapper86_f10198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 47) = a (.wire 47 55) * a (.virt 9084) := by
  have c43719 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.1
  have c43720 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.1
  have c43721 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.1
  have e_697_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_11
  simp only [← c43719, ← c43720, ← c43721] at e_697_11
  have hr := e_697_11
  linear_combination hr

theorem publicBatchWrapper86_f10199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 51) = a (.wire 47 55) * a (.virt 9085) := by
  have c43722 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43723 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43724 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_12
  simp only [← c43722, ← c43723, ← c43724] at e_697_12
  have hr := e_697_12
  linear_combination hr

theorem publicBatchWrapper86_f10200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 55) = a (.wire 47 55) * a (.virt 9086) := by
  have c43725 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43726 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43727 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_13
  simp only [← c43725, ← c43726, ← c43727] at e_697_13
  have hr := e_697_13
  linear_combination hr

theorem publicBatchWrapper86_f10201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 59) = a (.wire 47 55) * a (.virt 9087) := by
  have c43728 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43729 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43730 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_14
  simp only [← c43728, ← c43729, ← c43730] at e_697_14
  have hr := e_697_14
  linear_combination hr

theorem publicBatchWrapper86_f10202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 63) = a (.wire 47 55) * a (.virt 9088) := by
  have c43731 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43732 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43733 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_15
  simp only [← c43731, ← c43732, ← c43733] at e_697_15
  have hr := e_697_15
  linear_combination hr

theorem publicBatchWrapper86_f10203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 67) = a (.wire 47 55) * a (.virt 9089) := by
  have c43734 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43735 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43736 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_16
  simp only [← c43734, ← c43735, ← c43736] at e_697_16
  have hr := e_697_16
  linear_combination hr

theorem publicBatchWrapper86_f10204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 71) = a (.wire 47 55) * a (.virt 9090) := by
  have c43737 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43738 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43739 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_17
  simp only [← c43737, ← c43738, ← c43739] at e_697_17
  have hr := e_697_17
  linear_combination hr

theorem publicBatchWrapper86_f10205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 75) = a (.wire 47 55) * a (.virt 9091) := by
  have c43740 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43741 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43742 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_697_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_18
  simp only [← c43740, ← c43741, ← c43742] at e_697_18
  have hr := e_697_18
  linear_combination hr

theorem publicBatchWrapper86_f10206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 697 79) = a (.wire 47 55) * a (.virt 9092) := by
  have c43743 := (publicBatchWrapper86_copies1366 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43744 := (publicBatchWrapper86_copies1367 a h).1
  have c43745 := (publicBatchWrapper86_copies1367 a h).2.1
  have e_697_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row697 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_697_19
  simp only [← c43743, ← c43744, ← c43745] at e_697_19
  have hr := e_697_19
  linear_combination hr

theorem publicBatchWrapper86_f10207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 3) = a (.wire 47 55) * a (.virt 9093) := by
  have c43746 := (publicBatchWrapper86_copies1367 a h).2.2.1
  have c43747 := (publicBatchWrapper86_copies1367 a h).2.2.2.1
  have c43748 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.1
  have e_698_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_0
  simp only [← c43746, ← c43747, ← c43748] at e_698_0
  have hr := e_698_0
  linear_combination hr

theorem publicBatchWrapper86_f10208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 7) = a (.wire 47 55) * a (.virt 9094) := by
  have c43749 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.1
  have c43750 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.1
  have c43751 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.1
  have e_698_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_1
  simp only [← c43749, ← c43750, ← c43751] at e_698_1
  have hr := e_698_1
  linear_combination hr

theorem publicBatchWrapper86_f10209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 11) = a (.wire 47 55) * a (.virt 9095) := by
  have c43752 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.1
  have c43753 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.1
  have c43754 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_698_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_2
  simp only [← c43752, ← c43753, ← c43754] at e_698_2
  have hr := e_698_2
  linear_combination hr

theorem publicBatchWrapper86_f10210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 15) = a (.wire 47 55) * a (.virt 9096) := by
  have c43755 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43756 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43757 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_3
  simp only [← c43755, ← c43756, ← c43757] at e_698_3
  have hr := e_698_3
  linear_combination hr

theorem publicBatchWrapper86_f10211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 19) = a (.wire 47 55) * a (.virt 9097) := by
  have c43758 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43759 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43760 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_4
  simp only [← c43758, ← c43759, ← c43760] at e_698_4
  have hr := e_698_4
  linear_combination hr

theorem publicBatchWrapper86_f10212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 23) = a (.wire 47 55) * a (.virt 9098) := by
  have c43761 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43762 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43763 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_5
  simp only [← c43761, ← c43762, ← c43763] at e_698_5
  have hr := e_698_5
  linear_combination hr

theorem publicBatchWrapper86_f10213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 27) = a (.wire 47 55) * a (.virt 9099) := by
  have c43764 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43765 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43766 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_6
  simp only [← c43764, ← c43765, ← c43766] at e_698_6
  have hr := e_698_6
  linear_combination hr

theorem publicBatchWrapper86_f10214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 31) = a (.wire 47 55) * a (.virt 9100) := by
  have c43767 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43768 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43769 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_7
  simp only [← c43767, ← c43768, ← c43769] at e_698_7
  have hr := e_698_7
  linear_combination hr

theorem publicBatchWrapper86_f10215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 35) = a (.wire 47 55) * a (.virt 9101) := by
  have c43770 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43771 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43772 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_8
  simp only [← c43770, ← c43771, ← c43772] at e_698_8
  have hr := e_698_8
  linear_combination hr

theorem publicBatchWrapper86_f10216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 39) = a (.wire 47 55) * a (.virt 9102) := by
  have c43773 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43774 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43775 := (publicBatchWrapper86_copies1367 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_698_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_9
  simp only [← c43773, ← c43774, ← c43775] at e_698_9
  have hr := e_698_9
  linear_combination hr

theorem publicBatchWrapper86_f10217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 43) = a (.wire 47 55) * a (.virt 9103) := by
  have c43776 := (publicBatchWrapper86_copies1368 a h).1
  have c43777 := (publicBatchWrapper86_copies1368 a h).2.1
  have c43778 := (publicBatchWrapper86_copies1368 a h).2.2.1
  have e_698_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_10
  simp only [← c43776, ← c43777, ← c43778] at e_698_10
  have hr := e_698_10
  linear_combination hr

theorem publicBatchWrapper86_f10218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 47) = a (.wire 47 55) * a (.virt 9104) := by
  have c43779 := (publicBatchWrapper86_copies1368 a h).2.2.2.1
  have c43780 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.1
  have c43781 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.1
  have e_698_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_11
  simp only [← c43779, ← c43780, ← c43781] at e_698_11
  have hr := e_698_11
  linear_combination hr

theorem publicBatchWrapper86_f10219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 51) = a (.wire 47 55) * a (.virt 9105) := by
  have c43782 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.1
  have c43783 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.1
  have c43784 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.1
  have e_698_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_12
  simp only [← c43782, ← c43783, ← c43784] at e_698_12
  have hr := e_698_12
  linear_combination hr

theorem publicBatchWrapper86_f10220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 55) = a (.wire 47 55) * a (.virt 9106) := by
  have c43785 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.1
  have c43786 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43787 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_13
  simp only [← c43785, ← c43786, ← c43787] at e_698_13
  have hr := e_698_13
  linear_combination hr

theorem publicBatchWrapper86_f10221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 59) = a (.wire 47 55) * a (.virt 9107) := by
  have c43788 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43789 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43790 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_14
  simp only [← c43788, ← c43789, ← c43790] at e_698_14
  have hr := e_698_14
  linear_combination hr

theorem publicBatchWrapper86_f10222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 63) = a (.wire 47 55) * a (.virt 9108) := by
  have c43791 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43792 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43793 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_15
  simp only [← c43791, ← c43792, ← c43793] at e_698_15
  have hr := e_698_15
  linear_combination hr

theorem publicBatchWrapper86_f10223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 67) = a (.wire 47 55) * a (.virt 9109) := by
  have c43794 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43795 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43796 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_16
  simp only [← c43794, ← c43795, ← c43796] at e_698_16
  have hr := e_698_16
  linear_combination hr

theorem publicBatchWrapper86_f10224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 71) = a (.wire 47 55) * a (.virt 9110) := by
  have c43797 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43798 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43799 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_17
  simp only [← c43797, ← c43798, ← c43799] at e_698_17
  have hr := e_698_17
  linear_combination hr

theorem publicBatchWrapper86_f10225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 75) = a (.wire 47 55) * a (.virt 9111) := by
  have c43800 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43801 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43802 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_18
  simp only [← c43800, ← c43801, ← c43802] at e_698_18
  have hr := e_698_18
  linear_combination hr

theorem publicBatchWrapper86_f10226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 698 79) = a (.wire 47 55) * a (.virt 9112) := by
  have c43803 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43804 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43805 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_698_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row698 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_698_19
  simp only [← c43803, ← c43804, ← c43805] at e_698_19
  have hr := e_698_19
  linear_combination hr

theorem publicBatchWrapper86_f10227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 3) = a (.wire 47 55) * a (.virt 9113) := by
  have c43806 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43807 := (publicBatchWrapper86_copies1368 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43808 := (publicBatchWrapper86_copies1369 a h).1
  have e_699_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_0
  simp only [← c43806, ← c43807, ← c43808] at e_699_0
  have hr := e_699_0
  linear_combination hr

theorem publicBatchWrapper86_f10228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 7) = a (.wire 47 55) * a (.virt 9114) := by
  have c43809 := (publicBatchWrapper86_copies1369 a h).2.1
  have c43810 := (publicBatchWrapper86_copies1369 a h).2.2.1
  have c43811 := (publicBatchWrapper86_copies1369 a h).2.2.2.1
  have e_699_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_1
  simp only [← c43809, ← c43810, ← c43811] at e_699_1
  have hr := e_699_1
  linear_combination hr

theorem publicBatchWrapper86_f10229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 11) = a (.wire 47 55) * a (.virt 9115) := by
  have c43812 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.1
  have c43813 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.1
  have c43814 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.1
  have e_699_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_2
  simp only [← c43812, ← c43813, ← c43814] at e_699_2
  have hr := e_699_2
  linear_combination hr

theorem publicBatchWrapper86_f10230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 15) = a (.wire 47 55) * a (.virt 9116) := by
  have c43815 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.1
  have c43816 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.1
  have c43817 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.1
  have e_699_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_3
  simp only [← c43815, ← c43816, ← c43817] at e_699_3
  have hr := e_699_3
  linear_combination hr

theorem publicBatchWrapper86_f10231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 19) = a (.wire 47 55) * a (.virt 9117) := by
  have c43818 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43819 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43820 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_4
  simp only [← c43818, ← c43819, ← c43820] at e_699_4
  have hr := e_699_4
  linear_combination hr

theorem publicBatchWrapper86_f10232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 23) = a (.wire 47 55) * a (.virt 9118) := by
  have c43821 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43822 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43823 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_5
  simp only [← c43821, ← c43822, ← c43823] at e_699_5
  have hr := e_699_5
  linear_combination hr

theorem publicBatchWrapper86_f10233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 27) = a (.wire 47 55) * a (.virt 9119) := by
  have c43824 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43825 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43826 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_6
  simp only [← c43824, ← c43825, ← c43826] at e_699_6
  have hr := e_699_6
  linear_combination hr

theorem publicBatchWrapper86_f10234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 31) = a (.wire 47 55) * a (.virt 9120) := by
  have c43827 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43828 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43829 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_7
  simp only [← c43827, ← c43828, ← c43829] at e_699_7
  have hr := e_699_7
  linear_combination hr

theorem publicBatchWrapper86_f10235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 35) = a (.wire 47 55) * a (.virt 9121) := by
  have c43830 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43831 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43832 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_8
  simp only [← c43830, ← c43831, ← c43832] at e_699_8
  have hr := e_699_8
  linear_combination hr

theorem publicBatchWrapper86_f10236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 39) = a (.wire 47 55) * a (.virt 9122) := by
  have c43833 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43834 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43835 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_9
  simp only [← c43833, ← c43834, ← c43835] at e_699_9
  have hr := e_699_9
  linear_combination hr

theorem publicBatchWrapper86_f10237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 43) = a (.wire 47 55) * a (.virt 9123) := by
  have c43836 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43837 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43838 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_10
  simp only [← c43836, ← c43837, ← c43838] at e_699_10
  have hr := e_699_10
  linear_combination hr

theorem publicBatchWrapper86_f10238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 47) = a (.wire 47 55) * a (.virt 9124) := by
  have c43839 := (publicBatchWrapper86_copies1369 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43840 := (publicBatchWrapper86_copies1370 a h).1
  have c43841 := (publicBatchWrapper86_copies1370 a h).2.1
  have e_699_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_11
  simp only [← c43839, ← c43840, ← c43841] at e_699_11
  have hr := e_699_11
  linear_combination hr

theorem publicBatchWrapper86_f10239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 51) = a (.wire 47 55) * a (.virt 9125) := by
  have c43842 := (publicBatchWrapper86_copies1370 a h).2.2.1
  have c43843 := (publicBatchWrapper86_copies1370 a h).2.2.2.1
  have c43844 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.1
  have e_699_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_12
  simp only [← c43842, ← c43843, ← c43844] at e_699_12
  have hr := e_699_12
  linear_combination hr

theorem publicBatchWrapper86_f10240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 55) = a (.wire 47 55) * a (.virt 9126) := by
  have c43845 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.1
  have c43846 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.1
  have c43847 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.1
  have e_699_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_13
  simp only [← c43845, ← c43846, ← c43847] at e_699_13
  have hr := e_699_13
  linear_combination hr

theorem publicBatchWrapper86_f10241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 59) = a (.wire 47 55) * a (.virt 9127) := by
  have c43848 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.1
  have c43849 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.1
  have c43850 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_699_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_14
  simp only [← c43848, ← c43849, ← c43850] at e_699_14
  have hr := e_699_14
  linear_combination hr

theorem publicBatchWrapper86_f10242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 63) = a (.wire 47 55) * a (.virt 9128) := by
  have c43851 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43852 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43853 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_15
  simp only [← c43851, ← c43852, ← c43853] at e_699_15
  have hr := e_699_15
  linear_combination hr

theorem publicBatchWrapper86_f10243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 67) = a (.wire 47 55) * a (.virt 9129) := by
  have c43854 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43855 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43856 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_16
  simp only [← c43854, ← c43855, ← c43856] at e_699_16
  have hr := e_699_16
  linear_combination hr

theorem publicBatchWrapper86_f10244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 71) = a (.wire 47 55) * a (.virt 9130) := by
  have c43857 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43858 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43859 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_17
  simp only [← c43857, ← c43858, ← c43859] at e_699_17
  have hr := e_699_17
  linear_combination hr

theorem publicBatchWrapper86_f10245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 75) = a (.wire 47 55) * a (.virt 9131) := by
  have c43860 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43861 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43862 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_18
  simp only [← c43860, ← c43861, ← c43862] at e_699_18
  have hr := e_699_18
  linear_combination hr

theorem publicBatchWrapper86_f10246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 699 79) = a (.wire 47 55) * a (.virt 9132) := by
  have c43863 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43864 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43865 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_699_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row699 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_699_19
  simp only [← c43863, ← c43864, ← c43865] at e_699_19
  have hr := e_699_19
  linear_combination hr

theorem publicBatchWrapper86_f10247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 3) = a (.wire 47 55) * a (.virt 9133) := by
  have c43866 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43867 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43868 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_0
  simp only [← c43866, ← c43867, ← c43868] at e_700_0
  have hr := e_700_0
  linear_combination hr

theorem publicBatchWrapper86_f10248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 7) = a (.wire 47 55) * a (.virt 9134) := by
  have c43869 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43870 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43871 := (publicBatchWrapper86_copies1370 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_700_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_1
  simp only [← c43869, ← c43870, ← c43871] at e_700_1
  have hr := e_700_1
  linear_combination hr

theorem publicBatchWrapper86_f10249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 11) = a (.wire 47 55) * a (.virt 9135) := by
  have c43872 := (publicBatchWrapper86_copies1371 a h).1
  have c43873 := (publicBatchWrapper86_copies1371 a h).2.1
  have c43874 := (publicBatchWrapper86_copies1371 a h).2.2.1
  have e_700_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_2
  simp only [← c43872, ← c43873, ← c43874] at e_700_2
  have hr := e_700_2
  linear_combination hr

theorem publicBatchWrapper86_f10250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 15) = a (.wire 47 55) * a (.virt 9136) := by
  have c43875 := (publicBatchWrapper86_copies1371 a h).2.2.2.1
  have c43876 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.1
  have c43877 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.1
  have e_700_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_3
  simp only [← c43875, ← c43876, ← c43877] at e_700_3
  have hr := e_700_3
  linear_combination hr

theorem publicBatchWrapper86_f10251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 19) = a (.wire 47 55) * a (.virt 9137) := by
  have c43878 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.1
  have c43879 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.1
  have c43880 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.1
  have e_700_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_4
  simp only [← c43878, ← c43879, ← c43880] at e_700_4
  have hr := e_700_4
  linear_combination hr

theorem publicBatchWrapper86_f10252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 23) = a (.wire 47 55) * a (.virt 9138) := by
  have c43881 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.1
  have c43882 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43883 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_5
  simp only [← c43881, ← c43882, ← c43883] at e_700_5
  have hr := e_700_5
  linear_combination hr

theorem publicBatchWrapper86_f10253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 27) = a (.wire 47 55) * a (.virt 9139) := by
  have c43884 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43885 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43886 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_6
  simp only [← c43884, ← c43885, ← c43886] at e_700_6
  have hr := e_700_6
  linear_combination hr

theorem publicBatchWrapper86_f10254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 31) = a (.wire 47 55) * a (.virt 9140) := by
  have c43887 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43888 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43889 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_7
  simp only [← c43887, ← c43888, ← c43889] at e_700_7
  have hr := e_700_7
  linear_combination hr

theorem publicBatchWrapper86_f10255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 35) = a (.wire 47 55) * a (.virt 9141) := by
  have c43890 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43891 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43892 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_8
  simp only [← c43890, ← c43891, ← c43892] at e_700_8
  have hr := e_700_8
  linear_combination hr

theorem publicBatchWrapper86_f10256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 39) = a (.wire 47 55) * a (.virt 9142) := by
  have c43893 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43894 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43895 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_9
  simp only [← c43893, ← c43894, ← c43895] at e_700_9
  have hr := e_700_9
  linear_combination hr

theorem publicBatchWrapper86_f10257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 43) = a (.wire 47 55) * a (.virt 9143) := by
  have c43896 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43897 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43898 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_10
  simp only [← c43896, ← c43897, ← c43898] at e_700_10
  have hr := e_700_10
  linear_combination hr

theorem publicBatchWrapper86_f10258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 47) = a (.wire 47 55) * a (.virt 9144) := by
  have c43899 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43900 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43901 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_11
  simp only [← c43899, ← c43900, ← c43901] at e_700_11
  have hr := e_700_11
  linear_combination hr

theorem publicBatchWrapper86_f10259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 51) = a (.wire 47 55) * a (.virt 9145) := by
  have c43902 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43903 := (publicBatchWrapper86_copies1371 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43904 := (publicBatchWrapper86_copies1372 a h).1
  have e_700_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_12
  simp only [← c43902, ← c43903, ← c43904] at e_700_12
  have hr := e_700_12
  linear_combination hr

theorem publicBatchWrapper86_f10260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 55) = a (.wire 47 55) * a (.virt 9146) := by
  have c43905 := (publicBatchWrapper86_copies1372 a h).2.1
  have c43906 := (publicBatchWrapper86_copies1372 a h).2.2.1
  have c43907 := (publicBatchWrapper86_copies1372 a h).2.2.2.1
  have e_700_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_13
  simp only [← c43905, ← c43906, ← c43907] at e_700_13
  have hr := e_700_13
  linear_combination hr

theorem publicBatchWrapper86_f10261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 59) = a (.wire 47 55) * a (.virt 9147) := by
  have c43908 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.1
  have c43909 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.1
  have c43910 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.1
  have e_700_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_14
  simp only [← c43908, ← c43909, ← c43910] at e_700_14
  have hr := e_700_14
  linear_combination hr

theorem publicBatchWrapper86_f10262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 63) = a (.wire 47 55) * a (.virt 9148) := by
  have c43911 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.1
  have c43912 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.1
  have c43913 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.1
  have e_700_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_15
  simp only [← c43911, ← c43912, ← c43913] at e_700_15
  have hr := e_700_15
  linear_combination hr

theorem publicBatchWrapper86_f10263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 67) = a (.wire 47 55) * a (.virt 9149) := by
  have c43914 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43915 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43916 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_16
  simp only [← c43914, ← c43915, ← c43916] at e_700_16
  have hr := e_700_16
  linear_combination hr

theorem publicBatchWrapper86_f10264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 71) = a (.wire 47 55) * a (.virt 9150) := by
  have c43917 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43918 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43919 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_17
  simp only [← c43917, ← c43918, ← c43919] at e_700_17
  have hr := e_700_17
  linear_combination hr

theorem publicBatchWrapper86_f10265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 75) = a (.wire 47 55) * a (.virt 9151) := by
  have c43920 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43921 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43922 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_18
  simp only [← c43920, ← c43921, ← c43922] at e_700_18
  have hr := e_700_18
  linear_combination hr

theorem publicBatchWrapper86_f10266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 700 79) = a (.wire 47 55) * a (.virt 9152) := by
  have c43923 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43924 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43925 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_700_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row700 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_700_19
  simp only [← c43923, ← c43924, ← c43925] at e_700_19
  have hr := e_700_19
  linear_combination hr

theorem publicBatchWrapper86_f10267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 3) = a (.wire 47 55) * a (.virt 9153) := by
  have c43926 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43927 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43928 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_0
  simp only [← c43926, ← c43927, ← c43928] at e_701_0
  have hr := e_701_0
  linear_combination hr

theorem publicBatchWrapper86_f10268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 7) = a (.wire 47 55) * a (.virt 9154) := by
  have c43929 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43930 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43931 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_1
  simp only [← c43929, ← c43930, ← c43931] at e_701_1
  have hr := e_701_1
  linear_combination hr

theorem publicBatchWrapper86_f10269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 11) = a (.wire 47 55) * a (.virt 9155) := by
  have c43932 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43933 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43934 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_2
  simp only [← c43932, ← c43933, ← c43934] at e_701_2
  have hr := e_701_2
  linear_combination hr

theorem publicBatchWrapper86_f10270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 15) = a (.wire 47 55) * a (.virt 9156) := by
  have c43935 := (publicBatchWrapper86_copies1372 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c43936 := (publicBatchWrapper86_copies1373 a h).1
  have c43937 := (publicBatchWrapper86_copies1373 a h).2.1
  have e_701_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_3
  simp only [← c43935, ← c43936, ← c43937] at e_701_3
  have hr := e_701_3
  linear_combination hr

theorem publicBatchWrapper86_f10271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 19) = a (.wire 47 55) * a (.virt 9157) := by
  have c43938 := (publicBatchWrapper86_copies1373 a h).2.2.1
  have c43939 := (publicBatchWrapper86_copies1373 a h).2.2.2.1
  have c43940 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.1
  have e_701_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_4
  simp only [← c43938, ← c43939, ← c43940] at e_701_4
  have hr := e_701_4
  linear_combination hr

theorem publicBatchWrapper86_f10272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 23) = a (.wire 47 55) * a (.virt 9158) := by
  have c43941 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.1
  have c43942 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.1
  have c43943 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.1
  have e_701_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_5
  simp only [← c43941, ← c43942, ← c43943] at e_701_5
  have hr := e_701_5
  linear_combination hr

theorem publicBatchWrapper86_f10273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 27) = a (.wire 47 55) * a (.virt 9159) := by
  have c43944 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.1
  have c43945 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.1
  have c43946 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_701_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_6
  simp only [← c43944, ← c43945, ← c43946] at e_701_6
  have hr := e_701_6
  linear_combination hr

theorem publicBatchWrapper86_f10274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 31) = a (.wire 47 55) * a (.virt 9160) := by
  have c43947 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c43948 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43949 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_7
  simp only [← c43947, ← c43948, ← c43949] at e_701_7
  have hr := e_701_7
  linear_combination hr

theorem publicBatchWrapper86_f10275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 35) = a (.wire 47 55) * a (.virt 9161) := by
  have c43950 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43951 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43952 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_8
  simp only [← c43950, ← c43951, ← c43952] at e_701_8
  have hr := e_701_8
  linear_combination hr

theorem publicBatchWrapper86_f10276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 39) = a (.wire 47 55) * a (.virt 9162) := by
  have c43953 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43954 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43955 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_9
  simp only [← c43953, ← c43954, ← c43955] at e_701_9
  have hr := e_701_9
  linear_combination hr

theorem publicBatchWrapper86_f10277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 43) = a (.wire 47 55) * a (.virt 9163) := by
  have c43956 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43957 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43958 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_10
  simp only [← c43956, ← c43957, ← c43958] at e_701_10
  have hr := e_701_10
  linear_combination hr

theorem publicBatchWrapper86_f10278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 47) = a (.wire 47 55) * a (.virt 9164) := by
  have c43959 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43960 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43961 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_11
  simp only [← c43959, ← c43960, ← c43961] at e_701_11
  have hr := e_701_11
  linear_combination hr

theorem publicBatchWrapper86_f10279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 51) = a (.wire 47 55) * a (.virt 9165) := by
  have c43962 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43963 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43964 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_12
  simp only [← c43962, ← c43963, ← c43964] at e_701_12
  have hr := e_701_12
  linear_combination hr

theorem publicBatchWrapper86_f10280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 55) = a (.wire 47 55) * a (.virt 9166) := by
  have c43965 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43966 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43967 := (publicBatchWrapper86_copies1373 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_701_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_13
  simp only [← c43965, ← c43966, ← c43967] at e_701_13
  have hr := e_701_13
  linear_combination hr

theorem publicBatchWrapper86_f10281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 59) = a (.wire 47 55) * a (.virt 9167) := by
  have c43968 := (publicBatchWrapper86_copies1374 a h).1
  have c43969 := (publicBatchWrapper86_copies1374 a h).2.1
  have c43970 := (publicBatchWrapper86_copies1374 a h).2.2.1
  have e_701_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_14
  simp only [← c43968, ← c43969, ← c43970] at e_701_14
  have hr := e_701_14
  linear_combination hr

theorem publicBatchWrapper86_f10282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 63) = a (.wire 47 55) * a (.virt 9168) := by
  have c43971 := (publicBatchWrapper86_copies1374 a h).2.2.2.1
  have c43972 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.1
  have c43973 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.1
  have e_701_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_15
  simp only [← c43971, ← c43972, ← c43973] at e_701_15
  have hr := e_701_15
  linear_combination hr

theorem publicBatchWrapper86_f10283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 67) = a (.wire 47 55) * a (.virt 9169) := by
  have c43974 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.1
  have c43975 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.1
  have c43976 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.1
  have e_701_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_16
  simp only [← c43974, ← c43975, ← c43976] at e_701_16
  have hr := e_701_16
  linear_combination hr

theorem publicBatchWrapper86_f10284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 71) = a (.wire 49 11) * a (.virt 9210) := by
  have c43977 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.1
  have c43978 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.1
  have c43979 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_17
  simp only [← c43977, ← c43978, ← c43979] at e_701_17
  have hr := e_701_17
  linear_combination hr

theorem publicBatchWrapper86_f10285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 75) = a (.wire 49 11) * a (.virt 9211) := by
  have c43980 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43981 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43982 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_18
  simp only [← c43980, ← c43981, ← c43982] at e_701_18
  have hr := e_701_18
  linear_combination hr

theorem publicBatchWrapper86_f10286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 701 79) = a (.wire 49 11) * a (.virt 9212) := by
  have c43983 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43984 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43985 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_701_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row701 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_701_19
  simp only [← c43983, ← c43984, ← c43985] at e_701_19
  have hr := e_701_19
  linear_combination hr

theorem publicBatchWrapper86_f10287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 3) = a (.wire 49 11) * a (.virt 9213) := by
  have c43986 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43987 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43988 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_0
  simp only [← c43986, ← c43987, ← c43988] at e_702_0
  have hr := e_702_0
  linear_combination hr

theorem publicBatchWrapper86_f10288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 7) = a (.wire 49 11) * a (.virt 9214) := by
  have c43989 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43990 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43991 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_1
  simp only [← c43989, ← c43990, ← c43991] at e_702_1
  have hr := e_702_1
  linear_combination hr

theorem publicBatchWrapper86_f10289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 11) = a (.wire 49 11) * a (.virt 9215) := by
  have c43992 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43993 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43994 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_2
  simp only [← c43992, ← c43993, ← c43994] at e_702_2
  have hr := e_702_2
  linear_combination hr

theorem publicBatchWrapper86_f10290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 15) = a (.wire 49 11) * a (.virt 9216) := by
  have c43995 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43996 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43997 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_3
  simp only [← c43995, ← c43996, ← c43997] at e_702_3
  have hr := e_702_3
  linear_combination hr

theorem publicBatchWrapper86_f10291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 19) = a (.wire 49 11) * a (.virt 9217) := by
  have c43998 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c43999 := (publicBatchWrapper86_copies1374 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44000 := (publicBatchWrapper86_copies1375 a h).1
  have e_702_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_4
  simp only [← c43998, ← c43999, ← c44000] at e_702_4
  have hr := e_702_4
  linear_combination hr

theorem publicBatchWrapper86_f10292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 23) = a (.wire 49 11) * a (.virt 9218) := by
  have c44001 := (publicBatchWrapper86_copies1375 a h).2.1
  have c44002 := (publicBatchWrapper86_copies1375 a h).2.2.1
  have c44003 := (publicBatchWrapper86_copies1375 a h).2.2.2.1
  have e_702_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_5
  simp only [← c44001, ← c44002, ← c44003] at e_702_5
  have hr := e_702_5
  linear_combination hr

theorem publicBatchWrapper86_f10293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 27) = a (.wire 49 11) * a (.virt 9219) := by
  have c44004 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.1
  have c44005 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.1
  have c44006 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.1
  have e_702_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_6
  simp only [← c44004, ← c44005, ← c44006] at e_702_6
  have hr := e_702_6
  linear_combination hr

theorem publicBatchWrapper86_f10294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 31) = a (.wire 49 11) * a (.virt 9220) := by
  have c44007 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.1
  have c44008 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.1
  have c44009 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.1
  have e_702_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_7
  simp only [← c44007, ← c44008, ← c44009] at e_702_7
  have hr := e_702_7
  linear_combination hr

theorem publicBatchWrapper86_f10295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 35) = a (.wire 49 11) * a (.virt 9221) := by
  have c44010 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44011 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44012 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_8
  simp only [← c44010, ← c44011, ← c44012] at e_702_8
  have hr := e_702_8
  linear_combination hr

theorem publicBatchWrapper86_f10296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 39) = a (.wire 49 11) * a (.virt 9222) := by
  have c44013 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44014 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44015 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_9
  simp only [← c44013, ← c44014, ← c44015] at e_702_9
  have hr := e_702_9
  linear_combination hr

theorem publicBatchWrapper86_f10297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 43) = a (.wire 49 11) * a (.virt 9223) := by
  have c44016 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44017 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44018 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_10
  simp only [← c44016, ← c44017, ← c44018] at e_702_10
  have hr := e_702_10
  linear_combination hr

theorem publicBatchWrapper86_f10298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 47) = a (.wire 49 11) * a (.virt 9224) := by
  have c44019 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44020 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44021 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_11
  simp only [← c44019, ← c44020, ← c44021] at e_702_11
  have hr := e_702_11
  linear_combination hr

theorem publicBatchWrapper86_f10299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 51) = a (.wire 49 11) * a (.virt 9225) := by
  have c44022 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44023 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44024 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_12
  simp only [← c44022, ← c44023, ← c44024] at e_702_12
  have hr := e_702_12
  linear_combination hr

theorem publicBatchWrapper86_f10300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 55) = a (.wire 49 11) * a (.virt 9226) := by
  have c44025 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44026 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44027 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_13
  simp only [← c44025, ← c44026, ← c44027] at e_702_13
  have hr := e_702_13
  linear_combination hr

theorem publicBatchWrapper86_f10301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 59) = a (.wire 49 11) * a (.virt 9227) := by
  have c44028 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44029 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44030 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_14
  simp only [← c44028, ← c44029, ← c44030] at e_702_14
  have hr := e_702_14
  linear_combination hr

theorem publicBatchWrapper86_f10302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 63) = a (.wire 49 11) * a (.virt 9228) := by
  have c44031 := (publicBatchWrapper86_copies1375 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44032 := (publicBatchWrapper86_copies1376 a h).1
  have c44033 := (publicBatchWrapper86_copies1376 a h).2.1
  have e_702_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_15
  simp only [← c44031, ← c44032, ← c44033] at e_702_15
  have hr := e_702_15
  linear_combination hr

theorem publicBatchWrapper86_f10303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 67) = a (.wire 49 11) * a (.virt 9229) := by
  have c44034 := (publicBatchWrapper86_copies1376 a h).2.2.1
  have c44035 := (publicBatchWrapper86_copies1376 a h).2.2.2.1
  have c44036 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.1
  have e_702_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_16
  simp only [← c44034, ← c44035, ← c44036] at e_702_16
  have hr := e_702_16
  linear_combination hr

theorem publicBatchWrapper86_f10304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 71) = a (.wire 49 11) * a (.virt 9230) := by
  have c44037 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.1
  have c44038 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.1
  have c44039 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.1
  have e_702_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_17
  simp only [← c44037, ← c44038, ← c44039] at e_702_17
  have hr := e_702_17
  linear_combination hr

theorem publicBatchWrapper86_f10305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 75) = a (.wire 49 11) * a (.virt 9231) := by
  have c44040 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.1
  have c44041 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.1
  have c44042 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_702_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_18
  simp only [← c44040, ← c44041, ← c44042] at e_702_18
  have hr := e_702_18
  linear_combination hr

theorem publicBatchWrapper86_f10306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 702 79) = a (.wire 49 11) * a (.virt 9232) := by
  have c44043 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44044 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44045 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_702_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row702 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_702_19
  simp only [← c44043, ← c44044, ← c44045] at e_702_19
  have hr := e_702_19
  linear_combination hr

theorem publicBatchWrapper86_f10307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 3) = a (.wire 49 11) * a (.virt 9233) := by
  have c44046 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44047 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44048 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_0
  simp only [← c44046, ← c44047, ← c44048] at e_703_0
  have hr := e_703_0
  linear_combination hr

theorem publicBatchWrapper86_f10308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 7) = a (.wire 49 11) * a (.virt 9234) := by
  have c44049 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44050 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44051 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_1
  simp only [← c44049, ← c44050, ← c44051] at e_703_1
  have hr := e_703_1
  linear_combination hr

theorem publicBatchWrapper86_f10309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 11) = a (.wire 49 11) * a (.virt 9235) := by
  have c44052 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44053 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44054 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_2
  simp only [← c44052, ← c44053, ← c44054] at e_703_2
  have hr := e_703_2
  linear_combination hr

theorem publicBatchWrapper86_f10310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 15) = a (.wire 49 11) * a (.virt 9236) := by
  have c44055 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44056 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44057 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_3
  simp only [← c44055, ← c44056, ← c44057] at e_703_3
  have hr := e_703_3
  linear_combination hr

theorem publicBatchWrapper86_f10311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 19) = a (.wire 49 11) * a (.virt 9237) := by
  have c44058 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44059 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44060 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_4
  simp only [← c44058, ← c44059, ← c44060] at e_703_4
  have hr := e_703_4
  linear_combination hr

theorem publicBatchWrapper86_f10312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 23) = a (.wire 49 11) * a (.virt 9238) := by
  have c44061 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44062 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44063 := (publicBatchWrapper86_copies1376 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_703_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_5
  simp only [← c44061, ← c44062, ← c44063] at e_703_5
  have hr := e_703_5
  linear_combination hr

theorem publicBatchWrapper86_f10313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 27) = a (.wire 49 11) * a (.virt 9239) := by
  have c44064 := (publicBatchWrapper86_copies1377 a h).1
  have c44065 := (publicBatchWrapper86_copies1377 a h).2.1
  have c44066 := (publicBatchWrapper86_copies1377 a h).2.2.1
  have e_703_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_6
  simp only [← c44064, ← c44065, ← c44066] at e_703_6
  have hr := e_703_6
  linear_combination hr

theorem publicBatchWrapper86_f10314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 31) = a (.wire 49 11) * a (.virt 9240) := by
  have c44067 := (publicBatchWrapper86_copies1377 a h).2.2.2.1
  have c44068 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.1
  have c44069 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.1
  have e_703_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_7
  simp only [← c44067, ← c44068, ← c44069] at e_703_7
  have hr := e_703_7
  linear_combination hr

theorem publicBatchWrapper86_f10315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 35) = a (.wire 49 11) * a (.virt 9241) := by
  have c44070 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.1
  have c44071 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.1
  have c44072 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.1
  have e_703_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_8
  simp only [← c44070, ← c44071, ← c44072] at e_703_8
  have hr := e_703_8
  linear_combination hr

theorem publicBatchWrapper86_f10316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 39) = a (.wire 49 11) * a (.virt 9242) := by
  have c44073 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.1
  have c44074 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44075 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_9
  simp only [← c44073, ← c44074, ← c44075] at e_703_9
  have hr := e_703_9
  linear_combination hr

theorem publicBatchWrapper86_f10317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 43) = a (.wire 49 11) * a (.virt 9243) := by
  have c44076 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44077 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44078 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_10
  simp only [← c44076, ← c44077, ← c44078] at e_703_10
  have hr := e_703_10
  linear_combination hr

theorem publicBatchWrapper86_f10318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 47) = a (.wire 49 11) * a (.virt 9244) := by
  have c44079 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44080 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44081 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_11
  simp only [← c44079, ← c44080, ← c44081] at e_703_11
  have hr := e_703_11
  linear_combination hr

theorem publicBatchWrapper86_f10319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 51) = a (.wire 49 11) * a (.virt 9245) := by
  have c44082 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44083 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44084 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_12
  simp only [← c44082, ← c44083, ← c44084] at e_703_12
  have hr := e_703_12
  linear_combination hr

theorem publicBatchWrapper86_f10320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 55) = a (.wire 49 11) * a (.virt 9246) := by
  have c44085 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44086 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44087 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_13
  simp only [← c44085, ← c44086, ← c44087] at e_703_13
  have hr := e_703_13
  linear_combination hr

theorem publicBatchWrapper86_f10321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 59) = a (.wire 49 11) * a (.virt 9247) := by
  have c44088 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44089 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44090 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_14
  simp only [← c44088, ← c44089, ← c44090] at e_703_14
  have hr := e_703_14
  linear_combination hr

theorem publicBatchWrapper86_f10322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 63) = a (.wire 49 11) * a (.virt 9248) := by
  have c44091 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44092 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44093 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_703_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_15
  simp only [← c44091, ← c44092, ← c44093] at e_703_15
  have hr := e_703_15
  linear_combination hr

theorem publicBatchWrapper86_f10323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 67) = a (.wire 49 11) * a (.virt 9249) := by
  have c44094 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44095 := (publicBatchWrapper86_copies1377 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44096 := (publicBatchWrapper86_copies1378 a h).1
  have e_703_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_16
  simp only [← c44094, ← c44095, ← c44096] at e_703_16
  have hr := e_703_16
  linear_combination hr

theorem publicBatchWrapper86_f10324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 71) = a (.wire 49 11) * a (.virt 9250) := by
  have c44097 := (publicBatchWrapper86_copies1378 a h).2.1
  have c44098 := (publicBatchWrapper86_copies1378 a h).2.2.1
  have c44099 := (publicBatchWrapper86_copies1378 a h).2.2.2.1
  have e_703_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_17
  simp only [← c44097, ← c44098, ← c44099] at e_703_17
  have hr := e_703_17
  linear_combination hr

theorem publicBatchWrapper86_f10325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 75) = a (.wire 49 11) * a (.virt 9251) := by
  have c44100 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.1
  have c44101 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.1
  have c44102 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.1
  have e_703_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_18
  simp only [← c44100, ← c44101, ← c44102] at e_703_18
  have hr := e_703_18
  linear_combination hr

theorem publicBatchWrapper86_f10326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 703 79) = a (.wire 49 11) * a (.virt 9252) := by
  have c44103 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.1
  have c44104 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.1
  have c44105 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.1
  have e_703_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row703 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_703_19
  simp only [← c44103, ← c44104, ← c44105] at e_703_19
  have hr := e_703_19
  linear_combination hr

theorem publicBatchWrapper86_f10327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 3) = a (.wire 49 11) * a (.virt 9253) := by
  have c44106 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44107 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44108 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_0
  simp only [← c44106, ← c44107, ← c44108] at e_704_0
  have hr := e_704_0
  linear_combination hr

theorem publicBatchWrapper86_f10328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 7) = a (.wire 49 11) * a (.virt 9254) := by
  have c44109 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44110 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44111 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_1
  simp only [← c44109, ← c44110, ← c44111] at e_704_1
  have hr := e_704_1
  linear_combination hr

theorem publicBatchWrapper86_f10329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 11) = a (.wire 49 11) * a (.virt 9255) := by
  have c44112 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44113 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44114 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_2
  simp only [← c44112, ← c44113, ← c44114] at e_704_2
  have hr := e_704_2
  linear_combination hr

theorem publicBatchWrapper86_f10330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 15) = a (.wire 49 11) * a (.virt 9256) := by
  have c44115 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44116 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44117 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_3
  simp only [← c44115, ← c44116, ← c44117] at e_704_3
  have hr := e_704_3
  linear_combination hr

theorem publicBatchWrapper86_f10331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 19) = a (.wire 49 11) * a (.virt 9257) := by
  have c44118 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44119 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44120 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_4
  simp only [← c44118, ← c44119, ← c44120] at e_704_4
  have hr := e_704_4
  linear_combination hr

theorem publicBatchWrapper86_f10332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 23) = a (.wire 49 11) * a (.virt 9258) := by
  have c44121 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44122 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44123 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_5
  simp only [← c44121, ← c44122, ← c44123] at e_704_5
  have hr := e_704_5
  linear_combination hr

theorem publicBatchWrapper86_f10333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 27) = a (.wire 49 11) * a (.virt 9259) := by
  have c44124 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44125 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44126 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_6
  simp only [← c44124, ← c44125, ← c44126] at e_704_6
  have hr := e_704_6
  linear_combination hr

theorem publicBatchWrapper86_f10334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 31) = a (.wire 49 11) * a (.virt 9260) := by
  have c44127 := (publicBatchWrapper86_copies1378 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44128 := (publicBatchWrapper86_copies1379 a h).1
  have c44129 := (publicBatchWrapper86_copies1379 a h).2.1
  have e_704_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_7
  simp only [← c44127, ← c44128, ← c44129] at e_704_7
  have hr := e_704_7
  linear_combination hr

theorem publicBatchWrapper86_f10335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 35) = a (.wire 49 11) * a (.virt 9261) := by
  have c44130 := (publicBatchWrapper86_copies1379 a h).2.2.1
  have c44131 := (publicBatchWrapper86_copies1379 a h).2.2.2.1
  have c44132 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.1
  have e_704_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_8
  simp only [← c44130, ← c44131, ← c44132] at e_704_8
  have hr := e_704_8
  linear_combination hr

theorem publicBatchWrapper86_f10336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 39) = a (.wire 49 11) * a (.virt 9262) := by
  have c44133 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.1
  have c44134 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.1
  have c44135 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.1
  have e_704_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_9
  simp only [← c44133, ← c44134, ← c44135] at e_704_9
  have hr := e_704_9
  linear_combination hr

theorem publicBatchWrapper86_f10337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 43) = a (.wire 49 11) * a (.virt 9263) := by
  have c44136 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.1
  have c44137 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.1
  have c44138 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_704_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_10
  simp only [← c44136, ← c44137, ← c44138] at e_704_10
  have hr := e_704_10
  linear_combination hr

theorem publicBatchWrapper86_f10338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 47) = a (.wire 49 11) * a (.virt 9264) := by
  have c44139 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44140 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44141 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_11
  simp only [← c44139, ← c44140, ← c44141] at e_704_11
  have hr := e_704_11
  linear_combination hr

theorem publicBatchWrapper86_f10339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 51) = a (.wire 49 11) * a (.virt 9265) := by
  have c44142 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44143 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44144 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_12
  simp only [← c44142, ← c44143, ← c44144] at e_704_12
  have hr := e_704_12
  linear_combination hr

theorem publicBatchWrapper86_f10340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 55) = a (.wire 49 11) * a (.virt 9266) := by
  have c44145 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44146 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44147 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_13
  simp only [← c44145, ← c44146, ← c44147] at e_704_13
  have hr := e_704_13
  linear_combination hr

theorem publicBatchWrapper86_f10341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 59) = a (.wire 49 11) * a (.virt 9267) := by
  have c44148 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44149 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44150 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_14
  simp only [← c44148, ← c44149, ← c44150] at e_704_14
  have hr := e_704_14
  linear_combination hr

theorem publicBatchWrapper86_f10342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 63) = a (.wire 49 11) * a (.virt 9268) := by
  have c44151 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44152 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44153 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_15
  simp only [← c44151, ← c44152, ← c44153] at e_704_15
  have hr := e_704_15
  linear_combination hr

theorem publicBatchWrapper86_f10343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 67) = a (.wire 49 11) * a (.virt 9269) := by
  have c44154 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44155 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44156 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_704_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_16
  simp only [← c44154, ← c44155, ← c44156] at e_704_16
  have hr := e_704_16
  linear_combination hr

theorem publicBatchWrapper86_f10344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 71) = a (.wire 49 11) * a (.virt 9270) := by
  have c44157 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44158 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44159 := (publicBatchWrapper86_copies1379 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_704_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_17
  simp only [← c44157, ← c44158, ← c44159] at e_704_17
  have hr := e_704_17
  linear_combination hr

theorem publicBatchWrapper86_f10345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 75) = a (.wire 49 11) * a (.virt 9271) := by
  have c44160 := (publicBatchWrapper86_copies1380 a h).1
  have c44161 := (publicBatchWrapper86_copies1380 a h).2.1
  have c44162 := (publicBatchWrapper86_copies1380 a h).2.2.1
  have e_704_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_18
  simp only [← c44160, ← c44161, ← c44162] at e_704_18
  have hr := e_704_18
  linear_combination hr

theorem publicBatchWrapper86_f10346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 704 79) = a (.wire 49 11) * a (.virt 9272) := by
  have c44163 := (publicBatchWrapper86_copies1380 a h).2.2.2.1
  have c44164 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.1
  have c44165 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.1
  have e_704_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row704 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_704_19
  simp only [← c44163, ← c44164, ← c44165] at e_704_19
  have hr := e_704_19
  linear_combination hr

theorem publicBatchWrapper86_f10347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 3) = a (.wire 49 11) * a (.virt 9273) := by
  have c44166 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.1
  have c44167 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.1
  have c44168 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.1
  have e_705_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_0
  simp only [← c44166, ← c44167, ← c44168] at e_705_0
  have hr := e_705_0
  linear_combination hr

theorem publicBatchWrapper86_f10348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 7) = a (.wire 49 11) * a (.virt 9274) := by
  have c44169 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.1
  have c44170 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44171 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_1
  simp only [← c44169, ← c44170, ← c44171] at e_705_1
  have hr := e_705_1
  linear_combination hr

theorem publicBatchWrapper86_f10349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 11) = a (.wire 49 11) * a (.virt 9275) := by
  have c44172 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44173 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44174 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_2
  simp only [← c44172, ← c44173, ← c44174] at e_705_2
  have hr := e_705_2
  linear_combination hr

theorem publicBatchWrapper86_f10350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 15) = a (.wire 49 11) * a (.virt 9276) := by
  have c44175 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44176 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44177 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_3
  simp only [← c44175, ← c44176, ← c44177] at e_705_3
  have hr := e_705_3
  linear_combination hr

theorem publicBatchWrapper86_f10351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 19) = a (.wire 49 11) * a (.virt 9277) := by
  have c44178 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44179 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44180 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_4
  simp only [← c44178, ← c44179, ← c44180] at e_705_4
  have hr := e_705_4
  linear_combination hr

theorem publicBatchWrapper86_f10352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 23) = a (.wire 49 11) * a (.virt 9278) := by
  have c44181 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44182 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44183 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_5
  simp only [← c44181, ← c44182, ← c44183] at e_705_5
  have hr := e_705_5
  linear_combination hr

theorem publicBatchWrapper86_f10353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 27) = a (.wire 49 11) * a (.virt 9279) := by
  have c44184 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44185 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44186 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_6
  simp only [← c44184, ← c44185, ← c44186] at e_705_6
  have hr := e_705_6
  linear_combination hr

theorem publicBatchWrapper86_f10354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 31) = a (.wire 49 11) * a (.virt 9280) := by
  have c44187 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44188 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44189 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_7
  simp only [← c44187, ← c44188, ← c44189] at e_705_7
  have hr := e_705_7
  linear_combination hr

theorem publicBatchWrapper86_f10355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 35) = a (.wire 49 11) * a (.virt 9281) := by
  have c44190 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44191 := (publicBatchWrapper86_copies1380 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44192 := (publicBatchWrapper86_copies1381 a h).1
  have e_705_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_8
  simp only [← c44190, ← c44191, ← c44192] at e_705_8
  have hr := e_705_8
  linear_combination hr

theorem publicBatchWrapper86_f10356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 39) = a (.wire 49 11) * a (.virt 9282) := by
  have c44193 := (publicBatchWrapper86_copies1381 a h).2.1
  have c44194 := (publicBatchWrapper86_copies1381 a h).2.2.1
  have c44195 := (publicBatchWrapper86_copies1381 a h).2.2.2.1
  have e_705_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_9
  simp only [← c44193, ← c44194, ← c44195] at e_705_9
  have hr := e_705_9
  linear_combination hr

theorem publicBatchWrapper86_f10357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 43) = a (.wire 49 11) * a (.virt 9283) := by
  have c44196 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.1
  have c44197 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.1
  have c44198 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.1
  have e_705_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_10
  simp only [← c44196, ← c44197, ← c44198] at e_705_10
  have hr := e_705_10
  linear_combination hr

theorem publicBatchWrapper86_f10358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 47) = a (.wire 49 11) * a (.virt 9284) := by
  have c44199 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.1
  have c44200 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.1
  have c44201 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.1
  have e_705_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_11
  simp only [← c44199, ← c44200, ← c44201] at e_705_11
  have hr := e_705_11
  linear_combination hr

theorem publicBatchWrapper86_f10359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 51) = a (.wire 49 11) * a (.virt 9285) := by
  have c44202 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44203 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44204 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_12
  simp only [← c44202, ← c44203, ← c44204] at e_705_12
  have hr := e_705_12
  linear_combination hr

theorem publicBatchWrapper86_f10360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 55) = a (.wire 49 11) * a (.virt 9286) := by
  have c44205 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44206 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44207 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_13
  simp only [← c44205, ← c44206, ← c44207] at e_705_13
  have hr := e_705_13
  linear_combination hr

theorem publicBatchWrapper86_f10361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 59) = a (.wire 49 11) * a (.virt 9287) := by
  have c44208 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44209 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44210 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_14
  simp only [← c44208, ← c44209, ← c44210] at e_705_14
  have hr := e_705_14
  linear_combination hr

theorem publicBatchWrapper86_f10362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 63) = a (.wire 49 11) * a (.virt 9288) := by
  have c44211 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44212 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44213 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_15
  simp only [← c44211, ← c44212, ← c44213] at e_705_15
  have hr := e_705_15
  linear_combination hr

theorem publicBatchWrapper86_f10363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 67) = a (.wire 49 11) * a (.virt 9289) := by
  have c44214 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44215 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44216 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_16
  simp only [← c44214, ← c44215, ← c44216] at e_705_16
  have hr := e_705_16
  linear_combination hr

theorem publicBatchWrapper86_f10364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 71) = a (.wire 49 11) * a (.virt 9290) := by
  have c44217 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44218 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44219 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_17
  simp only [← c44217, ← c44218, ← c44219] at e_705_17
  have hr := e_705_17
  linear_combination hr

theorem publicBatchWrapper86_f10365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 75) = a (.wire 49 11) * a (.virt 9291) := by
  have c44220 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44221 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44222 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_705_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_18
  simp only [← c44220, ← c44221, ← c44222] at e_705_18
  have hr := e_705_18
  linear_combination hr

theorem publicBatchWrapper86_f10366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 705 79) = a (.wire 49 11) * a (.virt 9292) := by
  have c44223 := (publicBatchWrapper86_copies1381 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44224 := (publicBatchWrapper86_copies1382 a h).1
  have c44225 := (publicBatchWrapper86_copies1382 a h).2.1
  have e_705_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row705 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_705_19
  simp only [← c44223, ← c44224, ← c44225] at e_705_19
  have hr := e_705_19
  linear_combination hr

theorem publicBatchWrapper86_f10367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 3) = a (.wire 49 11) * a (.virt 9293) := by
  have c44226 := (publicBatchWrapper86_copies1382 a h).2.2.1
  have c44227 := (publicBatchWrapper86_copies1382 a h).2.2.2.1
  have c44228 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.1
  have e_706_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_0
  simp only [← c44226, ← c44227, ← c44228] at e_706_0
  have hr := e_706_0
  linear_combination hr

theorem publicBatchWrapper86_f10368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 7) = a (.wire 49 11) * a (.virt 9294) := by
  have c44229 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.1
  have c44230 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.1
  have c44231 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.1
  have e_706_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_1
  simp only [← c44229, ← c44230, ← c44231] at e_706_1
  have hr := e_706_1
  linear_combination hr

theorem publicBatchWrapper86_f10369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 11) = a (.wire 49 11) * a (.virt 9295) := by
  have c44232 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.1
  have c44233 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.1
  have c44234 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_706_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_2
  simp only [← c44232, ← c44233, ← c44234] at e_706_2
  have hr := e_706_2
  linear_combination hr

theorem publicBatchWrapper86_f10370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 15) = a (.wire 49 11) * a (.virt 9296) := by
  have c44235 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44236 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44237 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_3
  simp only [← c44235, ← c44236, ← c44237] at e_706_3
  have hr := e_706_3
  linear_combination hr

theorem publicBatchWrapper86_f10371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 19) = a (.wire 49 11) * a (.virt 9297) := by
  have c44238 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44239 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44240 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_4
  simp only [← c44238, ← c44239, ← c44240] at e_706_4
  have hr := e_706_4
  linear_combination hr

theorem publicBatchWrapper86_f10372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 23) = a (.wire 49 11) * a (.virt 9298) := by
  have c44241 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44242 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44243 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_5
  simp only [← c44241, ← c44242, ← c44243] at e_706_5
  have hr := e_706_5
  linear_combination hr

theorem publicBatchWrapper86_f10373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 27) = a (.wire 49 11) * a (.virt 9299) := by
  have c44244 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44245 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44246 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_6
  simp only [← c44244, ← c44245, ← c44246] at e_706_6
  have hr := e_706_6
  linear_combination hr

theorem publicBatchWrapper86_f10374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 31) = a (.wire 49 11) * a (.virt 9300) := by
  have c44247 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44248 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44249 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_7
  simp only [← c44247, ← c44248, ← c44249] at e_706_7
  have hr := e_706_7
  linear_combination hr

theorem publicBatchWrapper86_f10375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 35) = a (.wire 49 11) * a (.virt 9301) := by
  have c44250 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44251 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44252 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_8
  simp only [← c44250, ← c44251, ← c44252] at e_706_8
  have hr := e_706_8
  linear_combination hr

theorem publicBatchWrapper86_f10376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 39) = a (.wire 49 11) * a (.virt 9302) := by
  have c44253 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44254 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44255 := (publicBatchWrapper86_copies1382 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_706_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_9
  simp only [← c44253, ← c44254, ← c44255] at e_706_9
  have hr := e_706_9
  linear_combination hr

theorem publicBatchWrapper86_f10377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 43) = a (.wire 49 11) * a (.virt 9303) := by
  have c44256 := (publicBatchWrapper86_copies1383 a h).1
  have c44257 := (publicBatchWrapper86_copies1383 a h).2.1
  have c44258 := (publicBatchWrapper86_copies1383 a h).2.2.1
  have e_706_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_10
  simp only [← c44256, ← c44257, ← c44258] at e_706_10
  have hr := e_706_10
  linear_combination hr

theorem publicBatchWrapper86_f10378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 47) = a (.wire 49 11) * a (.virt 9304) := by
  have c44259 := (publicBatchWrapper86_copies1383 a h).2.2.2.1
  have c44260 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.1
  have c44261 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.1
  have e_706_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_11
  simp only [← c44259, ← c44260, ← c44261] at e_706_11
  have hr := e_706_11
  linear_combination hr

theorem publicBatchWrapper86_f10379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 51) = a (.wire 49 11) * a (.virt 9305) := by
  have c44262 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.1
  have c44263 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.1
  have c44264 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.1
  have e_706_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_12
  simp only [← c44262, ← c44263, ← c44264] at e_706_12
  have hr := e_706_12
  linear_combination hr

theorem publicBatchWrapper86_f10380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 55) = a (.wire 49 11) * a (.virt 9306) := by
  have c44265 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.1
  have c44266 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44267 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_13
  simp only [← c44265, ← c44266, ← c44267] at e_706_13
  have hr := e_706_13
  linear_combination hr

theorem publicBatchWrapper86_f10381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 59) = a (.wire 49 11) * a (.virt 9307) := by
  have c44268 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44269 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44270 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_14
  simp only [← c44268, ← c44269, ← c44270] at e_706_14
  have hr := e_706_14
  linear_combination hr

theorem publicBatchWrapper86_f10382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 63) = a (.wire 49 11) * a (.virt 9308) := by
  have c44271 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44272 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44273 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_15
  simp only [← c44271, ← c44272, ← c44273] at e_706_15
  have hr := e_706_15
  linear_combination hr

theorem publicBatchWrapper86_f10383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 67) = a (.wire 49 11) * a (.virt 9309) := by
  have c44274 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44275 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44276 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_16
  simp only [← c44274, ← c44275, ← c44276] at e_706_16
  have hr := e_706_16
  linear_combination hr

theorem publicBatchWrapper86_f10384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 71) = a (.wire 49 11) * a (.virt 9310) := by
  have c44277 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44278 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44279 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_17
  simp only [← c44277, ← c44278, ← c44279] at e_706_17
  have hr := e_706_17
  linear_combination hr

theorem publicBatchWrapper86_f10385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 75) = a (.wire 49 11) * a (.virt 9311) := by
  have c44280 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44281 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44282 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_18
  simp only [← c44280, ← c44281, ← c44282] at e_706_18
  have hr := e_706_18
  linear_combination hr

theorem publicBatchWrapper86_f10386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 706 79) = a (.wire 49 11) * a (.virt 9312) := by
  have c44283 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44284 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44285 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_706_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row706 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_706_19
  simp only [← c44283, ← c44284, ← c44285] at e_706_19
  have hr := e_706_19
  linear_combination hr

theorem publicBatchWrapper86_f10387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 3) = a (.wire 49 11) * a (.virt 9313) := by
  have c44286 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44287 := (publicBatchWrapper86_copies1383 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44288 := (publicBatchWrapper86_copies1384 a h).1
  have e_707_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_0
  simp only [← c44286, ← c44287, ← c44288] at e_707_0
  have hr := e_707_0
  linear_combination hr

theorem publicBatchWrapper86_f10388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 7) = a (.wire 49 11) * a (.virt 9314) := by
  have c44289 := (publicBatchWrapper86_copies1384 a h).2.1
  have c44290 := (publicBatchWrapper86_copies1384 a h).2.2.1
  have c44291 := (publicBatchWrapper86_copies1384 a h).2.2.2.1
  have e_707_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_1
  simp only [← c44289, ← c44290, ← c44291] at e_707_1
  have hr := e_707_1
  linear_combination hr

theorem publicBatchWrapper86_f10389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 11) = a (.wire 49 11) * a (.virt 9315) := by
  have c44292 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.1
  have c44293 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.1
  have c44294 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.1
  have e_707_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_2
  simp only [← c44292, ← c44293, ← c44294] at e_707_2
  have hr := e_707_2
  linear_combination hr

theorem publicBatchWrapper86_f10390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 15) = a (.wire 49 11) * a (.virt 9316) := by
  have c44295 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.1
  have c44296 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.1
  have c44297 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.1
  have e_707_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_3
  simp only [← c44295, ← c44296, ← c44297] at e_707_3
  have hr := e_707_3
  linear_combination hr

theorem publicBatchWrapper86_f10391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 19) = a (.wire 49 11) * a (.virt 9317) := by
  have c44298 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44299 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44300 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_4
  simp only [← c44298, ← c44299, ← c44300] at e_707_4
  have hr := e_707_4
  linear_combination hr

theorem publicBatchWrapper86_f10392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 23) = a (.wire 49 11) * a (.virt 9318) := by
  have c44301 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44302 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44303 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_5
  simp only [← c44301, ← c44302, ← c44303] at e_707_5
  have hr := e_707_5
  linear_combination hr

theorem publicBatchWrapper86_f10393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 27) = a (.wire 49 11) * a (.virt 9319) := by
  have c44304 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44305 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44306 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_6
  simp only [← c44304, ← c44305, ← c44306] at e_707_6
  have hr := e_707_6
  linear_combination hr

theorem publicBatchWrapper86_f10394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 31) = a (.wire 49 11) * a (.virt 9320) := by
  have c44307 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44308 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44309 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_7
  simp only [← c44307, ← c44308, ← c44309] at e_707_7
  have hr := e_707_7
  linear_combination hr

theorem publicBatchWrapper86_f10395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 35) = a (.wire 49 11) * a (.virt 9321) := by
  have c44310 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44311 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44312 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_8
  simp only [← c44310, ← c44311, ← c44312] at e_707_8
  have hr := e_707_8
  linear_combination hr

theorem publicBatchWrapper86_f10396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 39) = a (.wire 49 11) * a (.virt 9322) := by
  have c44313 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44314 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44315 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_9
  simp only [← c44313, ← c44314, ← c44315] at e_707_9
  have hr := e_707_9
  linear_combination hr

theorem publicBatchWrapper86_f10397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 43) = a (.wire 49 11) * a (.virt 9323) := by
  have c44316 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44317 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44318 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_10
  simp only [← c44316, ← c44317, ← c44318] at e_707_10
  have hr := e_707_10
  linear_combination hr

theorem publicBatchWrapper86_f10398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 47) = a (.wire 49 11) * a (.virt 9324) := by
  have c44319 := (publicBatchWrapper86_copies1384 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44320 := (publicBatchWrapper86_copies1385 a h).1
  have c44321 := (publicBatchWrapper86_copies1385 a h).2.1
  have e_707_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_11
  simp only [← c44319, ← c44320, ← c44321] at e_707_11
  have hr := e_707_11
  linear_combination hr

theorem publicBatchWrapper86_f10399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 51) = a (.wire 49 11) * a (.virt 9325) := by
  have c44322 := (publicBatchWrapper86_copies1385 a h).2.2.1
  have c44323 := (publicBatchWrapper86_copies1385 a h).2.2.2.1
  have c44324 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.1
  have e_707_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_12
  simp only [← c44322, ← c44323, ← c44324] at e_707_12
  have hr := e_707_12
  linear_combination hr

theorem publicBatchWrapper86_f10400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 55) = a (.wire 49 11) * a (.virt 9326) := by
  have c44325 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.1
  have c44326 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.1
  have c44327 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.1
  have e_707_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_13
  simp only [← c44325, ← c44326, ← c44327] at e_707_13
  have hr := e_707_13
  linear_combination hr

theorem publicBatchWrapper86_f10401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 59) = a (.wire 49 11) * a (.virt 9327) := by
  have c44328 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.1
  have c44329 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.1
  have c44330 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_707_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_14
  simp only [← c44328, ← c44329, ← c44330] at e_707_14
  have hr := e_707_14
  linear_combination hr

theorem publicBatchWrapper86_f10402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 63) = a (.wire 49 11) * a (.virt 9328) := by
  have c44331 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44332 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44333 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_15
  simp only [← c44331, ← c44332, ← c44333] at e_707_15
  have hr := e_707_15
  linear_combination hr

theorem publicBatchWrapper86_f10403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 67) = a (.wire 49 11) * a (.virt 9329) := by
  have c44334 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44335 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44336 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_16
  simp only [← c44334, ← c44335, ← c44336] at e_707_16
  have hr := e_707_16
  linear_combination hr

theorem publicBatchWrapper86_f10404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 71) = a (.wire 49 11) * a (.virt 9330) := by
  have c44337 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44338 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44339 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_17
  simp only [← c44337, ← c44338, ← c44339] at e_707_17
  have hr := e_707_17
  linear_combination hr

theorem publicBatchWrapper86_f10405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 75) = a (.wire 49 11) * a (.virt 9331) := by
  have c44340 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44341 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44342 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_18
  simp only [← c44340, ← c44341, ← c44342] at e_707_18
  have hr := e_707_18
  linear_combination hr

theorem publicBatchWrapper86_f10406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 707 79) = a (.wire 49 11) * a (.virt 9332) := by
  have c44343 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44344 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44345 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_707_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row707 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_707_19
  simp only [← c44343, ← c44344, ← c44345] at e_707_19
  have hr := e_707_19
  linear_combination hr

theorem publicBatchWrapper86_f10407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 3) = a (.wire 49 11) * a (.virt 9333) := by
  have c44346 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44347 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44348 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_0
  simp only [← c44346, ← c44347, ← c44348] at e_708_0
  have hr := e_708_0
  linear_combination hr

theorem publicBatchWrapper86_f10408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 7) = a (.wire 49 11) * a (.virt 9334) := by
  have c44349 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44350 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44351 := (publicBatchWrapper86_copies1385 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_708_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_1
  simp only [← c44349, ← c44350, ← c44351] at e_708_1
  have hr := e_708_1
  linear_combination hr

theorem publicBatchWrapper86_f10409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 11) = a (.wire 49 11) * a (.virt 9335) := by
  have c44352 := (publicBatchWrapper86_copies1386 a h).1
  have c44353 := (publicBatchWrapper86_copies1386 a h).2.1
  have c44354 := (publicBatchWrapper86_copies1386 a h).2.2.1
  have e_708_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_2
  simp only [← c44352, ← c44353, ← c44354] at e_708_2
  have hr := e_708_2
  linear_combination hr

theorem publicBatchWrapper86_f10410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 15) = a (.wire 49 11) * a (.virt 9336) := by
  have c44355 := (publicBatchWrapper86_copies1386 a h).2.2.2.1
  have c44356 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.1
  have c44357 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.1
  have e_708_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_3
  simp only [← c44355, ← c44356, ← c44357] at e_708_3
  have hr := e_708_3
  linear_combination hr

theorem publicBatchWrapper86_f10411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 19) = a (.wire 49 11) * a (.virt 9337) := by
  have c44358 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.1
  have c44359 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.1
  have c44360 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.1
  have e_708_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_4
  simp only [← c44358, ← c44359, ← c44360] at e_708_4
  have hr := e_708_4
  linear_combination hr

theorem publicBatchWrapper86_f10412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 23) = a (.wire 49 11) * a (.virt 9338) := by
  have c44361 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.1
  have c44362 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44363 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_5
  simp only [← c44361, ← c44362, ← c44363] at e_708_5
  have hr := e_708_5
  linear_combination hr

theorem publicBatchWrapper86_f10413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 27) = a (.wire 49 11) * a (.virt 9339) := by
  have c44364 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44365 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44366 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_6
  simp only [← c44364, ← c44365, ← c44366] at e_708_6
  have hr := e_708_6
  linear_combination hr

theorem publicBatchWrapper86_f10414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 31) = a (.wire 49 11) * a (.virt 9340) := by
  have c44367 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44368 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44369 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_7
  simp only [← c44367, ← c44368, ← c44369] at e_708_7
  have hr := e_708_7
  linear_combination hr

theorem publicBatchWrapper86_f10415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 35) = a (.wire 49 11) * a (.virt 9341) := by
  have c44370 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44371 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44372 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_8
  simp only [← c44370, ← c44371, ← c44372] at e_708_8
  have hr := e_708_8
  linear_combination hr

theorem publicBatchWrapper86_f10416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 39) = a (.wire 49 11) * a (.virt 9342) := by
  have c44373 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44374 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44375 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_9
  simp only [← c44373, ← c44374, ← c44375] at e_708_9
  have hr := e_708_9
  linear_combination hr

theorem publicBatchWrapper86_f10417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 43) = a (.wire 49 11) * a (.virt 9343) := by
  have c44376 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44377 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44378 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_10
  simp only [← c44376, ← c44377, ← c44378] at e_708_10
  have hr := e_708_10
  linear_combination hr

theorem publicBatchWrapper86_f10418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 47) = a (.wire 49 11) * a (.virt 9344) := by
  have c44379 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44380 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44381 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_11
  simp only [← c44379, ← c44380, ← c44381] at e_708_11
  have hr := e_708_11
  linear_combination hr

theorem publicBatchWrapper86_f10419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 51) = a (.wire 49 11) * a (.virt 9345) := by
  have c44382 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44383 := (publicBatchWrapper86_copies1386 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44384 := (publicBatchWrapper86_copies1387 a h).1
  have e_708_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_12
  simp only [← c44382, ← c44383, ← c44384] at e_708_12
  have hr := e_708_12
  linear_combination hr

theorem publicBatchWrapper86_f10420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 55) = a (.wire 49 11) * a (.virt 9346) := by
  have c44385 := (publicBatchWrapper86_copies1387 a h).2.1
  have c44386 := (publicBatchWrapper86_copies1387 a h).2.2.1
  have c44387 := (publicBatchWrapper86_copies1387 a h).2.2.2.1
  have e_708_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_13
  simp only [← c44385, ← c44386, ← c44387] at e_708_13
  have hr := e_708_13
  linear_combination hr

theorem publicBatchWrapper86_f10421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 59) = a (.wire 49 11) * a (.virt 9347) := by
  have c44388 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.1
  have c44389 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.1
  have c44390 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.1
  have e_708_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_14
  simp only [← c44388, ← c44389, ← c44390] at e_708_14
  have hr := e_708_14
  linear_combination hr

theorem publicBatchWrapper86_f10422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 63) = a (.wire 49 11) * a (.virt 9348) := by
  have c44391 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.1
  have c44392 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.1
  have c44393 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.1
  have e_708_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_15
  simp only [← c44391, ← c44392, ← c44393] at e_708_15
  have hr := e_708_15
  linear_combination hr

theorem publicBatchWrapper86_f10423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 67) = a (.wire 49 11) * a (.virt 9349) := by
  have c44394 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44395 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44396 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_16
  simp only [← c44394, ← c44395, ← c44396] at e_708_16
  have hr := e_708_16
  linear_combination hr

theorem publicBatchWrapper86_f10424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 71) = a (.wire 49 11) * a (.virt 9350) := by
  have c44397 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44398 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44399 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_17
  simp only [← c44397, ← c44398, ← c44399] at e_708_17
  have hr := e_708_17
  linear_combination hr

theorem publicBatchWrapper86_f10425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 75) = a (.wire 49 11) * a (.virt 9351) := by
  have c44400 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44401 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44402 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_18
  simp only [← c44400, ← c44401, ← c44402] at e_708_18
  have hr := e_708_18
  linear_combination hr

theorem publicBatchWrapper86_f10426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 708 79) = a (.wire 49 11) * a (.virt 9352) := by
  have c44403 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44404 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44405 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_708_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row708 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_708_19
  simp only [← c44403, ← c44404, ← c44405] at e_708_19
  have hr := e_708_19
  linear_combination hr

theorem publicBatchWrapper86_f10427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 3) = a (.wire 49 11) * a (.virt 9353) := by
  have c44406 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44407 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44408 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_0
  simp only [← c44406, ← c44407, ← c44408] at e_709_0
  have hr := e_709_0
  linear_combination hr

theorem publicBatchWrapper86_f10428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 7) = a (.wire 49 11) * a (.virt 9354) := by
  have c44409 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44410 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44411 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_1
  simp only [← c44409, ← c44410, ← c44411] at e_709_1
  have hr := e_709_1
  linear_combination hr

theorem publicBatchWrapper86_f10429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 11) = a (.wire 49 11) * a (.virt 9355) := by
  have c44412 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44413 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44414 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_2
  simp only [← c44412, ← c44413, ← c44414] at e_709_2
  have hr := e_709_2
  linear_combination hr

theorem publicBatchWrapper86_f10430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 15) = a (.wire 49 11) * a (.virt 9356) := by
  have c44415 := (publicBatchWrapper86_copies1387 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44416 := (publicBatchWrapper86_copies1388 a h).1
  have c44417 := (publicBatchWrapper86_copies1388 a h).2.1
  have e_709_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_3
  simp only [← c44415, ← c44416, ← c44417] at e_709_3
  have hr := e_709_3
  linear_combination hr

theorem publicBatchWrapper86_f10431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 19) = a (.wire 49 11) * a (.virt 9357) := by
  have c44418 := (publicBatchWrapper86_copies1388 a h).2.2.1
  have c44419 := (publicBatchWrapper86_copies1388 a h).2.2.2.1
  have c44420 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.1
  have e_709_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_4
  simp only [← c44418, ← c44419, ← c44420] at e_709_4
  have hr := e_709_4
  linear_combination hr

theorem publicBatchWrapper86_f10432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 23) = a (.wire 49 11) * a (.virt 9358) := by
  have c44421 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.1
  have c44422 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.1
  have c44423 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.1
  have e_709_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_5
  simp only [← c44421, ← c44422, ← c44423] at e_709_5
  have hr := e_709_5
  linear_combination hr

theorem publicBatchWrapper86_f10433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 27) = a (.wire 49 11) * a (.virt 9359) := by
  have c44424 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.1
  have c44425 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.1
  have c44426 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_709_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_6
  simp only [← c44424, ← c44425, ← c44426] at e_709_6
  have hr := e_709_6
  linear_combination hr

theorem publicBatchWrapper86_f10434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 31) = a (.wire 49 11) * a (.virt 9360) := by
  have c44427 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44428 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44429 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_7
  simp only [← c44427, ← c44428, ← c44429] at e_709_7
  have hr := e_709_7
  linear_combination hr

theorem publicBatchWrapper86_f10435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 35) = a (.wire 49 11) * a (.virt 9361) := by
  have c44430 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44431 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44432 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_8
  simp only [← c44430, ← c44431, ← c44432] at e_709_8
  have hr := e_709_8
  linear_combination hr

theorem publicBatchWrapper86_f10436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 39) = a (.wire 49 11) * a (.virt 9362) := by
  have c44433 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44434 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44435 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_9
  simp only [← c44433, ← c44434, ← c44435] at e_709_9
  have hr := e_709_9
  linear_combination hr

theorem publicBatchWrapper86_f10437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 43) = a (.wire 49 11) * a (.virt 9363) := by
  have c44436 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44437 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44438 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_10
  simp only [← c44436, ← c44437, ← c44438] at e_709_10
  have hr := e_709_10
  linear_combination hr

theorem publicBatchWrapper86_f10438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 47) = a (.wire 49 11) * a (.virt 9364) := by
  have c44439 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44440 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44441 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_11
  simp only [← c44439, ← c44440, ← c44441] at e_709_11
  have hr := e_709_11
  linear_combination hr

theorem publicBatchWrapper86_f10439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 51) = a (.wire 49 11) * a (.virt 9365) := by
  have c44442 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44443 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44444 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_12
  simp only [← c44442, ← c44443, ← c44444] at e_709_12
  have hr := e_709_12
  linear_combination hr

theorem publicBatchWrapper86_f10440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 55) = a (.wire 49 11) * a (.virt 9366) := by
  have c44445 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44446 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44447 := (publicBatchWrapper86_copies1388 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_709_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_13
  simp only [← c44445, ← c44446, ← c44447] at e_709_13
  have hr := e_709_13
  linear_combination hr

theorem publicBatchWrapper86_f10441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 59) = a (.wire 49 11) * a (.virt 9367) := by
  have c44448 := (publicBatchWrapper86_copies1389 a h).1
  have c44449 := (publicBatchWrapper86_copies1389 a h).2.1
  have c44450 := (publicBatchWrapper86_copies1389 a h).2.2.1
  have e_709_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_14
  simp only [← c44448, ← c44449, ← c44450] at e_709_14
  have hr := e_709_14
  linear_combination hr

theorem publicBatchWrapper86_f10442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 63) = a (.wire 49 11) * a (.virt 9368) := by
  have c44451 := (publicBatchWrapper86_copies1389 a h).2.2.2.1
  have c44452 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.1
  have c44453 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.1
  have e_709_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_15
  simp only [← c44451, ← c44452, ← c44453] at e_709_15
  have hr := e_709_15
  linear_combination hr

theorem publicBatchWrapper86_f10443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 67) = a (.wire 49 11) * a (.virt 9369) := by
  have c44454 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.1
  have c44455 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.1
  have c44456 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.1
  have e_709_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_16
  simp only [← c44454, ← c44455, ← c44456] at e_709_16
  have hr := e_709_16
  linear_combination hr

theorem publicBatchWrapper86_f10444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 71) = a (.wire 49 47) * a (.virt 9410) := by
  have c44457 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.1
  have c44458 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44459 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_17
  simp only [← c44457, ← c44458, ← c44459] at e_709_17
  have hr := e_709_17
  linear_combination hr

theorem publicBatchWrapper86_f10445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 75) = a (.wire 49 47) * a (.virt 9411) := by
  have c44460 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44461 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44462 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_18
  simp only [← c44460, ← c44461, ← c44462] at e_709_18
  have hr := e_709_18
  linear_combination hr

theorem publicBatchWrapper86_f10446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 709 79) = a (.wire 49 47) * a (.virt 9412) := by
  have c44463 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44464 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44465 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_709_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row709 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_709_19
  simp only [← c44463, ← c44464, ← c44465] at e_709_19
  have hr := e_709_19
  linear_combination hr

theorem publicBatchWrapper86_f10447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 3) = a (.wire 49 47) * a (.virt 9413) := by
  have c44466 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44467 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44468 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_0
  simp only [← c44466, ← c44467, ← c44468] at e_710_0
  have hr := e_710_0
  linear_combination hr

theorem publicBatchWrapper86_f10448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 7) = a (.wire 49 47) * a (.virt 9414) := by
  have c44469 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44470 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44471 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_1
  simp only [← c44469, ← c44470, ← c44471] at e_710_1
  have hr := e_710_1
  linear_combination hr

theorem publicBatchWrapper86_f10449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 11) = a (.wire 49 47) * a (.virt 9415) := by
  have c44472 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44473 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44474 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_2
  simp only [← c44472, ← c44473, ← c44474] at e_710_2
  have hr := e_710_2
  linear_combination hr

theorem publicBatchWrapper86_f10450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 15) = a (.wire 49 47) * a (.virt 9416) := by
  have c44475 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44476 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44477 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_3
  simp only [← c44475, ← c44476, ← c44477] at e_710_3
  have hr := e_710_3
  linear_combination hr

theorem publicBatchWrapper86_f10451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 19) = a (.wire 49 47) * a (.virt 9417) := by
  have c44478 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44479 := (publicBatchWrapper86_copies1389 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44480 := (publicBatchWrapper86_copies1390 a h).1
  have e_710_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_4
  simp only [← c44478, ← c44479, ← c44480] at e_710_4
  have hr := e_710_4
  linear_combination hr

theorem publicBatchWrapper86_f10452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 23) = a (.wire 49 47) * a (.virt 9418) := by
  have c44481 := (publicBatchWrapper86_copies1390 a h).2.1
  have c44482 := (publicBatchWrapper86_copies1390 a h).2.2.1
  have c44483 := (publicBatchWrapper86_copies1390 a h).2.2.2.1
  have e_710_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_5
  simp only [← c44481, ← c44482, ← c44483] at e_710_5
  have hr := e_710_5
  linear_combination hr

theorem publicBatchWrapper86_f10453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 27) = a (.wire 49 47) * a (.virt 9419) := by
  have c44484 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.1
  have c44485 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.1
  have c44486 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.1
  have e_710_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_6
  simp only [← c44484, ← c44485, ← c44486] at e_710_6
  have hr := e_710_6
  linear_combination hr

theorem publicBatchWrapper86_f10454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 31) = a (.wire 49 47) * a (.virt 9420) := by
  have c44487 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.1
  have c44488 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.1
  have c44489 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.1
  have e_710_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_7
  simp only [← c44487, ← c44488, ← c44489] at e_710_7
  have hr := e_710_7
  linear_combination hr

theorem publicBatchWrapper86_f10455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 35) = a (.wire 49 47) * a (.virt 9421) := by
  have c44490 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44491 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44492 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_8
  simp only [← c44490, ← c44491, ← c44492] at e_710_8
  have hr := e_710_8
  linear_combination hr

theorem publicBatchWrapper86_f10456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 39) = a (.wire 49 47) * a (.virt 9422) := by
  have c44493 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44494 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44495 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_9
  simp only [← c44493, ← c44494, ← c44495] at e_710_9
  have hr := e_710_9
  linear_combination hr

theorem publicBatchWrapper86_f10457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 43) = a (.wire 49 47) * a (.virt 9423) := by
  have c44496 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44497 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44498 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_10
  simp only [← c44496, ← c44497, ← c44498] at e_710_10
  have hr := e_710_10
  linear_combination hr

theorem publicBatchWrapper86_f10458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 47) = a (.wire 49 47) * a (.virt 9424) := by
  have c44499 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44500 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44501 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_11
  simp only [← c44499, ← c44500, ← c44501] at e_710_11
  have hr := e_710_11
  linear_combination hr

theorem publicBatchWrapper86_f10459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 51) = a (.wire 49 47) * a (.virt 9425) := by
  have c44502 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44503 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44504 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_12
  simp only [← c44502, ← c44503, ← c44504] at e_710_12
  have hr := e_710_12
  linear_combination hr

theorem publicBatchWrapper86_f10460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 55) = a (.wire 49 47) * a (.virt 9426) := by
  have c44505 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44506 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44507 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_13
  simp only [← c44505, ← c44506, ← c44507] at e_710_13
  have hr := e_710_13
  linear_combination hr

theorem publicBatchWrapper86_f10461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 59) = a (.wire 49 47) * a (.virt 9427) := by
  have c44508 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44509 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44510 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_14
  simp only [← c44508, ← c44509, ← c44510] at e_710_14
  have hr := e_710_14
  linear_combination hr

theorem publicBatchWrapper86_f10462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 63) = a (.wire 49 47) * a (.virt 9428) := by
  have c44511 := (publicBatchWrapper86_copies1390 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44512 := (publicBatchWrapper86_copies1391 a h).1
  have c44513 := (publicBatchWrapper86_copies1391 a h).2.1
  have e_710_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_15
  simp only [← c44511, ← c44512, ← c44513] at e_710_15
  have hr := e_710_15
  linear_combination hr

theorem publicBatchWrapper86_f10463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 67) = a (.wire 49 47) * a (.virt 9429) := by
  have c44514 := (publicBatchWrapper86_copies1391 a h).2.2.1
  have c44515 := (publicBatchWrapper86_copies1391 a h).2.2.2.1
  have c44516 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.1
  have e_710_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_16
  simp only [← c44514, ← c44515, ← c44516] at e_710_16
  have hr := e_710_16
  linear_combination hr

theorem publicBatchWrapper86_f10464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 71) = a (.wire 49 47) * a (.virt 9430) := by
  have c44517 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.1
  have c44518 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.1
  have c44519 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.1
  have e_710_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_17
  simp only [← c44517, ← c44518, ← c44519] at e_710_17
  have hr := e_710_17
  linear_combination hr

theorem publicBatchWrapper86_f10465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 75) = a (.wire 49 47) * a (.virt 9431) := by
  have c44520 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.1
  have c44521 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.1
  have c44522 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_710_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_18
  simp only [← c44520, ← c44521, ← c44522] at e_710_18
  have hr := e_710_18
  linear_combination hr

theorem publicBatchWrapper86_f10466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 710 79) = a (.wire 49 47) * a (.virt 9432) := by
  have c44523 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44524 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44525 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_710_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row710 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_710_19
  simp only [← c44523, ← c44524, ← c44525] at e_710_19
  have hr := e_710_19
  linear_combination hr

theorem publicBatchWrapper86_f10467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 3) = a (.wire 49 47) * a (.virt 9433) := by
  have c44526 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44527 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44528 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_0
  simp only [← c44526, ← c44527, ← c44528] at e_711_0
  have hr := e_711_0
  linear_combination hr

theorem publicBatchWrapper86_f10468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 7) = a (.wire 49 47) * a (.virt 9434) := by
  have c44529 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44530 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44531 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_1
  simp only [← c44529, ← c44530, ← c44531] at e_711_1
  have hr := e_711_1
  linear_combination hr

theorem publicBatchWrapper86_f10469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 11) = a (.wire 49 47) * a (.virt 9435) := by
  have c44532 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44533 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44534 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_2
  simp only [← c44532, ← c44533, ← c44534] at e_711_2
  have hr := e_711_2
  linear_combination hr

theorem publicBatchWrapper86_f10470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 15) = a (.wire 49 47) * a (.virt 9436) := by
  have c44535 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44536 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44537 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_3
  simp only [← c44535, ← c44536, ← c44537] at e_711_3
  have hr := e_711_3
  linear_combination hr

theorem publicBatchWrapper86_f10471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 19) = a (.wire 49 47) * a (.virt 9437) := by
  have c44538 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44539 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44540 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_4
  simp only [← c44538, ← c44539, ← c44540] at e_711_4
  have hr := e_711_4
  linear_combination hr

theorem publicBatchWrapper86_f10472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 23) = a (.wire 49 47) * a (.virt 9438) := by
  have c44541 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44542 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44543 := (publicBatchWrapper86_copies1391 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_711_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_5
  simp only [← c44541, ← c44542, ← c44543] at e_711_5
  have hr := e_711_5
  linear_combination hr

theorem publicBatchWrapper86_f10473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 27) = a (.wire 49 47) * a (.virt 9439) := by
  have c44544 := (publicBatchWrapper86_copies1392 a h).1
  have c44545 := (publicBatchWrapper86_copies1392 a h).2.1
  have c44546 := (publicBatchWrapper86_copies1392 a h).2.2.1
  have e_711_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_6
  simp only [← c44544, ← c44545, ← c44546] at e_711_6
  have hr := e_711_6
  linear_combination hr

theorem publicBatchWrapper86_f10474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 31) = a (.wire 49 47) * a (.virt 9440) := by
  have c44547 := (publicBatchWrapper86_copies1392 a h).2.2.2.1
  have c44548 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.1
  have c44549 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.1
  have e_711_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_7
  simp only [← c44547, ← c44548, ← c44549] at e_711_7
  have hr := e_711_7
  linear_combination hr

theorem publicBatchWrapper86_f10475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 35) = a (.wire 49 47) * a (.virt 9441) := by
  have c44550 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.1
  have c44551 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.1
  have c44552 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.1
  have e_711_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_8
  simp only [← c44550, ← c44551, ← c44552] at e_711_8
  have hr := e_711_8
  linear_combination hr

theorem publicBatchWrapper86_f10476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 39) = a (.wire 49 47) * a (.virt 9442) := by
  have c44553 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.1
  have c44554 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44555 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_9
  simp only [← c44553, ← c44554, ← c44555] at e_711_9
  have hr := e_711_9
  linear_combination hr

theorem publicBatchWrapper86_f10477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 43) = a (.wire 49 47) * a (.virt 9443) := by
  have c44556 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44557 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44558 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_10
  simp only [← c44556, ← c44557, ← c44558] at e_711_10
  have hr := e_711_10
  linear_combination hr

theorem publicBatchWrapper86_f10478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 47) = a (.wire 49 47) * a (.virt 9444) := by
  have c44559 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44560 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44561 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_11
  simp only [← c44559, ← c44560, ← c44561] at e_711_11
  have hr := e_711_11
  linear_combination hr

theorem publicBatchWrapper86_f10479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 51) = a (.wire 49 47) * a (.virt 9445) := by
  have c44562 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44563 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44564 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_12
  simp only [← c44562, ← c44563, ← c44564] at e_711_12
  have hr := e_711_12
  linear_combination hr

theorem publicBatchWrapper86_f10480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 55) = a (.wire 49 47) * a (.virt 9446) := by
  have c44565 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44566 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44567 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_13
  simp only [← c44565, ← c44566, ← c44567] at e_711_13
  have hr := e_711_13
  linear_combination hr

theorem publicBatchWrapper86_f10481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 59) = a (.wire 49 47) * a (.virt 9447) := by
  have c44568 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44569 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44570 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_14
  simp only [← c44568, ← c44569, ← c44570] at e_711_14
  have hr := e_711_14
  linear_combination hr

theorem publicBatchWrapper86_f10482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 63) = a (.wire 49 47) * a (.virt 9448) := by
  have c44571 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44572 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44573 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_711_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_15
  simp only [← c44571, ← c44572, ← c44573] at e_711_15
  have hr := e_711_15
  linear_combination hr

theorem publicBatchWrapper86_f10483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 67) = a (.wire 49 47) * a (.virt 9449) := by
  have c44574 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44575 := (publicBatchWrapper86_copies1392 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44576 := (publicBatchWrapper86_copies1393 a h).1
  have e_711_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_16
  simp only [← c44574, ← c44575, ← c44576] at e_711_16
  have hr := e_711_16
  linear_combination hr

theorem publicBatchWrapper86_f10484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 71) = a (.wire 49 47) * a (.virt 9450) := by
  have c44577 := (publicBatchWrapper86_copies1393 a h).2.1
  have c44578 := (publicBatchWrapper86_copies1393 a h).2.2.1
  have c44579 := (publicBatchWrapper86_copies1393 a h).2.2.2.1
  have e_711_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_17
  simp only [← c44577, ← c44578, ← c44579] at e_711_17
  have hr := e_711_17
  linear_combination hr

theorem publicBatchWrapper86_f10485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 75) = a (.wire 49 47) * a (.virt 9451) := by
  have c44580 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.1
  have c44581 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.1
  have c44582 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.1
  have e_711_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_18
  simp only [← c44580, ← c44581, ← c44582] at e_711_18
  have hr := e_711_18
  linear_combination hr

theorem publicBatchWrapper86_f10486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 711 79) = a (.wire 49 47) * a (.virt 9452) := by
  have c44583 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.1
  have c44584 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.1
  have c44585 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.1
  have e_711_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row711 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_711_19
  simp only [← c44583, ← c44584, ← c44585] at e_711_19
  have hr := e_711_19
  linear_combination hr

theorem publicBatchWrapper86_f10487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 3) = a (.wire 49 47) * a (.virt 9453) := by
  have c44586 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44587 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44588 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_0
  simp only [← c44586, ← c44587, ← c44588] at e_712_0
  have hr := e_712_0
  linear_combination hr

theorem publicBatchWrapper86_f10488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 7) = a (.wire 49 47) * a (.virt 9454) := by
  have c44589 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44590 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44591 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_1
  simp only [← c44589, ← c44590, ← c44591] at e_712_1
  have hr := e_712_1
  linear_combination hr

theorem publicBatchWrapper86_f10489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 11) = a (.wire 49 47) * a (.virt 9455) := by
  have c44592 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44593 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44594 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_2
  simp only [← c44592, ← c44593, ← c44594] at e_712_2
  have hr := e_712_2
  linear_combination hr

theorem publicBatchWrapper86_f10490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 15) = a (.wire 49 47) * a (.virt 9456) := by
  have c44595 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44596 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44597 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_3
  simp only [← c44595, ← c44596, ← c44597] at e_712_3
  have hr := e_712_3
  linear_combination hr

theorem publicBatchWrapper86_f10491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 19) = a (.wire 49 47) * a (.virt 9457) := by
  have c44598 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44599 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44600 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_4
  simp only [← c44598, ← c44599, ← c44600] at e_712_4
  have hr := e_712_4
  linear_combination hr

theorem publicBatchWrapper86_f10492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 23) = a (.wire 49 47) * a (.virt 9458) := by
  have c44601 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44602 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44603 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_5
  simp only [← c44601, ← c44602, ← c44603] at e_712_5
  have hr := e_712_5
  linear_combination hr

theorem publicBatchWrapper86_f10493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 27) = a (.wire 49 47) * a (.virt 9459) := by
  have c44604 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44605 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44606 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_6
  simp only [← c44604, ← c44605, ← c44606] at e_712_6
  have hr := e_712_6
  linear_combination hr

theorem publicBatchWrapper86_f10494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 31) = a (.wire 49 47) * a (.virt 9460) := by
  have c44607 := (publicBatchWrapper86_copies1393 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44608 := (publicBatchWrapper86_copies1394 a h).1
  have c44609 := (publicBatchWrapper86_copies1394 a h).2.1
  have e_712_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_7
  simp only [← c44607, ← c44608, ← c44609] at e_712_7
  have hr := e_712_7
  linear_combination hr

theorem publicBatchWrapper86_f10495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 35) = a (.wire 49 47) * a (.virt 9461) := by
  have c44610 := (publicBatchWrapper86_copies1394 a h).2.2.1
  have c44611 := (publicBatchWrapper86_copies1394 a h).2.2.2.1
  have c44612 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.1
  have e_712_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_8
  simp only [← c44610, ← c44611, ← c44612] at e_712_8
  have hr := e_712_8
  linear_combination hr

theorem publicBatchWrapper86_f10496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 39) = a (.wire 49 47) * a (.virt 9462) := by
  have c44613 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.1
  have c44614 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.1
  have c44615 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.1
  have e_712_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_9
  simp only [← c44613, ← c44614, ← c44615] at e_712_9
  have hr := e_712_9
  linear_combination hr

theorem publicBatchWrapper86_f10497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 43) = a (.wire 49 47) * a (.virt 9463) := by
  have c44616 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.1
  have c44617 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.1
  have c44618 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_712_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_10
  simp only [← c44616, ← c44617, ← c44618] at e_712_10
  have hr := e_712_10
  linear_combination hr

theorem publicBatchWrapper86_f10498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 47) = a (.wire 49 47) * a (.virt 9464) := by
  have c44619 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44620 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44621 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_11
  simp only [← c44619, ← c44620, ← c44621] at e_712_11
  have hr := e_712_11
  linear_combination hr

theorem publicBatchWrapper86_f10499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 51) = a (.wire 49 47) * a (.virt 9465) := by
  have c44622 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44623 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44624 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_12
  simp only [← c44622, ← c44623, ← c44624] at e_712_12
  have hr := e_712_12
  linear_combination hr

theorem publicBatchWrapper86_f10500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 55) = a (.wire 49 47) * a (.virt 9466) := by
  have c44625 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44626 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44627 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_13
  simp only [← c44625, ← c44626, ← c44627] at e_712_13
  have hr := e_712_13
  linear_combination hr

theorem publicBatchWrapper86_f10501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 59) = a (.wire 49 47) * a (.virt 9467) := by
  have c44628 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44629 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44630 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_14
  simp only [← c44628, ← c44629, ← c44630] at e_712_14
  have hr := e_712_14
  linear_combination hr

theorem publicBatchWrapper86_f10502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 63) = a (.wire 49 47) * a (.virt 9468) := by
  have c44631 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44632 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44633 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_15
  simp only [← c44631, ← c44632, ← c44633] at e_712_15
  have hr := e_712_15
  linear_combination hr

theorem publicBatchWrapper86_f10503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 67) = a (.wire 49 47) * a (.virt 9469) := by
  have c44634 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44635 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44636 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_712_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_16
  simp only [← c44634, ← c44635, ← c44636] at e_712_16
  have hr := e_712_16
  linear_combination hr

theorem publicBatchWrapper86_f10504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 71) = a (.wire 49 47) * a (.virt 9470) := by
  have c44637 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44638 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44639 := (publicBatchWrapper86_copies1394 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_712_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_17
  simp only [← c44637, ← c44638, ← c44639] at e_712_17
  have hr := e_712_17
  linear_combination hr

theorem publicBatchWrapper86_f10505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 75) = a (.wire 49 47) * a (.virt 9471) := by
  have c44640 := (publicBatchWrapper86_copies1395 a h).1
  have c44641 := (publicBatchWrapper86_copies1395 a h).2.1
  have c44642 := (publicBatchWrapper86_copies1395 a h).2.2.1
  have e_712_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_18
  simp only [← c44640, ← c44641, ← c44642] at e_712_18
  have hr := e_712_18
  linear_combination hr

theorem publicBatchWrapper86_f10506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 712 79) = a (.wire 49 47) * a (.virt 9472) := by
  have c44643 := (publicBatchWrapper86_copies1395 a h).2.2.2.1
  have c44644 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.1
  have c44645 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.1
  have e_712_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row712 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_712_19
  simp only [← c44643, ← c44644, ← c44645] at e_712_19
  have hr := e_712_19
  linear_combination hr

theorem publicBatchWrapper86_f10507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 3) = a (.wire 49 47) * a (.virt 9473) := by
  have c44646 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.1
  have c44647 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.1
  have c44648 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.1
  have e_713_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_0
  simp only [← c44646, ← c44647, ← c44648] at e_713_0
  have hr := e_713_0
  linear_combination hr

theorem publicBatchWrapper86_f10508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 7) = a (.wire 49 47) * a (.virt 9474) := by
  have c44649 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.1
  have c44650 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44651 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_1
  simp only [← c44649, ← c44650, ← c44651] at e_713_1
  have hr := e_713_1
  linear_combination hr

theorem publicBatchWrapper86_f10509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 11) = a (.wire 49 47) * a (.virt 9475) := by
  have c44652 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44653 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44654 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_2
  simp only [← c44652, ← c44653, ← c44654] at e_713_2
  have hr := e_713_2
  linear_combination hr

theorem publicBatchWrapper86_f10510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 15) = a (.wire 49 47) * a (.virt 9476) := by
  have c44655 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44656 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44657 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_3
  simp only [← c44655, ← c44656, ← c44657] at e_713_3
  have hr := e_713_3
  linear_combination hr

theorem publicBatchWrapper86_f10511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 19) = a (.wire 49 47) * a (.virt 9477) := by
  have c44658 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44659 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44660 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_4
  simp only [← c44658, ← c44659, ← c44660] at e_713_4
  have hr := e_713_4
  linear_combination hr

theorem publicBatchWrapper86_f10512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 23) = a (.wire 49 47) * a (.virt 9478) := by
  have c44661 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44662 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44663 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_5
  simp only [← c44661, ← c44662, ← c44663] at e_713_5
  have hr := e_713_5
  linear_combination hr

theorem publicBatchWrapper86_f10513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 27) = a (.wire 49 47) * a (.virt 9479) := by
  have c44664 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44665 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44666 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_6
  simp only [← c44664, ← c44665, ← c44666] at e_713_6
  have hr := e_713_6
  linear_combination hr

theorem publicBatchWrapper86_f10514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 31) = a (.wire 49 47) * a (.virt 9480) := by
  have c44667 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44668 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44669 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_7
  simp only [← c44667, ← c44668, ← c44669] at e_713_7
  have hr := e_713_7
  linear_combination hr

theorem publicBatchWrapper86_f10515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 35) = a (.wire 49 47) * a (.virt 9481) := by
  have c44670 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44671 := (publicBatchWrapper86_copies1395 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44672 := (publicBatchWrapper86_copies1396 a h).1
  have e_713_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_8
  simp only [← c44670, ← c44671, ← c44672] at e_713_8
  have hr := e_713_8
  linear_combination hr

theorem publicBatchWrapper86_f10516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 39) = a (.wire 49 47) * a (.virt 9482) := by
  have c44673 := (publicBatchWrapper86_copies1396 a h).2.1
  have c44674 := (publicBatchWrapper86_copies1396 a h).2.2.1
  have c44675 := (publicBatchWrapper86_copies1396 a h).2.2.2.1
  have e_713_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_9
  simp only [← c44673, ← c44674, ← c44675] at e_713_9
  have hr := e_713_9
  linear_combination hr

theorem publicBatchWrapper86_f10517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 43) = a (.wire 49 47) * a (.virt 9483) := by
  have c44676 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.1
  have c44677 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.1
  have c44678 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.1
  have e_713_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_10
  simp only [← c44676, ← c44677, ← c44678] at e_713_10
  have hr := e_713_10
  linear_combination hr

theorem publicBatchWrapper86_f10518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 47) = a (.wire 49 47) * a (.virt 9484) := by
  have c44679 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.1
  have c44680 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.1
  have c44681 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.1
  have e_713_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_11
  simp only [← c44679, ← c44680, ← c44681] at e_713_11
  have hr := e_713_11
  linear_combination hr

theorem publicBatchWrapper86_f10519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 51) = a (.wire 49 47) * a (.virt 9485) := by
  have c44682 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44683 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44684 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_12
  simp only [← c44682, ← c44683, ← c44684] at e_713_12
  have hr := e_713_12
  linear_combination hr

theorem publicBatchWrapper86_f10520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 55) = a (.wire 49 47) * a (.virt 9486) := by
  have c44685 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44686 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44687 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_13
  simp only [← c44685, ← c44686, ← c44687] at e_713_13
  have hr := e_713_13
  linear_combination hr

theorem publicBatchWrapper86_f10521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 59) = a (.wire 49 47) * a (.virt 9487) := by
  have c44688 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44689 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44690 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_14
  simp only [← c44688, ← c44689, ← c44690] at e_713_14
  have hr := e_713_14
  linear_combination hr

theorem publicBatchWrapper86_f10522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 63) = a (.wire 49 47) * a (.virt 9488) := by
  have c44691 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44692 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44693 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_15
  simp only [← c44691, ← c44692, ← c44693] at e_713_15
  have hr := e_713_15
  linear_combination hr

theorem publicBatchWrapper86_f10523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 67) = a (.wire 49 47) * a (.virt 9489) := by
  have c44694 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44695 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44696 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_16
  simp only [← c44694, ← c44695, ← c44696] at e_713_16
  have hr := e_713_16
  linear_combination hr

theorem publicBatchWrapper86_f10524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 71) = a (.wire 49 47) * a (.virt 9490) := by
  have c44697 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44698 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44699 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_17
  simp only [← c44697, ← c44698, ← c44699] at e_713_17
  have hr := e_713_17
  linear_combination hr

theorem publicBatchWrapper86_f10525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 75) = a (.wire 49 47) * a (.virt 9491) := by
  have c44700 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44701 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44702 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_713_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_18
  simp only [← c44700, ← c44701, ← c44702] at e_713_18
  have hr := e_713_18
  linear_combination hr

theorem publicBatchWrapper86_f10526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 713 79) = a (.wire 49 47) * a (.virt 9492) := by
  have c44703 := (publicBatchWrapper86_copies1396 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44704 := (publicBatchWrapper86_copies1397 a h).1
  have c44705 := (publicBatchWrapper86_copies1397 a h).2.1
  have e_713_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row713 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_713_19
  simp only [← c44703, ← c44704, ← c44705] at e_713_19
  have hr := e_713_19
  linear_combination hr

theorem publicBatchWrapper86_f10527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 3) = a (.wire 49 47) * a (.virt 9493) := by
  have c44706 := (publicBatchWrapper86_copies1397 a h).2.2.1
  have c44707 := (publicBatchWrapper86_copies1397 a h).2.2.2.1
  have c44708 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.1
  have e_714_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_0
  simp only [← c44706, ← c44707, ← c44708] at e_714_0
  have hr := e_714_0
  linear_combination hr

theorem publicBatchWrapper86_f10528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 7) = a (.wire 49 47) * a (.virt 9494) := by
  have c44709 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.1
  have c44710 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.1
  have c44711 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.1
  have e_714_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_1
  simp only [← c44709, ← c44710, ← c44711] at e_714_1
  have hr := e_714_1
  linear_combination hr

theorem publicBatchWrapper86_f10529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 11) = a (.wire 49 47) * a (.virt 9495) := by
  have c44712 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.1
  have c44713 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.1
  have c44714 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_714_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_2
  simp only [← c44712, ← c44713, ← c44714] at e_714_2
  have hr := e_714_2
  linear_combination hr

theorem publicBatchWrapper86_f10530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 15) = a (.wire 49 47) * a (.virt 9496) := by
  have c44715 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44716 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44717 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_3
  simp only [← c44715, ← c44716, ← c44717] at e_714_3
  have hr := e_714_3
  linear_combination hr

theorem publicBatchWrapper86_f10531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 19) = a (.wire 49 47) * a (.virt 9497) := by
  have c44718 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44719 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44720 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_4
  simp only [← c44718, ← c44719, ← c44720] at e_714_4
  have hr := e_714_4
  linear_combination hr

theorem publicBatchWrapper86_f10532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 23) = a (.wire 49 47) * a (.virt 9498) := by
  have c44721 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44722 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44723 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_5
  simp only [← c44721, ← c44722, ← c44723] at e_714_5
  have hr := e_714_5
  linear_combination hr

theorem publicBatchWrapper86_f10533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 27) = a (.wire 49 47) * a (.virt 9499) := by
  have c44724 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44725 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44726 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_6
  simp only [← c44724, ← c44725, ← c44726] at e_714_6
  have hr := e_714_6
  linear_combination hr

theorem publicBatchWrapper86_f10534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 31) = a (.wire 49 47) * a (.virt 9500) := by
  have c44727 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44728 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44729 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_7
  simp only [← c44727, ← c44728, ← c44729] at e_714_7
  have hr := e_714_7
  linear_combination hr

theorem publicBatchWrapper86_f10535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 35) = a (.wire 49 47) * a (.virt 9501) := by
  have c44730 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44731 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44732 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_8
  simp only [← c44730, ← c44731, ← c44732] at e_714_8
  have hr := e_714_8
  linear_combination hr

theorem publicBatchWrapper86_f10536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 39) = a (.wire 49 47) * a (.virt 9502) := by
  have c44733 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44734 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44735 := (publicBatchWrapper86_copies1397 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_714_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_9
  simp only [← c44733, ← c44734, ← c44735] at e_714_9
  have hr := e_714_9
  linear_combination hr

theorem publicBatchWrapper86_f10537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 43) = a (.wire 49 47) * a (.virt 9503) := by
  have c44736 := (publicBatchWrapper86_copies1398 a h).1
  have c44737 := (publicBatchWrapper86_copies1398 a h).2.1
  have c44738 := (publicBatchWrapper86_copies1398 a h).2.2.1
  have e_714_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_10
  simp only [← c44736, ← c44737, ← c44738] at e_714_10
  have hr := e_714_10
  linear_combination hr

theorem publicBatchWrapper86_f10538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 47) = a (.wire 49 47) * a (.virt 9504) := by
  have c44739 := (publicBatchWrapper86_copies1398 a h).2.2.2.1
  have c44740 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.1
  have c44741 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.1
  have e_714_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_11
  simp only [← c44739, ← c44740, ← c44741] at e_714_11
  have hr := e_714_11
  linear_combination hr

theorem publicBatchWrapper86_f10539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 51) = a (.wire 49 47) * a (.virt 9505) := by
  have c44742 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.1
  have c44743 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.1
  have c44744 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.1
  have e_714_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_12
  simp only [← c44742, ← c44743, ← c44744] at e_714_12
  have hr := e_714_12
  linear_combination hr

theorem publicBatchWrapper86_f10540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 55) = a (.wire 49 47) * a (.virt 9506) := by
  have c44745 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.1
  have c44746 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44747 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_13
  simp only [← c44745, ← c44746, ← c44747] at e_714_13
  have hr := e_714_13
  linear_combination hr

theorem publicBatchWrapper86_f10541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 59) = a (.wire 49 47) * a (.virt 9507) := by
  have c44748 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44749 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44750 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_14
  simp only [← c44748, ← c44749, ← c44750] at e_714_14
  have hr := e_714_14
  linear_combination hr

theorem publicBatchWrapper86_f10542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 63) = a (.wire 49 47) * a (.virt 9508) := by
  have c44751 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44752 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44753 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_15
  simp only [← c44751, ← c44752, ← c44753] at e_714_15
  have hr := e_714_15
  linear_combination hr

theorem publicBatchWrapper86_f10543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 67) = a (.wire 49 47) * a (.virt 9509) := by
  have c44754 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44755 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44756 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_16
  simp only [← c44754, ← c44755, ← c44756] at e_714_16
  have hr := e_714_16
  linear_combination hr

theorem publicBatchWrapper86_f10544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 71) = a (.wire 49 47) * a (.virt 9510) := by
  have c44757 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44758 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44759 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_17
  simp only [← c44757, ← c44758, ← c44759] at e_714_17
  have hr := e_714_17
  linear_combination hr

theorem publicBatchWrapper86_f10545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 75) = a (.wire 49 47) * a (.virt 9511) := by
  have c44760 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44761 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44762 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_18
  simp only [← c44760, ← c44761, ← c44762] at e_714_18
  have hr := e_714_18
  linear_combination hr

theorem publicBatchWrapper86_f10546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 714 79) = a (.wire 49 47) * a (.virt 9512) := by
  have c44763 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44764 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44765 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_714_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row714 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_714_19
  simp only [← c44763, ← c44764, ← c44765] at e_714_19
  have hr := e_714_19
  linear_combination hr

theorem publicBatchWrapper86_f10547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 3) = a (.wire 49 47) * a (.virt 9513) := by
  have c44766 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44767 := (publicBatchWrapper86_copies1398 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44768 := (publicBatchWrapper86_copies1399 a h).1
  have e_715_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_0
  simp only [← c44766, ← c44767, ← c44768] at e_715_0
  have hr := e_715_0
  linear_combination hr

theorem publicBatchWrapper86_f10548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 7) = a (.wire 49 47) * a (.virt 9514) := by
  have c44769 := (publicBatchWrapper86_copies1399 a h).2.1
  have c44770 := (publicBatchWrapper86_copies1399 a h).2.2.1
  have c44771 := (publicBatchWrapper86_copies1399 a h).2.2.2.1
  have e_715_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_1
  simp only [← c44769, ← c44770, ← c44771] at e_715_1
  have hr := e_715_1
  linear_combination hr

theorem publicBatchWrapper86_f10549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 11) = a (.wire 49 47) * a (.virt 9515) := by
  have c44772 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.1
  have c44773 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.1
  have c44774 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.1
  have e_715_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_2
  simp only [← c44772, ← c44773, ← c44774] at e_715_2
  have hr := e_715_2
  linear_combination hr

theorem publicBatchWrapper86_f10550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 15) = a (.wire 49 47) * a (.virt 9516) := by
  have c44775 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.1
  have c44776 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.1
  have c44777 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.1
  have e_715_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_3
  simp only [← c44775, ← c44776, ← c44777] at e_715_3
  have hr := e_715_3
  linear_combination hr

theorem publicBatchWrapper86_f10551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 19) = a (.wire 49 47) * a (.virt 9517) := by
  have c44778 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44779 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44780 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_4
  simp only [← c44778, ← c44779, ← c44780] at e_715_4
  have hr := e_715_4
  linear_combination hr

theorem publicBatchWrapper86_f10552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 23) = a (.wire 49 47) * a (.virt 9518) := by
  have c44781 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44782 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44783 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_5
  simp only [← c44781, ← c44782, ← c44783] at e_715_5
  have hr := e_715_5
  linear_combination hr

theorem publicBatchWrapper86_f10553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 27) = a (.wire 49 47) * a (.virt 9519) := by
  have c44784 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44785 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44786 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_6
  simp only [← c44784, ← c44785, ← c44786] at e_715_6
  have hr := e_715_6
  linear_combination hr

theorem publicBatchWrapper86_f10554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 31) = a (.wire 49 47) * a (.virt 9520) := by
  have c44787 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44788 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44789 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_7
  simp only [← c44787, ← c44788, ← c44789] at e_715_7
  have hr := e_715_7
  linear_combination hr

theorem publicBatchWrapper86_f10555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 35) = a (.wire 49 47) * a (.virt 9521) := by
  have c44790 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44791 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44792 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_8
  simp only [← c44790, ← c44791, ← c44792] at e_715_8
  have hr := e_715_8
  linear_combination hr

theorem publicBatchWrapper86_f10556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 39) = a (.wire 49 47) * a (.virt 9522) := by
  have c44793 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44794 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44795 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_9
  simp only [← c44793, ← c44794, ← c44795] at e_715_9
  have hr := e_715_9
  linear_combination hr

theorem publicBatchWrapper86_f10557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 43) = a (.wire 49 47) * a (.virt 9523) := by
  have c44796 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44797 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44798 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_10
  simp only [← c44796, ← c44797, ← c44798] at e_715_10
  have hr := e_715_10
  linear_combination hr

theorem publicBatchWrapper86_f10558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 47) = a (.wire 49 47) * a (.virt 9524) := by
  have c44799 := (publicBatchWrapper86_copies1399 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44800 := (publicBatchWrapper86_copies1400 a h).1
  have c44801 := (publicBatchWrapper86_copies1400 a h).2.1
  have e_715_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_11
  simp only [← c44799, ← c44800, ← c44801] at e_715_11
  have hr := e_715_11
  linear_combination hr

theorem publicBatchWrapper86_f10559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 51) = a (.wire 49 47) * a (.virt 9525) := by
  have c44802 := (publicBatchWrapper86_copies1400 a h).2.2.1
  have c44803 := (publicBatchWrapper86_copies1400 a h).2.2.2.1
  have c44804 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.1
  have e_715_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_12
  simp only [← c44802, ← c44803, ← c44804] at e_715_12
  have hr := e_715_12
  linear_combination hr

theorem publicBatchWrapper86_f10560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 55) = a (.wire 49 47) * a (.virt 9526) := by
  have c44805 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.1
  have c44806 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.1
  have c44807 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.1
  have e_715_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_13
  simp only [← c44805, ← c44806, ← c44807] at e_715_13
  have hr := e_715_13
  linear_combination hr

theorem publicBatchWrapper86_f10561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 59) = a (.wire 49 47) * a (.virt 9527) := by
  have c44808 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.1
  have c44809 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.1
  have c44810 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_715_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_14
  simp only [← c44808, ← c44809, ← c44810] at e_715_14
  have hr := e_715_14
  linear_combination hr

theorem publicBatchWrapper86_f10562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 63) = a (.wire 49 47) * a (.virt 9528) := by
  have c44811 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44812 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44813 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_15
  simp only [← c44811, ← c44812, ← c44813] at e_715_15
  have hr := e_715_15
  linear_combination hr

theorem publicBatchWrapper86_f10563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 67) = a (.wire 49 47) * a (.virt 9529) := by
  have c44814 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44815 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44816 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_16
  simp only [← c44814, ← c44815, ← c44816] at e_715_16
  have hr := e_715_16
  linear_combination hr

theorem publicBatchWrapper86_f10564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 71) = a (.wire 49 47) * a (.virt 9530) := by
  have c44817 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44818 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44819 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_17
  simp only [← c44817, ← c44818, ← c44819] at e_715_17
  have hr := e_715_17
  linear_combination hr

theorem publicBatchWrapper86_f10565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 75) = a (.wire 49 47) * a (.virt 9531) := by
  have c44820 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44821 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44822 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_18
  simp only [← c44820, ← c44821, ← c44822] at e_715_18
  have hr := e_715_18
  linear_combination hr

theorem publicBatchWrapper86_f10566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 715 79) = a (.wire 49 47) * a (.virt 9532) := by
  have c44823 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44824 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44825 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_715_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row715 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_715_19
  simp only [← c44823, ← c44824, ← c44825] at e_715_19
  have hr := e_715_19
  linear_combination hr

theorem publicBatchWrapper86_f10567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 3) = a (.wire 49 47) * a (.virt 9533) := by
  have c44826 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44827 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44828 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_0
  simp only [← c44826, ← c44827, ← c44828] at e_716_0
  have hr := e_716_0
  linear_combination hr

theorem publicBatchWrapper86_f10568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 7) = a (.wire 49 47) * a (.virt 9534) := by
  have c44829 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44830 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44831 := (publicBatchWrapper86_copies1400 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_716_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_1
  simp only [← c44829, ← c44830, ← c44831] at e_716_1
  have hr := e_716_1
  linear_combination hr

theorem publicBatchWrapper86_f10569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 11) = a (.wire 49 47) * a (.virt 9535) := by
  have c44832 := (publicBatchWrapper86_copies1401 a h).1
  have c44833 := (publicBatchWrapper86_copies1401 a h).2.1
  have c44834 := (publicBatchWrapper86_copies1401 a h).2.2.1
  have e_716_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_2
  simp only [← c44832, ← c44833, ← c44834] at e_716_2
  have hr := e_716_2
  linear_combination hr

theorem publicBatchWrapper86_f10570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 15) = a (.wire 49 47) * a (.virt 9536) := by
  have c44835 := (publicBatchWrapper86_copies1401 a h).2.2.2.1
  have c44836 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.1
  have c44837 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.1
  have e_716_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_3
  simp only [← c44835, ← c44836, ← c44837] at e_716_3
  have hr := e_716_3
  linear_combination hr

theorem publicBatchWrapper86_f10571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 19) = a (.wire 49 47) * a (.virt 9537) := by
  have c44838 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.1
  have c44839 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.1
  have c44840 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.1
  have e_716_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_4
  simp only [← c44838, ← c44839, ← c44840] at e_716_4
  have hr := e_716_4
  linear_combination hr

theorem publicBatchWrapper86_f10572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 23) = a (.wire 49 47) * a (.virt 9538) := by
  have c44841 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.1
  have c44842 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44843 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_5
  simp only [← c44841, ← c44842, ← c44843] at e_716_5
  have hr := e_716_5
  linear_combination hr

theorem publicBatchWrapper86_f10573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 27) = a (.wire 49 47) * a (.virt 9539) := by
  have c44844 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44845 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44846 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_6
  simp only [← c44844, ← c44845, ← c44846] at e_716_6
  have hr := e_716_6
  linear_combination hr

theorem publicBatchWrapper86_f10574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 31) = a (.wire 49 47) * a (.virt 9540) := by
  have c44847 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44848 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44849 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_7
  simp only [← c44847, ← c44848, ← c44849] at e_716_7
  have hr := e_716_7
  linear_combination hr

theorem publicBatchWrapper86_f10575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 35) = a (.wire 49 47) * a (.virt 9541) := by
  have c44850 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44851 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44852 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_8
  simp only [← c44850, ← c44851, ← c44852] at e_716_8
  have hr := e_716_8
  linear_combination hr

theorem publicBatchWrapper86_f10576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 39) = a (.wire 49 47) * a (.virt 9542) := by
  have c44853 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44854 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44855 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_9
  simp only [← c44853, ← c44854, ← c44855] at e_716_9
  have hr := e_716_9
  linear_combination hr

theorem publicBatchWrapper86_f10577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 43) = a (.wire 49 47) * a (.virt 9543) := by
  have c44856 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44857 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44858 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_10
  simp only [← c44856, ← c44857, ← c44858] at e_716_10
  have hr := e_716_10
  linear_combination hr

theorem publicBatchWrapper86_f10578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 47) = a (.wire 49 47) * a (.virt 9544) := by
  have c44859 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44860 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44861 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_11
  simp only [← c44859, ← c44860, ← c44861] at e_716_11
  have hr := e_716_11
  linear_combination hr

theorem publicBatchWrapper86_f10579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 51) = a (.wire 49 47) * a (.virt 9545) := by
  have c44862 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44863 := (publicBatchWrapper86_copies1401 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44864 := (publicBatchWrapper86_copies1402 a h).1
  have e_716_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_12
  simp only [← c44862, ← c44863, ← c44864] at e_716_12
  have hr := e_716_12
  linear_combination hr

theorem publicBatchWrapper86_f10580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 55) = a (.wire 49 47) * a (.virt 9546) := by
  have c44865 := (publicBatchWrapper86_copies1402 a h).2.1
  have c44866 := (publicBatchWrapper86_copies1402 a h).2.2.1
  have c44867 := (publicBatchWrapper86_copies1402 a h).2.2.2.1
  have e_716_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_13
  simp only [← c44865, ← c44866, ← c44867] at e_716_13
  have hr := e_716_13
  linear_combination hr

theorem publicBatchWrapper86_f10581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 59) = a (.wire 49 47) * a (.virt 9547) := by
  have c44868 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.1
  have c44869 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.1
  have c44870 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.1
  have e_716_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_14
  simp only [← c44868, ← c44869, ← c44870] at e_716_14
  have hr := e_716_14
  linear_combination hr

theorem publicBatchWrapper86_f10582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 63) = a (.wire 49 47) * a (.virt 9548) := by
  have c44871 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.1
  have c44872 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.1
  have c44873 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.1
  have e_716_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_15
  simp only [← c44871, ← c44872, ← c44873] at e_716_15
  have hr := e_716_15
  linear_combination hr

theorem publicBatchWrapper86_f10583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 67) = a (.wire 49 47) * a (.virt 9549) := by
  have c44874 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44875 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44876 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_16
  simp only [← c44874, ← c44875, ← c44876] at e_716_16
  have hr := e_716_16
  linear_combination hr

theorem publicBatchWrapper86_f10584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 71) = a (.wire 49 47) * a (.virt 9550) := by
  have c44877 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44878 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44879 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_17
  simp only [← c44877, ← c44878, ← c44879] at e_716_17
  have hr := e_716_17
  linear_combination hr

theorem publicBatchWrapper86_f10585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 75) = a (.wire 49 47) * a (.virt 9551) := by
  have c44880 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44881 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44882 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_18
  simp only [← c44880, ← c44881, ← c44882] at e_716_18
  have hr := e_716_18
  linear_combination hr

theorem publicBatchWrapper86_f10586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 716 79) = a (.wire 49 47) * a (.virt 9552) := by
  have c44883 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44884 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44885 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_716_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row716 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_716_19
  simp only [← c44883, ← c44884, ← c44885] at e_716_19
  have hr := e_716_19
  linear_combination hr

theorem publicBatchWrapper86_f10587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 3) = a (.wire 49 47) * a (.virt 9553) := by
  have c44886 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44887 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44888 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_0
  simp only [← c44886, ← c44887, ← c44888] at e_717_0
  have hr := e_717_0
  linear_combination hr

theorem publicBatchWrapper86_f10588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 7) = a (.wire 49 47) * a (.virt 9554) := by
  have c44889 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44890 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44891 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_1
  simp only [← c44889, ← c44890, ← c44891] at e_717_1
  have hr := e_717_1
  linear_combination hr

theorem publicBatchWrapper86_f10589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 11) = a (.wire 49 47) * a (.virt 9555) := by
  have c44892 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44893 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44894 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_2
  simp only [← c44892, ← c44893, ← c44894] at e_717_2
  have hr := e_717_2
  linear_combination hr

theorem publicBatchWrapper86_f10590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 15) = a (.wire 49 47) * a (.virt 9556) := by
  have c44895 := (publicBatchWrapper86_copies1402 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44896 := (publicBatchWrapper86_copies1403 a h).1
  have c44897 := (publicBatchWrapper86_copies1403 a h).2.1
  have e_717_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_3
  simp only [← c44895, ← c44896, ← c44897] at e_717_3
  have hr := e_717_3
  linear_combination hr

theorem publicBatchWrapper86_f10591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 19) = a (.wire 49 47) * a (.virt 9557) := by
  have c44898 := (publicBatchWrapper86_copies1403 a h).2.2.1
  have c44899 := (publicBatchWrapper86_copies1403 a h).2.2.2.1
  have c44900 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.1
  have e_717_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_4
  simp only [← c44898, ← c44899, ← c44900] at e_717_4
  have hr := e_717_4
  linear_combination hr

theorem publicBatchWrapper86_f10592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 23) = a (.wire 49 47) * a (.virt 9558) := by
  have c44901 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.1
  have c44902 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.1
  have c44903 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.1
  have e_717_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_5
  simp only [← c44901, ← c44902, ← c44903] at e_717_5
  have hr := e_717_5
  linear_combination hr

theorem publicBatchWrapper86_f10593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 27) = a (.wire 49 47) * a (.virt 9559) := by
  have c44904 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.1
  have c44905 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.1
  have c44906 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_717_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_6
  simp only [← c44904, ← c44905, ← c44906] at e_717_6
  have hr := e_717_6
  linear_combination hr

theorem publicBatchWrapper86_f10594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 31) = a (.wire 49 47) * a (.virt 9560) := by
  have c44907 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44908 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44909 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_7
  simp only [← c44907, ← c44908, ← c44909] at e_717_7
  have hr := e_717_7
  linear_combination hr

theorem publicBatchWrapper86_f10595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 35) = a (.wire 49 47) * a (.virt 9561) := by
  have c44910 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44911 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44912 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_8
  simp only [← c44910, ← c44911, ← c44912] at e_717_8
  have hr := e_717_8
  linear_combination hr

theorem publicBatchWrapper86_f10596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 39) = a (.wire 49 47) * a (.virt 9562) := by
  have c44913 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44914 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44915 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_9
  simp only [← c44913, ← c44914, ← c44915] at e_717_9
  have hr := e_717_9
  linear_combination hr

theorem publicBatchWrapper86_f10597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 43) = a (.wire 49 47) * a (.virt 9563) := by
  have c44916 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44917 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44918 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_10
  simp only [← c44916, ← c44917, ← c44918] at e_717_10
  have hr := e_717_10
  linear_combination hr

theorem publicBatchWrapper86_f10598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 47) = a (.wire 49 47) * a (.virt 9564) := by
  have c44919 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44920 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44921 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_11
  simp only [← c44919, ← c44920, ← c44921] at e_717_11
  have hr := e_717_11
  linear_combination hr

theorem publicBatchWrapper86_f10599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 51) = a (.wire 49 47) * a (.virt 9565) := by
  have c44922 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44923 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44924 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_12
  simp only [← c44922, ← c44923, ← c44924] at e_717_12
  have hr := e_717_12
  linear_combination hr

theorem publicBatchWrapper86_f10600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 55) = a (.wire 49 47) * a (.virt 9566) := by
  have c44925 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44926 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44927 := (publicBatchWrapper86_copies1403 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_717_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_13
  simp only [← c44925, ← c44926, ← c44927] at e_717_13
  have hr := e_717_13
  linear_combination hr

theorem publicBatchWrapper86_f10601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 59) = a (.wire 49 47) * a (.virt 9567) := by
  have c44928 := (publicBatchWrapper86_copies1404 a h).1
  have c44929 := (publicBatchWrapper86_copies1404 a h).2.1
  have c44930 := (publicBatchWrapper86_copies1404 a h).2.2.1
  have e_717_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_14
  simp only [← c44928, ← c44929, ← c44930] at e_717_14
  have hr := e_717_14
  linear_combination hr

theorem publicBatchWrapper86_f10602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 63) = a (.wire 49 47) * a (.virt 9568) := by
  have c44931 := (publicBatchWrapper86_copies1404 a h).2.2.2.1
  have c44932 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.1
  have c44933 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.1
  have e_717_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_15
  simp only [← c44931, ← c44932, ← c44933] at e_717_15
  have hr := e_717_15
  linear_combination hr

theorem publicBatchWrapper86_f10603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 67) = a (.wire 49 47) * a (.virt 9569) := by
  have c44934 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.1
  have c44935 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.1
  have c44936 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.1
  have e_717_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_16
  simp only [← c44934, ← c44935, ← c44936] at e_717_16
  have hr := e_717_16
  linear_combination hr

theorem publicBatchWrapper86_f10604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 71) = a (.wire 51 3) * a (.virt 9610) := by
  have c44937 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.1
  have c44938 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44939 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_17
  simp only [← c44937, ← c44938, ← c44939] at e_717_17
  have hr := e_717_17
  linear_combination hr

theorem publicBatchWrapper86_f10605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 75) = a (.wire 51 3) * a (.virt 9611) := by
  have c44940 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44941 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44942 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_18
  simp only [← c44940, ← c44941, ← c44942] at e_717_18
  have hr := e_717_18
  linear_combination hr

theorem publicBatchWrapper86_f10606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 717 79) = a (.wire 51 3) * a (.virt 9612) := by
  have c44943 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44944 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44945 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_717_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row717 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_717_19
  simp only [← c44943, ← c44944, ← c44945] at e_717_19
  have hr := e_717_19
  linear_combination hr

theorem publicBatchWrapper86_f10607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 3) = a (.wire 51 3) * a (.virt 9613) := by
  have c44946 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44947 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44948 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_0
  simp only [← c44946, ← c44947, ← c44948] at e_718_0
  have hr := e_718_0
  linear_combination hr

theorem publicBatchWrapper86_f10608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 7) = a (.wire 51 3) * a (.virt 9614) := by
  have c44949 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44950 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44951 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_1
  simp only [← c44949, ← c44950, ← c44951] at e_718_1
  have hr := e_718_1
  linear_combination hr

theorem publicBatchWrapper86_f10609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 11) = a (.wire 51 3) * a (.virt 9615) := by
  have c44952 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44953 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44954 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_2
  simp only [← c44952, ← c44953, ← c44954] at e_718_2
  have hr := e_718_2
  linear_combination hr

theorem publicBatchWrapper86_f10610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 15) = a (.wire 51 3) * a (.virt 9616) := by
  have c44955 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44956 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44957 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_3
  simp only [← c44955, ← c44956, ← c44957] at e_718_3
  have hr := e_718_3
  linear_combination hr

theorem publicBatchWrapper86_f10611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 19) = a (.wire 51 3) * a (.virt 9617) := by
  have c44958 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44959 := (publicBatchWrapper86_copies1404 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44960 := (publicBatchWrapper86_copies1405 a h).1
  have e_718_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_4
  simp only [← c44958, ← c44959, ← c44960] at e_718_4
  have hr := e_718_4
  linear_combination hr

theorem publicBatchWrapper86_f10612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 23) = a (.wire 51 3) * a (.virt 9618) := by
  have c44961 := (publicBatchWrapper86_copies1405 a h).2.1
  have c44962 := (publicBatchWrapper86_copies1405 a h).2.2.1
  have c44963 := (publicBatchWrapper86_copies1405 a h).2.2.2.1
  have e_718_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_5
  simp only [← c44961, ← c44962, ← c44963] at e_718_5
  have hr := e_718_5
  linear_combination hr

theorem publicBatchWrapper86_f10613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 27) = a (.wire 51 3) * a (.virt 9619) := by
  have c44964 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.1
  have c44965 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.1
  have c44966 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.1
  have e_718_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_6
  simp only [← c44964, ← c44965, ← c44966] at e_718_6
  have hr := e_718_6
  linear_combination hr

theorem publicBatchWrapper86_f10614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 31) = a (.wire 51 3) * a (.virt 9620) := by
  have c44967 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.1
  have c44968 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.1
  have c44969 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.1
  have e_718_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_7
  simp only [← c44967, ← c44968, ← c44969] at e_718_7
  have hr := e_718_7
  linear_combination hr

theorem publicBatchWrapper86_f10615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 35) = a (.wire 51 3) * a (.virt 9621) := by
  have c44970 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.1
  have c44971 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c44972 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_8
  simp only [← c44970, ← c44971, ← c44972] at e_718_8
  have hr := e_718_8
  linear_combination hr

theorem publicBatchWrapper86_f10616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 39) = a (.wire 51 3) * a (.virt 9622) := by
  have c44973 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44974 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44975 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_9
  simp only [← c44973, ← c44974, ← c44975] at e_718_9
  have hr := e_718_9
  linear_combination hr

theorem publicBatchWrapper86_f10617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 43) = a (.wire 51 3) * a (.virt 9623) := by
  have c44976 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44977 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44978 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_10
  simp only [← c44976, ← c44977, ← c44978] at e_718_10
  have hr := e_718_10
  linear_combination hr

theorem publicBatchWrapper86_f10618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 47) = a (.wire 51 3) * a (.virt 9624) := by
  have c44979 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44980 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44981 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_11
  simp only [← c44979, ← c44980, ← c44981] at e_718_11
  have hr := e_718_11
  linear_combination hr

theorem publicBatchWrapper86_f10619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 51) = a (.wire 51 3) * a (.virt 9625) := by
  have c44982 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44983 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44984 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_12
  simp only [← c44982, ← c44983, ← c44984] at e_718_12
  have hr := e_718_12
  linear_combination hr

theorem publicBatchWrapper86_f10620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 55) = a (.wire 51 3) * a (.virt 9626) := by
  have c44985 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44986 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44987 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_13
  simp only [← c44985, ← c44986, ← c44987] at e_718_13
  have hr := e_718_13
  linear_combination hr

theorem publicBatchWrapper86_f10621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 59) = a (.wire 51 3) * a (.virt 9627) := by
  have c44988 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44989 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c44990 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_14
  simp only [← c44988, ← c44989, ← c44990] at e_718_14
  have hr := e_718_14
  linear_combination hr

theorem publicBatchWrapper86_f10622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 63) = a (.wire 51 3) * a (.virt 9628) := by
  have c44991 := (publicBatchWrapper86_copies1405 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c44992 := (publicBatchWrapper86_copies1406 a h).1
  have c44993 := (publicBatchWrapper86_copies1406 a h).2.1
  have e_718_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_15
  simp only [← c44991, ← c44992, ← c44993] at e_718_15
  have hr := e_718_15
  linear_combination hr

theorem publicBatchWrapper86_f10623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 67) = a (.wire 51 3) * a (.virt 9629) := by
  have c44994 := (publicBatchWrapper86_copies1406 a h).2.2.1
  have c44995 := (publicBatchWrapper86_copies1406 a h).2.2.2.1
  have c44996 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.1
  have e_718_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_16
  simp only [← c44994, ← c44995, ← c44996] at e_718_16
  have hr := e_718_16
  linear_combination hr

theorem publicBatchWrapper86_f10624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 71) = a (.wire 51 3) * a (.virt 9630) := by
  have c44997 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.1
  have c44998 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.1
  have c44999 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.1
  have e_718_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_17
  simp only [← c44997, ← c44998, ← c44999] at e_718_17
  have hr := e_718_17
  linear_combination hr

theorem publicBatchWrapper86_f10625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 75) = a (.wire 51 3) * a (.virt 9631) := by
  have c45000 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.1
  have c45001 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.1
  have c45002 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_718_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_18
  simp only [← c45000, ← c45001, ← c45002] at e_718_18
  have hr := e_718_18
  linear_combination hr

theorem publicBatchWrapper86_f10626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 718 79) = a (.wire 51 3) * a (.virt 9632) := by
  have c45003 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45004 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45005 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_718_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row718 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_718_19
  simp only [← c45003, ← c45004, ← c45005] at e_718_19
  have hr := e_718_19
  linear_combination hr

theorem publicBatchWrapper86_f10627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 3) = a (.wire 51 3) * a (.virt 9633) := by
  have c45006 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45007 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45008 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_0
  simp only [← c45006, ← c45007, ← c45008] at e_719_0
  have hr := e_719_0
  linear_combination hr

theorem publicBatchWrapper86_f10628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 7) = a (.wire 51 3) * a (.virt 9634) := by
  have c45009 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45010 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45011 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_1
  simp only [← c45009, ← c45010, ← c45011] at e_719_1
  have hr := e_719_1
  linear_combination hr

theorem publicBatchWrapper86_f10629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 11) = a (.wire 51 3) * a (.virt 9635) := by
  have c45012 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45013 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45014 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_2
  simp only [← c45012, ← c45013, ← c45014] at e_719_2
  have hr := e_719_2
  linear_combination hr

theorem publicBatchWrapper86_f10630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 15) = a (.wire 51 3) * a (.virt 9636) := by
  have c45015 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45016 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45017 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_3
  simp only [← c45015, ← c45016, ← c45017] at e_719_3
  have hr := e_719_3
  linear_combination hr

theorem publicBatchWrapper86_f10631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 19) = a (.wire 51 3) * a (.virt 9637) := by
  have c45018 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45019 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45020 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_4
  simp only [← c45018, ← c45019, ← c45020] at e_719_4
  have hr := e_719_4
  linear_combination hr

theorem publicBatchWrapper86_f10632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 23) = a (.wire 51 3) * a (.virt 9638) := by
  have c45021 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45022 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45023 := (publicBatchWrapper86_copies1406 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_719_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_5
  simp only [← c45021, ← c45022, ← c45023] at e_719_5
  have hr := e_719_5
  linear_combination hr

theorem publicBatchWrapper86_f10633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 27) = a (.wire 51 3) * a (.virt 9639) := by
  have c45024 := (publicBatchWrapper86_copies1407 a h).1
  have c45025 := (publicBatchWrapper86_copies1407 a h).2.1
  have c45026 := (publicBatchWrapper86_copies1407 a h).2.2.1
  have e_719_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_6
  simp only [← c45024, ← c45025, ← c45026] at e_719_6
  have hr := e_719_6
  linear_combination hr

theorem publicBatchWrapper86_f10634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 31) = a (.wire 51 3) * a (.virt 9640) := by
  have c45027 := (publicBatchWrapper86_copies1407 a h).2.2.2.1
  have c45028 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.1
  have c45029 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.1
  have e_719_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_7
  simp only [← c45027, ← c45028, ← c45029] at e_719_7
  have hr := e_719_7
  linear_combination hr

theorem publicBatchWrapper86_f10635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 35) = a (.wire 51 3) * a (.virt 9641) := by
  have c45030 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.1
  have c45031 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.1
  have c45032 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.1
  have e_719_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_8
  simp only [← c45030, ← c45031, ← c45032] at e_719_8
  have hr := e_719_8
  linear_combination hr

theorem publicBatchWrapper86_f10636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 39) = a (.wire 51 3) * a (.virt 9642) := by
  have c45033 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.1
  have c45034 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45035 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_9
  simp only [← c45033, ← c45034, ← c45035] at e_719_9
  have hr := e_719_9
  linear_combination hr

theorem publicBatchWrapper86_f10637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 43) = a (.wire 51 3) * a (.virt 9643) := by
  have c45036 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45037 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45038 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_10
  simp only [← c45036, ← c45037, ← c45038] at e_719_10
  have hr := e_719_10
  linear_combination hr

theorem publicBatchWrapper86_f10638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 47) = a (.wire 51 3) * a (.virt 9644) := by
  have c45039 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45040 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45041 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_11
  simp only [← c45039, ← c45040, ← c45041] at e_719_11
  have hr := e_719_11
  linear_combination hr

theorem publicBatchWrapper86_f10639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 51) = a (.wire 51 3) * a (.virt 9645) := by
  have c45042 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45043 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45044 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_12
  simp only [← c45042, ← c45043, ← c45044] at e_719_12
  have hr := e_719_12
  linear_combination hr

theorem publicBatchWrapper86_f10640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 55) = a (.wire 51 3) * a (.virt 9646) := by
  have c45045 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45046 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45047 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_13
  simp only [← c45045, ← c45046, ← c45047] at e_719_13
  have hr := e_719_13
  linear_combination hr

theorem publicBatchWrapper86_f10641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 59) = a (.wire 51 3) * a (.virt 9647) := by
  have c45048 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45049 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45050 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_14
  simp only [← c45048, ← c45049, ← c45050] at e_719_14
  have hr := e_719_14
  linear_combination hr

theorem publicBatchWrapper86_f10642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 63) = a (.wire 51 3) * a (.virt 9648) := by
  have c45051 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45052 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45053 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_719_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_15
  simp only [← c45051, ← c45052, ← c45053] at e_719_15
  have hr := e_719_15
  linear_combination hr

theorem publicBatchWrapper86_f10643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 67) = a (.wire 51 3) * a (.virt 9649) := by
  have c45054 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45055 := (publicBatchWrapper86_copies1407 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45056 := (publicBatchWrapper86_copies1408 a h).1
  have e_719_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_16
  simp only [← c45054, ← c45055, ← c45056] at e_719_16
  have hr := e_719_16
  linear_combination hr

theorem publicBatchWrapper86_f10644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 71) = a (.wire 51 3) * a (.virt 9650) := by
  have c45057 := (publicBatchWrapper86_copies1408 a h).2.1
  have c45058 := (publicBatchWrapper86_copies1408 a h).2.2.1
  have c45059 := (publicBatchWrapper86_copies1408 a h).2.2.2.1
  have e_719_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_17
  simp only [← c45057, ← c45058, ← c45059] at e_719_17
  have hr := e_719_17
  linear_combination hr

theorem publicBatchWrapper86_f10645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 75) = a (.wire 51 3) * a (.virt 9651) := by
  have c45060 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.1
  have c45061 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.1
  have c45062 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.1
  have e_719_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_18
  simp only [← c45060, ← c45061, ← c45062] at e_719_18
  have hr := e_719_18
  linear_combination hr

theorem publicBatchWrapper86_f10646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 719 79) = a (.wire 51 3) * a (.virt 9652) := by
  have c45063 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.1
  have c45064 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.1
  have c45065 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.1
  have e_719_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row719 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_719_19
  simp only [← c45063, ← c45064, ← c45065] at e_719_19
  have hr := e_719_19
  linear_combination hr

theorem publicBatchWrapper86_f10647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 3) = a (.wire 51 3) * a (.virt 9653) := by
  have c45066 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45067 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45068 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_0
  simp only [← c45066, ← c45067, ← c45068] at e_720_0
  have hr := e_720_0
  linear_combination hr

theorem publicBatchWrapper86_f10648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 7) = a (.wire 51 3) * a (.virt 9654) := by
  have c45069 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45070 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45071 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_1
  simp only [← c45069, ← c45070, ← c45071] at e_720_1
  have hr := e_720_1
  linear_combination hr

theorem publicBatchWrapper86_f10649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 11) = a (.wire 51 3) * a (.virt 9655) := by
  have c45072 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45073 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45074 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_2
  simp only [← c45072, ← c45073, ← c45074] at e_720_2
  have hr := e_720_2
  linear_combination hr

theorem publicBatchWrapper86_f10650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 15) = a (.wire 51 3) * a (.virt 9656) := by
  have c45075 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45076 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45077 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_3
  simp only [← c45075, ← c45076, ← c45077] at e_720_3
  have hr := e_720_3
  linear_combination hr

theorem publicBatchWrapper86_f10651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 19) = a (.wire 51 3) * a (.virt 9657) := by
  have c45078 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45079 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45080 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_4
  simp only [← c45078, ← c45079, ← c45080] at e_720_4
  have hr := e_720_4
  linear_combination hr

theorem publicBatchWrapper86_f10652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 23) = a (.wire 51 3) * a (.virt 9658) := by
  have c45081 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45082 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45083 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_5
  simp only [← c45081, ← c45082, ← c45083] at e_720_5
  have hr := e_720_5
  linear_combination hr

theorem publicBatchWrapper86_f10653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 27) = a (.wire 51 3) * a (.virt 9659) := by
  have c45084 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45085 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45086 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_6
  simp only [← c45084, ← c45085, ← c45086] at e_720_6
  have hr := e_720_6
  linear_combination hr

theorem publicBatchWrapper86_f10654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 31) = a (.wire 51 3) * a (.virt 9660) := by
  have c45087 := (publicBatchWrapper86_copies1408 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45088 := (publicBatchWrapper86_copies1409 a h).1
  have c45089 := (publicBatchWrapper86_copies1409 a h).2.1
  have e_720_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_7
  simp only [← c45087, ← c45088, ← c45089] at e_720_7
  have hr := e_720_7
  linear_combination hr

theorem publicBatchWrapper86_f10655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 35) = a (.wire 51 3) * a (.virt 9661) := by
  have c45090 := (publicBatchWrapper86_copies1409 a h).2.2.1
  have c45091 := (publicBatchWrapper86_copies1409 a h).2.2.2.1
  have c45092 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.1
  have e_720_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_8
  simp only [← c45090, ← c45091, ← c45092] at e_720_8
  have hr := e_720_8
  linear_combination hr

theorem publicBatchWrapper86_f10656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 39) = a (.wire 51 3) * a (.virt 9662) := by
  have c45093 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.1
  have c45094 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.1
  have c45095 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.1
  have e_720_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_9
  simp only [← c45093, ← c45094, ← c45095] at e_720_9
  have hr := e_720_9
  linear_combination hr

theorem publicBatchWrapper86_f10657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 43) = a (.wire 51 3) * a (.virt 9663) := by
  have c45096 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.1
  have c45097 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.1
  have c45098 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_720_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_10
  simp only [← c45096, ← c45097, ← c45098] at e_720_10
  have hr := e_720_10
  linear_combination hr

theorem publicBatchWrapper86_f10658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 47) = a (.wire 51 3) * a (.virt 9664) := by
  have c45099 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45100 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45101 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_11
  simp only [← c45099, ← c45100, ← c45101] at e_720_11
  have hr := e_720_11
  linear_combination hr

theorem publicBatchWrapper86_f10659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 51) = a (.wire 51 3) * a (.virt 9665) := by
  have c45102 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45103 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45104 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_12
  simp only [← c45102, ← c45103, ← c45104] at e_720_12
  have hr := e_720_12
  linear_combination hr

theorem publicBatchWrapper86_f10660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 55) = a (.wire 51 3) * a (.virt 9666) := by
  have c45105 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45106 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45107 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_13
  simp only [← c45105, ← c45106, ← c45107] at e_720_13
  have hr := e_720_13
  linear_combination hr

theorem publicBatchWrapper86_f10661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 59) = a (.wire 51 3) * a (.virt 9667) := by
  have c45108 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45109 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45110 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_14
  simp only [← c45108, ← c45109, ← c45110] at e_720_14
  have hr := e_720_14
  linear_combination hr

theorem publicBatchWrapper86_f10662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 63) = a (.wire 51 3) * a (.virt 9668) := by
  have c45111 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45112 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45113 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_15
  simp only [← c45111, ← c45112, ← c45113] at e_720_15
  have hr := e_720_15
  linear_combination hr

theorem publicBatchWrapper86_f10663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 67) = a (.wire 51 3) * a (.virt 9669) := by
  have c45114 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45115 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45116 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_720_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_16
  simp only [← c45114, ← c45115, ← c45116] at e_720_16
  have hr := e_720_16
  linear_combination hr

theorem publicBatchWrapper86_f10664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 71) = a (.wire 51 3) * a (.virt 9670) := by
  have c45117 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45118 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45119 := (publicBatchWrapper86_copies1409 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_720_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_17
  simp only [← c45117, ← c45118, ← c45119] at e_720_17
  have hr := e_720_17
  linear_combination hr

theorem publicBatchWrapper86_f10665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 75) = a (.wire 51 3) * a (.virt 9671) := by
  have c45120 := (publicBatchWrapper86_copies1410 a h).1
  have c45121 := (publicBatchWrapper86_copies1410 a h).2.1
  have c45122 := (publicBatchWrapper86_copies1410 a h).2.2.1
  have e_720_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_18
  simp only [← c45120, ← c45121, ← c45122] at e_720_18
  have hr := e_720_18
  linear_combination hr

theorem publicBatchWrapper86_f10666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 720 79) = a (.wire 51 3) * a (.virt 9672) := by
  have c45123 := (publicBatchWrapper86_copies1410 a h).2.2.2.1
  have c45124 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.1
  have c45125 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.1
  have e_720_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row720 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_720_19
  simp only [← c45123, ← c45124, ← c45125] at e_720_19
  have hr := e_720_19
  linear_combination hr

theorem publicBatchWrapper86_f10667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 3) = a (.wire 51 3) * a (.virt 9673) := by
  have c45126 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.1
  have c45127 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.1
  have c45128 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.1
  have e_721_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_0
  simp only [← c45126, ← c45127, ← c45128] at e_721_0
  have hr := e_721_0
  linear_combination hr

theorem publicBatchWrapper86_f10668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 7) = a (.wire 51 3) * a (.virt 9674) := by
  have c45129 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.1
  have c45130 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45131 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_1
  simp only [← c45129, ← c45130, ← c45131] at e_721_1
  have hr := e_721_1
  linear_combination hr

theorem publicBatchWrapper86_f10669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 11) = a (.wire 51 3) * a (.virt 9675) := by
  have c45132 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45133 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45134 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_2
  simp only [← c45132, ← c45133, ← c45134] at e_721_2
  have hr := e_721_2
  linear_combination hr

theorem publicBatchWrapper86_f10670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 15) = a (.wire 51 3) * a (.virt 9676) := by
  have c45135 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45136 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45137 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_3
  simp only [← c45135, ← c45136, ← c45137] at e_721_3
  have hr := e_721_3
  linear_combination hr

theorem publicBatchWrapper86_f10671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 19) = a (.wire 51 3) * a (.virt 9677) := by
  have c45138 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45139 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45140 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_4
  simp only [← c45138, ← c45139, ← c45140] at e_721_4
  have hr := e_721_4
  linear_combination hr

theorem publicBatchWrapper86_f10672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 23) = a (.wire 51 3) * a (.virt 9678) := by
  have c45141 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45142 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45143 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_5
  simp only [← c45141, ← c45142, ← c45143] at e_721_5
  have hr := e_721_5
  linear_combination hr

theorem publicBatchWrapper86_f10673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 27) = a (.wire 51 3) * a (.virt 9679) := by
  have c45144 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45145 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45146 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_6
  simp only [← c45144, ← c45145, ← c45146] at e_721_6
  have hr := e_721_6
  linear_combination hr

theorem publicBatchWrapper86_f10674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 31) = a (.wire 51 3) * a (.virt 9680) := by
  have c45147 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45148 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45149 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_7
  simp only [← c45147, ← c45148, ← c45149] at e_721_7
  have hr := e_721_7
  linear_combination hr

theorem publicBatchWrapper86_f10675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 35) = a (.wire 51 3) * a (.virt 9681) := by
  have c45150 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45151 := (publicBatchWrapper86_copies1410 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45152 := (publicBatchWrapper86_copies1411 a h).1
  have e_721_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_8
  simp only [← c45150, ← c45151, ← c45152] at e_721_8
  have hr := e_721_8
  linear_combination hr

theorem publicBatchWrapper86_f10676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 39) = a (.wire 51 3) * a (.virt 9682) := by
  have c45153 := (publicBatchWrapper86_copies1411 a h).2.1
  have c45154 := (publicBatchWrapper86_copies1411 a h).2.2.1
  have c45155 := (publicBatchWrapper86_copies1411 a h).2.2.2.1
  have e_721_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_9
  simp only [← c45153, ← c45154, ← c45155] at e_721_9
  have hr := e_721_9
  linear_combination hr

theorem publicBatchWrapper86_f10677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 43) = a (.wire 51 3) * a (.virt 9683) := by
  have c45156 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.1
  have c45157 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.1
  have c45158 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.1
  have e_721_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_10
  simp only [← c45156, ← c45157, ← c45158] at e_721_10
  have hr := e_721_10
  linear_combination hr

theorem publicBatchWrapper86_f10678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 47) = a (.wire 51 3) * a (.virt 9684) := by
  have c45159 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.1
  have c45160 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.1
  have c45161 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.1
  have e_721_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_11
  simp only [← c45159, ← c45160, ← c45161] at e_721_11
  have hr := e_721_11
  linear_combination hr

theorem publicBatchWrapper86_f10679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 51) = a (.wire 51 3) * a (.virt 9685) := by
  have c45162 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45163 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45164 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_12
  simp only [← c45162, ← c45163, ← c45164] at e_721_12
  have hr := e_721_12
  linear_combination hr

theorem publicBatchWrapper86_f10680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 55) = a (.wire 51 3) * a (.virt 9686) := by
  have c45165 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45166 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45167 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_13
  simp only [← c45165, ← c45166, ← c45167] at e_721_13
  have hr := e_721_13
  linear_combination hr

theorem publicBatchWrapper86_f10681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 59) = a (.wire 51 3) * a (.virt 9687) := by
  have c45168 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45169 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45170 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_14
  simp only [← c45168, ← c45169, ← c45170] at e_721_14
  have hr := e_721_14
  linear_combination hr

theorem publicBatchWrapper86_f10682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 63) = a (.wire 51 3) * a (.virt 9688) := by
  have c45171 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45172 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45173 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_15
  simp only [← c45171, ← c45172, ← c45173] at e_721_15
  have hr := e_721_15
  linear_combination hr

theorem publicBatchWrapper86_f10683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 67) = a (.wire 51 3) * a (.virt 9689) := by
  have c45174 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45175 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45176 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_16
  simp only [← c45174, ← c45175, ← c45176] at e_721_16
  have hr := e_721_16
  linear_combination hr

theorem publicBatchWrapper86_f10684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 71) = a (.wire 51 3) * a (.virt 9690) := by
  have c45177 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45178 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45179 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_17
  simp only [← c45177, ← c45178, ← c45179] at e_721_17
  have hr := e_721_17
  linear_combination hr

theorem publicBatchWrapper86_f10685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 75) = a (.wire 51 3) * a (.virt 9691) := by
  have c45180 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45181 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45182 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_721_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_18
  simp only [← c45180, ← c45181, ← c45182] at e_721_18
  have hr := e_721_18
  linear_combination hr

theorem publicBatchWrapper86_f10686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 721 79) = a (.wire 51 3) * a (.virt 9692) := by
  have c45183 := (publicBatchWrapper86_copies1411 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45184 := (publicBatchWrapper86_copies1412 a h).1
  have c45185 := (publicBatchWrapper86_copies1412 a h).2.1
  have e_721_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row721 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_721_19
  simp only [← c45183, ← c45184, ← c45185] at e_721_19
  have hr := e_721_19
  linear_combination hr

theorem publicBatchWrapper86_f10687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 3) = a (.wire 51 3) * a (.virt 9693) := by
  have c45186 := (publicBatchWrapper86_copies1412 a h).2.2.1
  have c45187 := (publicBatchWrapper86_copies1412 a h).2.2.2.1
  have c45188 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.1
  have e_722_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_0
  simp only [← c45186, ← c45187, ← c45188] at e_722_0
  have hr := e_722_0
  linear_combination hr

theorem publicBatchWrapper86_f10688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 7) = a (.wire 51 3) * a (.virt 9694) := by
  have c45189 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.1
  have c45190 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.1
  have c45191 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.1
  have e_722_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_1
  simp only [← c45189, ← c45190, ← c45191] at e_722_1
  have hr := e_722_1
  linear_combination hr

theorem publicBatchWrapper86_f10689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 11) = a (.wire 51 3) * a (.virt 9695) := by
  have c45192 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.1
  have c45193 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.1
  have c45194 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_722_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_2
  simp only [← c45192, ← c45193, ← c45194] at e_722_2
  have hr := e_722_2
  linear_combination hr

theorem publicBatchWrapper86_f10690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 15) = a (.wire 51 3) * a (.virt 9696) := by
  have c45195 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45196 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45197 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_3
  simp only [← c45195, ← c45196, ← c45197] at e_722_3
  have hr := e_722_3
  linear_combination hr

theorem publicBatchWrapper86_f10691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 19) = a (.wire 51 3) * a (.virt 9697) := by
  have c45198 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45199 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45200 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_4
  simp only [← c45198, ← c45199, ← c45200] at e_722_4
  have hr := e_722_4
  linear_combination hr

theorem publicBatchWrapper86_f10692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 23) = a (.wire 51 3) * a (.virt 9698) := by
  have c45201 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45202 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45203 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_5
  simp only [← c45201, ← c45202, ← c45203] at e_722_5
  have hr := e_722_5
  linear_combination hr

theorem publicBatchWrapper86_f10693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 27) = a (.wire 51 3) * a (.virt 9699) := by
  have c45204 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45205 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45206 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_6
  simp only [← c45204, ← c45205, ← c45206] at e_722_6
  have hr := e_722_6
  linear_combination hr

theorem publicBatchWrapper86_f10694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 31) = a (.wire 51 3) * a (.virt 9700) := by
  have c45207 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45208 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45209 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_7
  simp only [← c45207, ← c45208, ← c45209] at e_722_7
  have hr := e_722_7
  linear_combination hr

theorem publicBatchWrapper86_f10695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 35) = a (.wire 51 3) * a (.virt 9701) := by
  have c45210 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45211 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45212 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_8
  simp only [← c45210, ← c45211, ← c45212] at e_722_8
  have hr := e_722_8
  linear_combination hr

theorem publicBatchWrapper86_f10696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 39) = a (.wire 51 3) * a (.virt 9702) := by
  have c45213 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45214 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45215 := (publicBatchWrapper86_copies1412 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_722_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_9
  simp only [← c45213, ← c45214, ← c45215] at e_722_9
  have hr := e_722_9
  linear_combination hr

theorem publicBatchWrapper86_f10697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 43) = a (.wire 51 3) * a (.virt 9703) := by
  have c45216 := (publicBatchWrapper86_copies1413 a h).1
  have c45217 := (publicBatchWrapper86_copies1413 a h).2.1
  have c45218 := (publicBatchWrapper86_copies1413 a h).2.2.1
  have e_722_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_10
  simp only [← c45216, ← c45217, ← c45218] at e_722_10
  have hr := e_722_10
  linear_combination hr

theorem publicBatchWrapper86_f10698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 47) = a (.wire 51 3) * a (.virt 9704) := by
  have c45219 := (publicBatchWrapper86_copies1413 a h).2.2.2.1
  have c45220 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.1
  have c45221 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.1
  have e_722_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_11
  simp only [← c45219, ← c45220, ← c45221] at e_722_11
  have hr := e_722_11
  linear_combination hr

theorem publicBatchWrapper86_f10699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 51) = a (.wire 51 3) * a (.virt 9705) := by
  have c45222 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.1
  have c45223 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.1
  have c45224 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.1
  have e_722_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_12
  simp only [← c45222, ← c45223, ← c45224] at e_722_12
  have hr := e_722_12
  linear_combination hr

theorem publicBatchWrapper86_f10700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 55) = a (.wire 51 3) * a (.virt 9706) := by
  have c45225 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.1
  have c45226 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45227 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_13
  simp only [← c45225, ← c45226, ← c45227] at e_722_13
  have hr := e_722_13
  linear_combination hr

theorem publicBatchWrapper86_f10701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 59) = a (.wire 51 3) * a (.virt 9707) := by
  have c45228 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45229 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45230 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_14
  simp only [← c45228, ← c45229, ← c45230] at e_722_14
  have hr := e_722_14
  linear_combination hr

theorem publicBatchWrapper86_f10702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 63) = a (.wire 51 3) * a (.virt 9708) := by
  have c45231 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45232 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45233 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_15
  simp only [← c45231, ← c45232, ← c45233] at e_722_15
  have hr := e_722_15
  linear_combination hr

theorem publicBatchWrapper86_f10703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 67) = a (.wire 51 3) * a (.virt 9709) := by
  have c45234 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45235 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45236 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_16
  simp only [← c45234, ← c45235, ← c45236] at e_722_16
  have hr := e_722_16
  linear_combination hr

theorem publicBatchWrapper86_f10704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 71) = a (.wire 51 3) * a (.virt 9710) := by
  have c45237 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45238 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45239 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_17
  simp only [← c45237, ← c45238, ← c45239] at e_722_17
  have hr := e_722_17
  linear_combination hr

theorem publicBatchWrapper86_f10705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 75) = a (.wire 51 3) * a (.virt 9711) := by
  have c45240 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45241 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45242 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_18
  simp only [← c45240, ← c45241, ← c45242] at e_722_18
  have hr := e_722_18
  linear_combination hr

theorem publicBatchWrapper86_f10706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 722 79) = a (.wire 51 3) * a (.virt 9712) := by
  have c45243 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45244 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45245 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_722_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row722 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_722_19
  simp only [← c45243, ← c45244, ← c45245] at e_722_19
  have hr := e_722_19
  linear_combination hr

theorem publicBatchWrapper86_f10707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 3) = a (.wire 51 3) * a (.virt 9713) := by
  have c45246 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45247 := (publicBatchWrapper86_copies1413 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45248 := (publicBatchWrapper86_copies1414 a h).1
  have e_723_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_0
  simp only [← c45246, ← c45247, ← c45248] at e_723_0
  have hr := e_723_0
  linear_combination hr

theorem publicBatchWrapper86_f10708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 7) = a (.wire 51 3) * a (.virt 9714) := by
  have c45249 := (publicBatchWrapper86_copies1414 a h).2.1
  have c45250 := (publicBatchWrapper86_copies1414 a h).2.2.1
  have c45251 := (publicBatchWrapper86_copies1414 a h).2.2.2.1
  have e_723_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_1
  simp only [← c45249, ← c45250, ← c45251] at e_723_1
  have hr := e_723_1
  linear_combination hr

theorem publicBatchWrapper86_f10709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 11) = a (.wire 51 3) * a (.virt 9715) := by
  have c45252 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.1
  have c45253 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.1
  have c45254 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.1
  have e_723_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_2
  simp only [← c45252, ← c45253, ← c45254] at e_723_2
  have hr := e_723_2
  linear_combination hr

theorem publicBatchWrapper86_f10710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 15) = a (.wire 51 3) * a (.virt 9716) := by
  have c45255 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.1
  have c45256 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.1
  have c45257 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.1
  have e_723_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_3
  simp only [← c45255, ← c45256, ← c45257] at e_723_3
  have hr := e_723_3
  linear_combination hr

theorem publicBatchWrapper86_f10711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 19) = a (.wire 51 3) * a (.virt 9717) := by
  have c45258 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45259 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45260 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_4
  simp only [← c45258, ← c45259, ← c45260] at e_723_4
  have hr := e_723_4
  linear_combination hr

theorem publicBatchWrapper86_f10712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 23) = a (.wire 51 3) * a (.virt 9718) := by
  have c45261 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45262 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45263 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_5
  simp only [← c45261, ← c45262, ← c45263] at e_723_5
  have hr := e_723_5
  linear_combination hr

theorem publicBatchWrapper86_f10713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 27) = a (.wire 51 3) * a (.virt 9719) := by
  have c45264 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45265 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45266 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_6
  simp only [← c45264, ← c45265, ← c45266] at e_723_6
  have hr := e_723_6
  linear_combination hr

theorem publicBatchWrapper86_f10714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 31) = a (.wire 51 3) * a (.virt 9720) := by
  have c45267 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45268 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45269 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_7
  simp only [← c45267, ← c45268, ← c45269] at e_723_7
  have hr := e_723_7
  linear_combination hr

theorem publicBatchWrapper86_f10715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 35) = a (.wire 51 3) * a (.virt 9721) := by
  have c45270 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45271 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45272 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_8
  simp only [← c45270, ← c45271, ← c45272] at e_723_8
  have hr := e_723_8
  linear_combination hr

theorem publicBatchWrapper86_f10716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 39) = a (.wire 51 3) * a (.virt 9722) := by
  have c45273 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45274 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45275 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_9
  simp only [← c45273, ← c45274, ← c45275] at e_723_9
  have hr := e_723_9
  linear_combination hr

theorem publicBatchWrapper86_f10717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 43) = a (.wire 51 3) * a (.virt 9723) := by
  have c45276 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45277 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45278 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_10
  simp only [← c45276, ← c45277, ← c45278] at e_723_10
  have hr := e_723_10
  linear_combination hr

theorem publicBatchWrapper86_f10718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 47) = a (.wire 51 3) * a (.virt 9724) := by
  have c45279 := (publicBatchWrapper86_copies1414 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45280 := (publicBatchWrapper86_copies1415 a h).1
  have c45281 := (publicBatchWrapper86_copies1415 a h).2.1
  have e_723_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_11
  simp only [← c45279, ← c45280, ← c45281] at e_723_11
  have hr := e_723_11
  linear_combination hr

theorem publicBatchWrapper86_f10719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 51) = a (.wire 51 3) * a (.virt 9725) := by
  have c45282 := (publicBatchWrapper86_copies1415 a h).2.2.1
  have c45283 := (publicBatchWrapper86_copies1415 a h).2.2.2.1
  have c45284 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.1
  have e_723_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_12
  simp only [← c45282, ← c45283, ← c45284] at e_723_12
  have hr := e_723_12
  linear_combination hr

theorem publicBatchWrapper86_f10720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 55) = a (.wire 51 3) * a (.virt 9726) := by
  have c45285 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.1
  have c45286 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.1
  have c45287 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.1
  have e_723_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_13
  simp only [← c45285, ← c45286, ← c45287] at e_723_13
  have hr := e_723_13
  linear_combination hr

theorem publicBatchWrapper86_f10721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 59) = a (.wire 51 3) * a (.virt 9727) := by
  have c45288 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.1
  have c45289 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.1
  have c45290 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_723_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_14
  simp only [← c45288, ← c45289, ← c45290] at e_723_14
  have hr := e_723_14
  linear_combination hr

theorem publicBatchWrapper86_f10722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 63) = a (.wire 51 3) * a (.virt 9728) := by
  have c45291 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45292 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45293 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_15
  simp only [← c45291, ← c45292, ← c45293] at e_723_15
  have hr := e_723_15
  linear_combination hr

theorem publicBatchWrapper86_f10723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 67) = a (.wire 51 3) * a (.virt 9729) := by
  have c45294 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45295 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45296 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_16
  simp only [← c45294, ← c45295, ← c45296] at e_723_16
  have hr := e_723_16
  linear_combination hr

theorem publicBatchWrapper86_f10724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 71) = a (.wire 51 3) * a (.virt 9730) := by
  have c45297 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45298 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45299 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_17
  simp only [← c45297, ← c45298, ← c45299] at e_723_17
  have hr := e_723_17
  linear_combination hr

theorem publicBatchWrapper86_f10725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 75) = a (.wire 51 3) * a (.virt 9731) := by
  have c45300 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45301 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45302 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_18
  simp only [← c45300, ← c45301, ← c45302] at e_723_18
  have hr := e_723_18
  linear_combination hr

theorem publicBatchWrapper86_f10726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 723 79) = a (.wire 51 3) * a (.virt 9732) := by
  have c45303 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45304 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45305 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_723_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row723 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_723_19
  simp only [← c45303, ← c45304, ← c45305] at e_723_19
  have hr := e_723_19
  linear_combination hr

theorem publicBatchWrapper86_f10727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 3) = a (.wire 51 3) * a (.virt 9733) := by
  have c45306 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45307 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45308 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_0
  simp only [← c45306, ← c45307, ← c45308] at e_724_0
  have hr := e_724_0
  linear_combination hr

theorem publicBatchWrapper86_f10728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 7) = a (.wire 51 3) * a (.virt 9734) := by
  have c45309 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45310 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45311 := (publicBatchWrapper86_copies1415 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_724_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_1
  simp only [← c45309, ← c45310, ← c45311] at e_724_1
  have hr := e_724_1
  linear_combination hr

theorem publicBatchWrapper86_f10729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 11) = a (.wire 51 3) * a (.virt 9735) := by
  have c45312 := (publicBatchWrapper86_copies1416 a h).1
  have c45313 := (publicBatchWrapper86_copies1416 a h).2.1
  have c45314 := (publicBatchWrapper86_copies1416 a h).2.2.1
  have e_724_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_2
  simp only [← c45312, ← c45313, ← c45314] at e_724_2
  have hr := e_724_2
  linear_combination hr

theorem publicBatchWrapper86_f10730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 15) = a (.wire 51 3) * a (.virt 9736) := by
  have c45315 := (publicBatchWrapper86_copies1416 a h).2.2.2.1
  have c45316 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.1
  have c45317 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.1
  have e_724_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_3
  simp only [← c45315, ← c45316, ← c45317] at e_724_3
  have hr := e_724_3
  linear_combination hr

theorem publicBatchWrapper86_f10731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 19) = a (.wire 51 3) * a (.virt 9737) := by
  have c45318 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.1
  have c45319 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.1
  have c45320 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.1
  have e_724_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_4
  simp only [← c45318, ← c45319, ← c45320] at e_724_4
  have hr := e_724_4
  linear_combination hr

theorem publicBatchWrapper86_f10732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 23) = a (.wire 51 3) * a (.virt 9738) := by
  have c45321 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.1
  have c45322 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45323 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_5
  simp only [← c45321, ← c45322, ← c45323] at e_724_5
  have hr := e_724_5
  linear_combination hr

theorem publicBatchWrapper86_f10733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 27) = a (.wire 51 3) * a (.virt 9739) := by
  have c45324 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45325 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45326 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_6
  simp only [← c45324, ← c45325, ← c45326] at e_724_6
  have hr := e_724_6
  linear_combination hr

theorem publicBatchWrapper86_f10734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 31) = a (.wire 51 3) * a (.virt 9740) := by
  have c45327 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45328 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45329 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_7
  simp only [← c45327, ← c45328, ← c45329] at e_724_7
  have hr := e_724_7
  linear_combination hr

theorem publicBatchWrapper86_f10735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 35) = a (.wire 51 3) * a (.virt 9741) := by
  have c45330 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45331 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45332 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_8
  simp only [← c45330, ← c45331, ← c45332] at e_724_8
  have hr := e_724_8
  linear_combination hr

theorem publicBatchWrapper86_f10736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 39) = a (.wire 51 3) * a (.virt 9742) := by
  have c45333 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45334 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45335 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_9
  simp only [← c45333, ← c45334, ← c45335] at e_724_9
  have hr := e_724_9
  linear_combination hr

theorem publicBatchWrapper86_f10737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 43) = a (.wire 51 3) * a (.virt 9743) := by
  have c45336 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45337 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45338 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_10
  simp only [← c45336, ← c45337, ← c45338] at e_724_10
  have hr := e_724_10
  linear_combination hr

theorem publicBatchWrapper86_f10738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 47) = a (.wire 51 3) * a (.virt 9744) := by
  have c45339 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45340 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45341 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_11
  simp only [← c45339, ← c45340, ← c45341] at e_724_11
  have hr := e_724_11
  linear_combination hr

theorem publicBatchWrapper86_f10739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 51) = a (.wire 51 3) * a (.virt 9745) := by
  have c45342 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45343 := (publicBatchWrapper86_copies1416 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45344 := (publicBatchWrapper86_copies1417 a h).1
  have e_724_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_12
  simp only [← c45342, ← c45343, ← c45344] at e_724_12
  have hr := e_724_12
  linear_combination hr

theorem publicBatchWrapper86_f10740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 55) = a (.wire 51 3) * a (.virt 9746) := by
  have c45345 := (publicBatchWrapper86_copies1417 a h).2.1
  have c45346 := (publicBatchWrapper86_copies1417 a h).2.2.1
  have c45347 := (publicBatchWrapper86_copies1417 a h).2.2.2.1
  have e_724_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_13
  simp only [← c45345, ← c45346, ← c45347] at e_724_13
  have hr := e_724_13
  linear_combination hr

theorem publicBatchWrapper86_f10741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 59) = a (.wire 51 3) * a (.virt 9747) := by
  have c45348 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.1
  have c45349 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.1
  have c45350 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.1
  have e_724_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_14
  simp only [← c45348, ← c45349, ← c45350] at e_724_14
  have hr := e_724_14
  linear_combination hr

theorem publicBatchWrapper86_f10742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 63) = a (.wire 51 3) * a (.virt 9748) := by
  have c45351 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.1
  have c45352 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.1
  have c45353 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.1
  have e_724_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_15
  simp only [← c45351, ← c45352, ← c45353] at e_724_15
  have hr := e_724_15
  linear_combination hr

theorem publicBatchWrapper86_f10743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 67) = a (.wire 51 3) * a (.virt 9749) := by
  have c45354 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45355 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45356 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_16
  simp only [← c45354, ← c45355, ← c45356] at e_724_16
  have hr := e_724_16
  linear_combination hr

theorem publicBatchWrapper86_f10744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 71) = a (.wire 51 3) * a (.virt 9750) := by
  have c45357 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45358 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45359 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_17
  simp only [← c45357, ← c45358, ← c45359] at e_724_17
  have hr := e_724_17
  linear_combination hr

theorem publicBatchWrapper86_f10745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 75) = a (.wire 51 3) * a (.virt 9751) := by
  have c45360 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45361 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45362 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_18
  simp only [← c45360, ← c45361, ← c45362] at e_724_18
  have hr := e_724_18
  linear_combination hr

theorem publicBatchWrapper86_f10746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 724 79) = a (.wire 51 3) * a (.virt 9752) := by
  have c45363 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45364 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45365 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_724_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row724 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_724_19
  simp only [← c45363, ← c45364, ← c45365] at e_724_19
  have hr := e_724_19
  linear_combination hr

theorem publicBatchWrapper86_f10747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 3) = a (.wire 51 3) * a (.virt 9753) := by
  have c45366 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45367 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45368 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_0
  simp only [← c45366, ← c45367, ← c45368] at e_725_0
  have hr := e_725_0
  linear_combination hr

theorem publicBatchWrapper86_f10748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 7) = a (.wire 51 3) * a (.virt 9754) := by
  have c45369 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45370 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45371 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_1
  simp only [← c45369, ← c45370, ← c45371] at e_725_1
  have hr := e_725_1
  linear_combination hr

theorem publicBatchWrapper86_f10749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 11) = a (.wire 51 3) * a (.virt 9755) := by
  have c45372 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45373 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45374 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_2
  simp only [← c45372, ← c45373, ← c45374] at e_725_2
  have hr := e_725_2
  linear_combination hr

theorem publicBatchWrapper86_f10750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 15) = a (.wire 51 3) * a (.virt 9756) := by
  have c45375 := (publicBatchWrapper86_copies1417 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45376 := (publicBatchWrapper86_copies1418 a h).1
  have c45377 := (publicBatchWrapper86_copies1418 a h).2.1
  have e_725_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_3
  simp only [← c45375, ← c45376, ← c45377] at e_725_3
  have hr := e_725_3
  linear_combination hr

theorem publicBatchWrapper86_f10751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 19) = a (.wire 51 3) * a (.virt 9757) := by
  have c45378 := (publicBatchWrapper86_copies1418 a h).2.2.1
  have c45379 := (publicBatchWrapper86_copies1418 a h).2.2.2.1
  have c45380 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.1
  have e_725_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_4
  simp only [← c45378, ← c45379, ← c45380] at e_725_4
  have hr := e_725_4
  linear_combination hr

theorem publicBatchWrapper86_f10752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 23) = a (.wire 51 3) * a (.virt 9758) := by
  have c45381 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.1
  have c45382 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.1
  have c45383 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.1
  have e_725_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_5
  simp only [← c45381, ← c45382, ← c45383] at e_725_5
  have hr := e_725_5
  linear_combination hr

theorem publicBatchWrapper86_f10753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 27) = a (.wire 51 3) * a (.virt 9759) := by
  have c45384 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.1
  have c45385 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.1
  have c45386 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_725_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_6
  simp only [← c45384, ← c45385, ← c45386] at e_725_6
  have hr := e_725_6
  linear_combination hr

theorem publicBatchWrapper86_f10754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 31) = a (.wire 51 3) * a (.virt 9760) := by
  have c45387 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45388 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45389 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_7
  simp only [← c45387, ← c45388, ← c45389] at e_725_7
  have hr := e_725_7
  linear_combination hr

theorem publicBatchWrapper86_f10755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 35) = a (.wire 51 3) * a (.virt 9761) := by
  have c45390 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45391 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45392 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_8
  simp only [← c45390, ← c45391, ← c45392] at e_725_8
  have hr := e_725_8
  linear_combination hr

theorem publicBatchWrapper86_f10756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 39) = a (.wire 51 3) * a (.virt 9762) := by
  have c45393 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45394 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45395 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_9
  simp only [← c45393, ← c45394, ← c45395] at e_725_9
  have hr := e_725_9
  linear_combination hr

theorem publicBatchWrapper86_f10757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 43) = a (.wire 51 3) * a (.virt 9763) := by
  have c45396 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45397 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45398 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_10
  simp only [← c45396, ← c45397, ← c45398] at e_725_10
  have hr := e_725_10
  linear_combination hr

theorem publicBatchWrapper86_f10758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 47) = a (.wire 51 3) * a (.virt 9764) := by
  have c45399 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45400 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45401 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_11
  simp only [← c45399, ← c45400, ← c45401] at e_725_11
  have hr := e_725_11
  linear_combination hr

theorem publicBatchWrapper86_f10759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 51) = a (.wire 51 3) * a (.virt 9765) := by
  have c45402 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45403 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45404 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_12
  simp only [← c45402, ← c45403, ← c45404] at e_725_12
  have hr := e_725_12
  linear_combination hr

theorem publicBatchWrapper86_f10760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 55) = a (.wire 51 3) * a (.virt 9766) := by
  have c45405 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45406 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45407 := (publicBatchWrapper86_copies1418 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_725_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_13
  simp only [← c45405, ← c45406, ← c45407] at e_725_13
  have hr := e_725_13
  linear_combination hr

theorem publicBatchWrapper86_f10761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 59) = a (.wire 51 3) * a (.virt 9767) := by
  have c45408 := (publicBatchWrapper86_copies1419 a h).1
  have c45409 := (publicBatchWrapper86_copies1419 a h).2.1
  have c45410 := (publicBatchWrapper86_copies1419 a h).2.2.1
  have e_725_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_14
  simp only [← c45408, ← c45409, ← c45410] at e_725_14
  have hr := e_725_14
  linear_combination hr

theorem publicBatchWrapper86_f10762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 63) = a (.wire 51 3) * a (.virt 9768) := by
  have c45411 := (publicBatchWrapper86_copies1419 a h).2.2.2.1
  have c45412 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.1
  have c45413 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.1
  have e_725_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_15
  simp only [← c45411, ← c45412, ← c45413] at e_725_15
  have hr := e_725_15
  linear_combination hr

theorem publicBatchWrapper86_f10763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 67) = a (.wire 51 3) * a (.virt 9769) := by
  have c45414 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.1
  have c45415 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.1
  have c45416 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.1
  have e_725_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_16
  simp only [← c45414, ← c45415, ← c45416] at e_725_16
  have hr := e_725_16
  linear_combination hr

theorem publicBatchWrapper86_f10764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 71) = a (.wire 51 39) * a (.virt 9810) := by
  have c45417 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.1
  have c45418 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45419 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_17
  simp only [← c45417, ← c45418, ← c45419] at e_725_17
  have hr := e_725_17
  linear_combination hr

theorem publicBatchWrapper86_f10765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 75) = a (.wire 51 39) * a (.virt 9811) := by
  have c45420 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45421 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45422 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_18
  simp only [← c45420, ← c45421, ← c45422] at e_725_18
  have hr := e_725_18
  linear_combination hr

theorem publicBatchWrapper86_f10766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 725 79) = a (.wire 51 39) * a (.virt 9812) := by
  have c45423 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45424 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45425 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_725_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row725 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_725_19
  simp only [← c45423, ← c45424, ← c45425] at e_725_19
  have hr := e_725_19
  linear_combination hr

theorem publicBatchWrapper86_f10767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 3) = a (.wire 51 39) * a (.virt 9813) := by
  have c45426 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45427 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45428 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_0
  simp only [← c45426, ← c45427, ← c45428] at e_726_0
  have hr := e_726_0
  linear_combination hr

theorem publicBatchWrapper86_f10768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 7) = a (.wire 51 39) * a (.virt 9814) := by
  have c45429 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45430 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45431 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_1
  simp only [← c45429, ← c45430, ← c45431] at e_726_1
  have hr := e_726_1
  linear_combination hr

theorem publicBatchWrapper86_f10769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 11) = a (.wire 51 39) * a (.virt 9815) := by
  have c45432 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45433 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45434 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_2
  simp only [← c45432, ← c45433, ← c45434] at e_726_2
  have hr := e_726_2
  linear_combination hr

theorem publicBatchWrapper86_f10770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 15) = a (.wire 51 39) * a (.virt 9816) := by
  have c45435 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45436 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45437 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_3
  simp only [← c45435, ← c45436, ← c45437] at e_726_3
  have hr := e_726_3
  linear_combination hr

theorem publicBatchWrapper86_f10771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 19) = a (.wire 51 39) * a (.virt 9817) := by
  have c45438 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45439 := (publicBatchWrapper86_copies1419 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45440 := (publicBatchWrapper86_copies1420 a h).1
  have e_726_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_4
  simp only [← c45438, ← c45439, ← c45440] at e_726_4
  have hr := e_726_4
  linear_combination hr

theorem publicBatchWrapper86_f10772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 23) = a (.wire 51 39) * a (.virt 9818) := by
  have c45441 := (publicBatchWrapper86_copies1420 a h).2.1
  have c45442 := (publicBatchWrapper86_copies1420 a h).2.2.1
  have c45443 := (publicBatchWrapper86_copies1420 a h).2.2.2.1
  have e_726_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_5
  simp only [← c45441, ← c45442, ← c45443] at e_726_5
  have hr := e_726_5
  linear_combination hr

theorem publicBatchWrapper86_f10773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 27) = a (.wire 51 39) * a (.virt 9819) := by
  have c45444 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.1
  have c45445 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.1
  have c45446 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.1
  have e_726_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_6
  simp only [← c45444, ← c45445, ← c45446] at e_726_6
  have hr := e_726_6
  linear_combination hr

theorem publicBatchWrapper86_f10774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 31) = a (.wire 51 39) * a (.virt 9820) := by
  have c45447 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.1
  have c45448 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.1
  have c45449 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.1
  have e_726_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_7
  simp only [← c45447, ← c45448, ← c45449] at e_726_7
  have hr := e_726_7
  linear_combination hr

theorem publicBatchWrapper86_f10775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 35) = a (.wire 51 39) * a (.virt 9821) := by
  have c45450 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45451 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45452 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_8
  simp only [← c45450, ← c45451, ← c45452] at e_726_8
  have hr := e_726_8
  linear_combination hr

theorem publicBatchWrapper86_f10776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 39) = a (.wire 51 39) * a (.virt 9822) := by
  have c45453 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45454 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45455 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_9
  simp only [← c45453, ← c45454, ← c45455] at e_726_9
  have hr := e_726_9
  linear_combination hr

theorem publicBatchWrapper86_f10777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 43) = a (.wire 51 39) * a (.virt 9823) := by
  have c45456 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45457 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45458 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_10
  simp only [← c45456, ← c45457, ← c45458] at e_726_10
  have hr := e_726_10
  linear_combination hr

theorem publicBatchWrapper86_f10778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 47) = a (.wire 51 39) * a (.virt 9824) := by
  have c45459 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45460 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45461 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_11
  simp only [← c45459, ← c45460, ← c45461] at e_726_11
  have hr := e_726_11
  linear_combination hr

theorem publicBatchWrapper86_f10779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 51) = a (.wire 51 39) * a (.virt 9825) := by
  have c45462 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45463 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45464 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_12
  simp only [← c45462, ← c45463, ← c45464] at e_726_12
  have hr := e_726_12
  linear_combination hr

theorem publicBatchWrapper86_f10780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 55) = a (.wire 51 39) * a (.virt 9826) := by
  have c45465 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45466 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45467 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_13
  simp only [← c45465, ← c45466, ← c45467] at e_726_13
  have hr := e_726_13
  linear_combination hr

theorem publicBatchWrapper86_f10781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 59) = a (.wire 51 39) * a (.virt 9827) := by
  have c45468 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45469 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45470 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_14
  simp only [← c45468, ← c45469, ← c45470] at e_726_14
  have hr := e_726_14
  linear_combination hr

theorem publicBatchWrapper86_f10782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 63) = a (.wire 51 39) * a (.virt 9828) := by
  have c45471 := (publicBatchWrapper86_copies1420 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45472 := (publicBatchWrapper86_copies1421 a h).1
  have c45473 := (publicBatchWrapper86_copies1421 a h).2.1
  have e_726_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_15
  simp only [← c45471, ← c45472, ← c45473] at e_726_15
  have hr := e_726_15
  linear_combination hr

theorem publicBatchWrapper86_f10783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 67) = a (.wire 51 39) * a (.virt 9829) := by
  have c45474 := (publicBatchWrapper86_copies1421 a h).2.2.1
  have c45475 := (publicBatchWrapper86_copies1421 a h).2.2.2.1
  have c45476 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.1
  have e_726_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_16
  simp only [← c45474, ← c45475, ← c45476] at e_726_16
  have hr := e_726_16
  linear_combination hr

theorem publicBatchWrapper86_f10784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 71) = a (.wire 51 39) * a (.virt 9830) := by
  have c45477 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.1
  have c45478 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.1
  have c45479 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.1
  have e_726_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_17
  simp only [← c45477, ← c45478, ← c45479] at e_726_17
  have hr := e_726_17
  linear_combination hr

theorem publicBatchWrapper86_f10785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 75) = a (.wire 51 39) * a (.virt 9831) := by
  have c45480 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.1
  have c45481 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.1
  have c45482 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_726_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_18
  simp only [← c45480, ← c45481, ← c45482] at e_726_18
  have hr := e_726_18
  linear_combination hr

theorem publicBatchWrapper86_f10786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 726 79) = a (.wire 51 39) * a (.virt 9832) := by
  have c45483 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45484 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45485 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_726_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row726 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_726_19
  simp only [← c45483, ← c45484, ← c45485] at e_726_19
  have hr := e_726_19
  linear_combination hr

theorem publicBatchWrapper86_f10787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 3) = a (.wire 51 39) * a (.virt 9833) := by
  have c45486 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45487 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45488 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_0
  simp only [← c45486, ← c45487, ← c45488] at e_727_0
  have hr := e_727_0
  linear_combination hr

theorem publicBatchWrapper86_f10788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 7) = a (.wire 51 39) * a (.virt 9834) := by
  have c45489 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45490 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45491 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_1
  simp only [← c45489, ← c45490, ← c45491] at e_727_1
  have hr := e_727_1
  linear_combination hr

theorem publicBatchWrapper86_f10789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 11) = a (.wire 51 39) * a (.virt 9835) := by
  have c45492 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45493 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45494 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_2
  simp only [← c45492, ← c45493, ← c45494] at e_727_2
  have hr := e_727_2
  linear_combination hr

theorem publicBatchWrapper86_f10790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 15) = a (.wire 51 39) * a (.virt 9836) := by
  have c45495 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45496 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45497 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_3
  simp only [← c45495, ← c45496, ← c45497] at e_727_3
  have hr := e_727_3
  linear_combination hr

theorem publicBatchWrapper86_f10791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 19) = a (.wire 51 39) * a (.virt 9837) := by
  have c45498 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45499 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45500 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_4
  simp only [← c45498, ← c45499, ← c45500] at e_727_4
  have hr := e_727_4
  linear_combination hr

theorem publicBatchWrapper86_f10792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 23) = a (.wire 51 39) * a (.virt 9838) := by
  have c45501 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45502 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45503 := (publicBatchWrapper86_copies1421 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_727_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_5
  simp only [← c45501, ← c45502, ← c45503] at e_727_5
  have hr := e_727_5
  linear_combination hr

theorem publicBatchWrapper86_f10793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 27) = a (.wire 51 39) * a (.virt 9839) := by
  have c45504 := (publicBatchWrapper86_copies1422 a h).1
  have c45505 := (publicBatchWrapper86_copies1422 a h).2.1
  have c45506 := (publicBatchWrapper86_copies1422 a h).2.2.1
  have e_727_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_6
  simp only [← c45504, ← c45505, ← c45506] at e_727_6
  have hr := e_727_6
  linear_combination hr

theorem publicBatchWrapper86_f10794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 31) = a (.wire 51 39) * a (.virt 9840) := by
  have c45507 := (publicBatchWrapper86_copies1422 a h).2.2.2.1
  have c45508 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.1
  have c45509 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.1
  have e_727_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_7
  simp only [← c45507, ← c45508, ← c45509] at e_727_7
  have hr := e_727_7
  linear_combination hr

theorem publicBatchWrapper86_f10795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 35) = a (.wire 51 39) * a (.virt 9841) := by
  have c45510 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.1
  have c45511 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.1
  have c45512 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.1
  have e_727_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_8
  simp only [← c45510, ← c45511, ← c45512] at e_727_8
  have hr := e_727_8
  linear_combination hr

theorem publicBatchWrapper86_f10796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 39) = a (.wire 51 39) * a (.virt 9842) := by
  have c45513 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.1
  have c45514 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45515 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_9
  simp only [← c45513, ← c45514, ← c45515] at e_727_9
  have hr := e_727_9
  linear_combination hr

theorem publicBatchWrapper86_f10797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 43) = a (.wire 51 39) * a (.virt 9843) := by
  have c45516 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45517 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45518 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_10
  simp only [← c45516, ← c45517, ← c45518] at e_727_10
  have hr := e_727_10
  linear_combination hr

theorem publicBatchWrapper86_f10798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 47) = a (.wire 51 39) * a (.virt 9844) := by
  have c45519 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45520 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45521 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_11
  simp only [← c45519, ← c45520, ← c45521] at e_727_11
  have hr := e_727_11
  linear_combination hr

theorem publicBatchWrapper86_f10799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 51) = a (.wire 51 39) * a (.virt 9845) := by
  have c45522 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45523 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45524 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_12
  simp only [← c45522, ← c45523, ← c45524] at e_727_12
  have hr := e_727_12
  linear_combination hr

theorem publicBatchWrapper86_f10800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 55) = a (.wire 51 39) * a (.virt 9846) := by
  have c45525 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45526 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45527 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_13
  simp only [← c45525, ← c45526, ← c45527] at e_727_13
  have hr := e_727_13
  linear_combination hr

theorem publicBatchWrapper86_f10801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 59) = a (.wire 51 39) * a (.virt 9847) := by
  have c45528 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45529 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45530 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_14
  simp only [← c45528, ← c45529, ← c45530] at e_727_14
  have hr := e_727_14
  linear_combination hr

theorem publicBatchWrapper86_f10802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 63) = a (.wire 51 39) * a (.virt 9848) := by
  have c45531 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45532 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45533 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_727_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_15
  simp only [← c45531, ← c45532, ← c45533] at e_727_15
  have hr := e_727_15
  linear_combination hr

theorem publicBatchWrapper86_f10803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 67) = a (.wire 51 39) * a (.virt 9849) := by
  have c45534 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45535 := (publicBatchWrapper86_copies1422 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45536 := (publicBatchWrapper86_copies1423 a h).1
  have e_727_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_16
  simp only [← c45534, ← c45535, ← c45536] at e_727_16
  have hr := e_727_16
  linear_combination hr

theorem publicBatchWrapper86_f10804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 71) = a (.wire 51 39) * a (.virt 9850) := by
  have c45537 := (publicBatchWrapper86_copies1423 a h).2.1
  have c45538 := (publicBatchWrapper86_copies1423 a h).2.2.1
  have c45539 := (publicBatchWrapper86_copies1423 a h).2.2.2.1
  have e_727_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_17
  simp only [← c45537, ← c45538, ← c45539] at e_727_17
  have hr := e_727_17
  linear_combination hr

theorem publicBatchWrapper86_f10805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 75) = a (.wire 51 39) * a (.virt 9851) := by
  have c45540 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.1
  have c45541 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.1
  have c45542 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.1
  have e_727_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_18
  simp only [← c45540, ← c45541, ← c45542] at e_727_18
  have hr := e_727_18
  linear_combination hr

theorem publicBatchWrapper86_f10806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 727 79) = a (.wire 51 39) * a (.virt 9852) := by
  have c45543 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.1
  have c45544 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.1
  have c45545 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.1
  have e_727_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row727 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_727_19
  simp only [← c45543, ← c45544, ← c45545] at e_727_19
  have hr := e_727_19
  linear_combination hr

theorem publicBatchWrapper86_f10807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 3) = a (.wire 51 39) * a (.virt 9853) := by
  have c45546 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.1
  have c45547 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45548 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_0
  simp only [← c45546, ← c45547, ← c45548] at e_728_0
  have hr := e_728_0
  linear_combination hr

theorem publicBatchWrapper86_f10808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 7) = a (.wire 51 39) * a (.virt 9854) := by
  have c45549 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45550 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45551 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_1
  simp only [← c45549, ← c45550, ← c45551] at e_728_1
  have hr := e_728_1
  linear_combination hr

theorem publicBatchWrapper86_f10809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 11) = a (.wire 51 39) * a (.virt 9855) := by
  have c45552 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45553 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45554 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_2
  simp only [← c45552, ← c45553, ← c45554] at e_728_2
  have hr := e_728_2
  linear_combination hr

theorem publicBatchWrapper86_f10810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 15) = a (.wire 51 39) * a (.virt 9856) := by
  have c45555 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45556 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45557 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_3
  simp only [← c45555, ← c45556, ← c45557] at e_728_3
  have hr := e_728_3
  linear_combination hr

theorem publicBatchWrapper86_f10811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 19) = a (.wire 51 39) * a (.virt 9857) := by
  have c45558 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45559 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45560 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_4
  simp only [← c45558, ← c45559, ← c45560] at e_728_4
  have hr := e_728_4
  linear_combination hr

theorem publicBatchWrapper86_f10812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 23) = a (.wire 51 39) * a (.virt 9858) := by
  have c45561 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45562 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45563 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_5
  simp only [← c45561, ← c45562, ← c45563] at e_728_5
  have hr := e_728_5
  linear_combination hr

theorem publicBatchWrapper86_f10813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 27) = a (.wire 51 39) * a (.virt 9859) := by
  have c45564 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45565 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45566 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_6
  simp only [← c45564, ← c45565, ← c45566] at e_728_6
  have hr := e_728_6
  linear_combination hr

theorem publicBatchWrapper86_f10814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 31) = a (.wire 51 39) * a (.virt 9860) := by
  have c45567 := (publicBatchWrapper86_copies1423 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c45568 := (publicBatchWrapper86_copies1424 a h).1
  have c45569 := (publicBatchWrapper86_copies1424 a h).2.1
  have e_728_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_7
  simp only [← c45567, ← c45568, ← c45569] at e_728_7
  have hr := e_728_7
  linear_combination hr

theorem publicBatchWrapper86_f10815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 35) = a (.wire 51 39) * a (.virt 9861) := by
  have c45570 := (publicBatchWrapper86_copies1424 a h).2.2.1
  have c45571 := (publicBatchWrapper86_copies1424 a h).2.2.2.1
  have c45572 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.1
  have e_728_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_8
  simp only [← c45570, ← c45571, ← c45572] at e_728_8
  have hr := e_728_8
  linear_combination hr

theorem publicBatchWrapper86_f10816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 39) = a (.wire 51 39) * a (.virt 9862) := by
  have c45573 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.1
  have c45574 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.1
  have c45575 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.1
  have e_728_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_9
  simp only [← c45573, ← c45574, ← c45575] at e_728_9
  have hr := e_728_9
  linear_combination hr

theorem publicBatchWrapper86_f10817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 43) = a (.wire 51 39) * a (.virt 9863) := by
  have c45576 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.1
  have c45577 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.1
  have c45578 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_728_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_10
  simp only [← c45576, ← c45577, ← c45578] at e_728_10
  have hr := e_728_10
  linear_combination hr

theorem publicBatchWrapper86_f10818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 47) = a (.wire 51 39) * a (.virt 9864) := by
  have c45579 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c45580 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45581 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_11
  simp only [← c45579, ← c45580, ← c45581] at e_728_11
  have hr := e_728_11
  linear_combination hr

theorem publicBatchWrapper86_f10819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 51) = a (.wire 51 39) * a (.virt 9865) := by
  have c45582 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45583 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45584 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_12
  simp only [← c45582, ← c45583, ← c45584] at e_728_12
  have hr := e_728_12
  linear_combination hr

theorem publicBatchWrapper86_f10820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 55) = a (.wire 51 39) * a (.virt 9866) := by
  have c45585 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45586 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45587 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_13
  simp only [← c45585, ← c45586, ← c45587] at e_728_13
  have hr := e_728_13
  linear_combination hr

theorem publicBatchWrapper86_f10821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 59) = a (.wire 51 39) * a (.virt 9867) := by
  have c45588 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45589 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45590 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_14
  simp only [← c45588, ← c45589, ← c45590] at e_728_14
  have hr := e_728_14
  linear_combination hr

theorem publicBatchWrapper86_f10822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 63) = a (.wire 51 39) * a (.virt 9868) := by
  have c45591 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45592 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45593 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_15
  simp only [← c45591, ← c45592, ← c45593] at e_728_15
  have hr := e_728_15
  linear_combination hr

theorem publicBatchWrapper86_f10823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 67) = a (.wire 51 39) * a (.virt 9869) := by
  have c45594 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45595 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45596 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_728_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_16
  simp only [← c45594, ← c45595, ← c45596] at e_728_16
  have hr := e_728_16
  linear_combination hr

theorem publicBatchWrapper86_f10824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 71) = a (.wire 51 39) * a (.virt 9870) := by
  have c45597 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45598 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c45599 := (publicBatchWrapper86_copies1424 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_728_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_17
  simp only [← c45597, ← c45598, ← c45599] at e_728_17
  have hr := e_728_17
  linear_combination hr

theorem publicBatchWrapper86_f10825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 728 75) = a (.wire 51 39) * a (.virt 9871) := by
  have c45600 := (publicBatchWrapper86_copies1425 a h).1
  have c45601 := (publicBatchWrapper86_copies1425 a h).2.1
  have c45602 := (publicBatchWrapper86_copies1425 a h).2.2.1
  have e_728_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row728 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_728_18
  simp only [← c45600, ← c45601, ← c45602] at e_728_18
  have hr := e_728_18
  linear_combination hr

end Plonky2Spec.Generated
