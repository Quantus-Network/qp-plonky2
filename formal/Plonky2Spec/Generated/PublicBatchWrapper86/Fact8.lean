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

theorem publicBatchWrapper86_f6826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 528 79) = a (.wire 27 19) * a (.virt 4872) := by
  have c33603 := (publicBatchWrapper86_copies1050 a h).2.2.2.1
  have c33604 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.1
  have c33605 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.1
  have e_528_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row528 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_528_19
  simp only [← c33603, ← c33604, ← c33605] at e_528_19
  have hr := e_528_19
  linear_combination hr

theorem publicBatchWrapper86_f6827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 3) = a (.wire 27 19) * a (.virt 4873) := by
  have c33606 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.1
  have c33607 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.1
  have c33608 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.1
  have e_529_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_0
  simp only [← c33606, ← c33607, ← c33608] at e_529_0
  have hr := e_529_0
  linear_combination hr

theorem publicBatchWrapper86_f6828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 7) = a (.wire 27 19) * a (.virt 4874) := by
  have c33609 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.1
  have c33610 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33611 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_1
  simp only [← c33609, ← c33610, ← c33611] at e_529_1
  have hr := e_529_1
  linear_combination hr

theorem publicBatchWrapper86_f6829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 11) = a (.wire 27 19) * a (.virt 4875) := by
  have c33612 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33613 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33614 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_2
  simp only [← c33612, ← c33613, ← c33614] at e_529_2
  have hr := e_529_2
  linear_combination hr

theorem publicBatchWrapper86_f6830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 15) = a (.wire 27 19) * a (.virt 4876) := by
  have c33615 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33616 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33617 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_3
  simp only [← c33615, ← c33616, ← c33617] at e_529_3
  have hr := e_529_3
  linear_combination hr

theorem publicBatchWrapper86_f6831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 19) = a (.wire 27 19) * a (.virt 4877) := by
  have c33618 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33619 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33620 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_4
  simp only [← c33618, ← c33619, ← c33620] at e_529_4
  have hr := e_529_4
  linear_combination hr

theorem publicBatchWrapper86_f6832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 23) = a (.wire 27 19) * a (.virt 4878) := by
  have c33621 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33622 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33623 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_5
  simp only [← c33621, ← c33622, ← c33623] at e_529_5
  have hr := e_529_5
  linear_combination hr

theorem publicBatchWrapper86_f6833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 27) = a (.wire 27 19) * a (.virt 4879) := by
  have c33624 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33625 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33626 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_6
  simp only [← c33624, ← c33625, ← c33626] at e_529_6
  have hr := e_529_6
  linear_combination hr

theorem publicBatchWrapper86_f6834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 31) = a (.wire 27 19) * a (.virt 4880) := by
  have c33627 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33628 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33629 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_7
  simp only [← c33627, ← c33628, ← c33629] at e_529_7
  have hr := e_529_7
  linear_combination hr

theorem publicBatchWrapper86_f6835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 35) = a (.wire 27 19) * a (.virt 4881) := by
  have c33630 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33631 := (publicBatchWrapper86_copies1050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33632 := (publicBatchWrapper86_copies1051 a h).1
  have e_529_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_8
  simp only [← c33630, ← c33631, ← c33632] at e_529_8
  have hr := e_529_8
  linear_combination hr

theorem publicBatchWrapper86_f6836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 39) = a (.wire 27 19) * a (.virt 4882) := by
  have c33633 := (publicBatchWrapper86_copies1051 a h).2.1
  have c33634 := (publicBatchWrapper86_copies1051 a h).2.2.1
  have c33635 := (publicBatchWrapper86_copies1051 a h).2.2.2.1
  have e_529_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_9
  simp only [← c33633, ← c33634, ← c33635] at e_529_9
  have hr := e_529_9
  linear_combination hr

theorem publicBatchWrapper86_f6837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 43) = a (.wire 27 19) * a (.virt 4883) := by
  have c33636 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.1
  have c33637 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.1
  have c33638 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.1
  have e_529_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_10
  simp only [← c33636, ← c33637, ← c33638] at e_529_10
  have hr := e_529_10
  linear_combination hr

theorem publicBatchWrapper86_f6838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 47) = a (.wire 27 19) * a (.virt 4884) := by
  have c33639 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.1
  have c33640 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.1
  have c33641 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.1
  have e_529_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_11
  simp only [← c33639, ← c33640, ← c33641] at e_529_11
  have hr := e_529_11
  linear_combination hr

theorem publicBatchWrapper86_f6839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 51) = a (.wire 27 19) * a (.virt 4885) := by
  have c33642 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33643 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33644 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_12
  simp only [← c33642, ← c33643, ← c33644] at e_529_12
  have hr := e_529_12
  linear_combination hr

theorem publicBatchWrapper86_f6840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 55) = a (.wire 27 19) * a (.virt 4886) := by
  have c33645 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33646 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33647 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_13
  simp only [← c33645, ← c33646, ← c33647] at e_529_13
  have hr := e_529_13
  linear_combination hr

theorem publicBatchWrapper86_f6841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 59) = a (.wire 27 19) * a (.virt 4887) := by
  have c33648 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33649 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33650 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_14
  simp only [← c33648, ← c33649, ← c33650] at e_529_14
  have hr := e_529_14
  linear_combination hr

theorem publicBatchWrapper86_f6842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 63) = a (.wire 27 19) * a (.virt 4888) := by
  have c33651 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33652 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33653 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_15
  simp only [← c33651, ← c33652, ← c33653] at e_529_15
  have hr := e_529_15
  linear_combination hr

theorem publicBatchWrapper86_f6843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 67) = a (.wire 27 19) * a (.virt 4889) := by
  have c33654 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33655 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33656 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_16
  simp only [← c33654, ← c33655, ← c33656] at e_529_16
  have hr := e_529_16
  linear_combination hr

theorem publicBatchWrapper86_f6844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 71) = a (.wire 27 19) * a (.virt 4890) := by
  have c33657 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33658 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33659 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_17
  simp only [← c33657, ← c33658, ← c33659] at e_529_17
  have hr := e_529_17
  linear_combination hr

theorem publicBatchWrapper86_f6845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 75) = a (.wire 27 19) * a (.virt 4891) := by
  have c33660 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33661 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33662 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_529_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_18
  simp only [← c33660, ← c33661, ← c33662] at e_529_18
  have hr := e_529_18
  linear_combination hr

theorem publicBatchWrapper86_f6846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 529 79) = a (.wire 27 19) * a (.virt 4892) := by
  have c33663 := (publicBatchWrapper86_copies1051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33664 := (publicBatchWrapper86_copies1052 a h).1
  have c33665 := (publicBatchWrapper86_copies1052 a h).2.1
  have e_529_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row529 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_529_19
  simp only [← c33663, ← c33664, ← c33665] at e_529_19
  have hr := e_529_19
  linear_combination hr

theorem publicBatchWrapper86_f6847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 3) = a (.wire 27 19) * a (.virt 4893) := by
  have c33666 := (publicBatchWrapper86_copies1052 a h).2.2.1
  have c33667 := (publicBatchWrapper86_copies1052 a h).2.2.2.1
  have c33668 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.1
  have e_530_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_0
  simp only [← c33666, ← c33667, ← c33668] at e_530_0
  have hr := e_530_0
  linear_combination hr

theorem publicBatchWrapper86_f6848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 7) = a (.wire 27 19) * a (.virt 4894) := by
  have c33669 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.1
  have c33670 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.1
  have c33671 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.1
  have e_530_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_1
  simp only [← c33669, ← c33670, ← c33671] at e_530_1
  have hr := e_530_1
  linear_combination hr

theorem publicBatchWrapper86_f6849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 11) = a (.wire 27 19) * a (.virt 4895) := by
  have c33672 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.1
  have c33673 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.1
  have c33674 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_530_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_2
  simp only [← c33672, ← c33673, ← c33674] at e_530_2
  have hr := e_530_2
  linear_combination hr

theorem publicBatchWrapper86_f6850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 15) = a (.wire 27 19) * a (.virt 4896) := by
  have c33675 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33676 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33677 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_3
  simp only [← c33675, ← c33676, ← c33677] at e_530_3
  have hr := e_530_3
  linear_combination hr

theorem publicBatchWrapper86_f6851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 19) = a (.wire 27 19) * a (.virt 4897) := by
  have c33678 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33679 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33680 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_4
  simp only [← c33678, ← c33679, ← c33680] at e_530_4
  have hr := e_530_4
  linear_combination hr

theorem publicBatchWrapper86_f6852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 23) = a (.wire 27 19) * a (.virt 4898) := by
  have c33681 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33682 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33683 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_5
  simp only [← c33681, ← c33682, ← c33683] at e_530_5
  have hr := e_530_5
  linear_combination hr

theorem publicBatchWrapper86_f6853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 27) = a (.wire 27 19) * a (.virt 4899) := by
  have c33684 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33685 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33686 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_6
  simp only [← c33684, ← c33685, ← c33686] at e_530_6
  have hr := e_530_6
  linear_combination hr

theorem publicBatchWrapper86_f6854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 31) = a (.wire 27 19) * a (.virt 4900) := by
  have c33687 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33688 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33689 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_7
  simp only [← c33687, ← c33688, ← c33689] at e_530_7
  have hr := e_530_7
  linear_combination hr

theorem publicBatchWrapper86_f6855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 35) = a (.wire 27 19) * a (.virt 4901) := by
  have c33690 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33691 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33692 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_8
  simp only [← c33690, ← c33691, ← c33692] at e_530_8
  have hr := e_530_8
  linear_combination hr

theorem publicBatchWrapper86_f6856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 39) = a (.wire 27 19) * a (.virt 4902) := by
  have c33693 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33694 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33695 := (publicBatchWrapper86_copies1052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_530_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_9
  simp only [← c33693, ← c33694, ← c33695] at e_530_9
  have hr := e_530_9
  linear_combination hr

theorem publicBatchWrapper86_f6857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 43) = a (.wire 27 19) * a (.virt 4903) := by
  have c33696 := (publicBatchWrapper86_copies1053 a h).1
  have c33697 := (publicBatchWrapper86_copies1053 a h).2.1
  have c33698 := (publicBatchWrapper86_copies1053 a h).2.2.1
  have e_530_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_10
  simp only [← c33696, ← c33697, ← c33698] at e_530_10
  have hr := e_530_10
  linear_combination hr

theorem publicBatchWrapper86_f6858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 47) = a (.wire 27 19) * a (.virt 4904) := by
  have c33699 := (publicBatchWrapper86_copies1053 a h).2.2.2.1
  have c33700 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.1
  have c33701 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.1
  have e_530_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_11
  simp only [← c33699, ← c33700, ← c33701] at e_530_11
  have hr := e_530_11
  linear_combination hr

theorem publicBatchWrapper86_f6859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 51) = a (.wire 27 19) * a (.virt 4905) := by
  have c33702 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.1
  have c33703 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.1
  have c33704 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.1
  have e_530_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_12
  simp only [← c33702, ← c33703, ← c33704] at e_530_12
  have hr := e_530_12
  linear_combination hr

theorem publicBatchWrapper86_f6860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 55) = a (.wire 27 19) * a (.virt 4906) := by
  have c33705 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.1
  have c33706 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33707 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_13
  simp only [← c33705, ← c33706, ← c33707] at e_530_13
  have hr := e_530_13
  linear_combination hr

theorem publicBatchWrapper86_f6861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 59) = a (.wire 27 19) * a (.virt 4907) := by
  have c33708 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33709 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33710 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_14
  simp only [← c33708, ← c33709, ← c33710] at e_530_14
  have hr := e_530_14
  linear_combination hr

theorem publicBatchWrapper86_f6862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 63) = a (.wire 27 19) * a (.virt 4908) := by
  have c33711 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33712 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33713 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_15
  simp only [← c33711, ← c33712, ← c33713] at e_530_15
  have hr := e_530_15
  linear_combination hr

theorem publicBatchWrapper86_f6863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 67) = a (.wire 27 19) * a (.virt 4909) := by
  have c33714 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33715 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33716 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_16
  simp only [← c33714, ← c33715, ← c33716] at e_530_16
  have hr := e_530_16
  linear_combination hr

theorem publicBatchWrapper86_f6864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 71) = a (.wire 27 19) * a (.virt 4910) := by
  have c33717 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33718 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33719 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_17
  simp only [← c33717, ← c33718, ← c33719] at e_530_17
  have hr := e_530_17
  linear_combination hr

theorem publicBatchWrapper86_f6865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 75) = a (.wire 27 19) * a (.virt 4911) := by
  have c33720 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33721 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33722 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_18
  simp only [← c33720, ← c33721, ← c33722] at e_530_18
  have hr := e_530_18
  linear_combination hr

theorem publicBatchWrapper86_f6866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 530 79) = a (.wire 27 19) * a (.virt 4912) := by
  have c33723 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33724 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33725 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_530_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row530 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_530_19
  simp only [← c33723, ← c33724, ← c33725] at e_530_19
  have hr := e_530_19
  linear_combination hr

theorem publicBatchWrapper86_f6867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 3) = a (.wire 27 19) * a (.virt 4913) := by
  have c33726 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33727 := (publicBatchWrapper86_copies1053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33728 := (publicBatchWrapper86_copies1054 a h).1
  have e_531_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_0
  simp only [← c33726, ← c33727, ← c33728] at e_531_0
  have hr := e_531_0
  linear_combination hr

theorem publicBatchWrapper86_f6868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 7) = a (.wire 27 19) * a (.virt 4914) := by
  have c33729 := (publicBatchWrapper86_copies1054 a h).2.1
  have c33730 := (publicBatchWrapper86_copies1054 a h).2.2.1
  have c33731 := (publicBatchWrapper86_copies1054 a h).2.2.2.1
  have e_531_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_1
  simp only [← c33729, ← c33730, ← c33731] at e_531_1
  have hr := e_531_1
  linear_combination hr

theorem publicBatchWrapper86_f6869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 11) = a (.wire 27 19) * a (.virt 4915) := by
  have c33732 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.1
  have c33733 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.1
  have c33734 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.1
  have e_531_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_2
  simp only [← c33732, ← c33733, ← c33734] at e_531_2
  have hr := e_531_2
  linear_combination hr

theorem publicBatchWrapper86_f6870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 15) = a (.wire 27 19) * a (.virt 4916) := by
  have c33735 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.1
  have c33736 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.1
  have c33737 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.1
  have e_531_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_3
  simp only [← c33735, ← c33736, ← c33737] at e_531_3
  have hr := e_531_3
  linear_combination hr

theorem publicBatchWrapper86_f6871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 19) = a (.wire 27 19) * a (.virt 4917) := by
  have c33738 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33739 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33740 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_4
  simp only [← c33738, ← c33739, ← c33740] at e_531_4
  have hr := e_531_4
  linear_combination hr

theorem publicBatchWrapper86_f6872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 23) = a (.wire 27 19) * a (.virt 4918) := by
  have c33741 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33742 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33743 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_5
  simp only [← c33741, ← c33742, ← c33743] at e_531_5
  have hr := e_531_5
  linear_combination hr

theorem publicBatchWrapper86_f6873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 27) = a (.wire 27 19) * a (.virt 4919) := by
  have c33744 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33745 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33746 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_6
  simp only [← c33744, ← c33745, ← c33746] at e_531_6
  have hr := e_531_6
  linear_combination hr

theorem publicBatchWrapper86_f6874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 31) = a (.wire 27 19) * a (.virt 4920) := by
  have c33747 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33748 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33749 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_7
  simp only [← c33747, ← c33748, ← c33749] at e_531_7
  have hr := e_531_7
  linear_combination hr

theorem publicBatchWrapper86_f6875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 35) = a (.wire 27 19) * a (.virt 4921) := by
  have c33750 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33751 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33752 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_8
  simp only [← c33750, ← c33751, ← c33752] at e_531_8
  have hr := e_531_8
  linear_combination hr

theorem publicBatchWrapper86_f6876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 39) = a (.wire 27 19) * a (.virt 4922) := by
  have c33753 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33754 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33755 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_9
  simp only [← c33753, ← c33754, ← c33755] at e_531_9
  have hr := e_531_9
  linear_combination hr

theorem publicBatchWrapper86_f6877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 43) = a (.wire 27 19) * a (.virt 4923) := by
  have c33756 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33757 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33758 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_10
  simp only [← c33756, ← c33757, ← c33758] at e_531_10
  have hr := e_531_10
  linear_combination hr

theorem publicBatchWrapper86_f6878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 47) = a (.wire 27 19) * a (.virt 4924) := by
  have c33759 := (publicBatchWrapper86_copies1054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33760 := (publicBatchWrapper86_copies1055 a h).1
  have c33761 := (publicBatchWrapper86_copies1055 a h).2.1
  have e_531_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_11
  simp only [← c33759, ← c33760, ← c33761] at e_531_11
  have hr := e_531_11
  linear_combination hr

theorem publicBatchWrapper86_f6879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 51) = a (.wire 27 19) * a (.virt 4925) := by
  have c33762 := (publicBatchWrapper86_copies1055 a h).2.2.1
  have c33763 := (publicBatchWrapper86_copies1055 a h).2.2.2.1
  have c33764 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.1
  have e_531_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_12
  simp only [← c33762, ← c33763, ← c33764] at e_531_12
  have hr := e_531_12
  linear_combination hr

theorem publicBatchWrapper86_f6880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 55) = a (.wire 27 19) * a (.virt 4926) := by
  have c33765 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.1
  have c33766 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.1
  have c33767 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.1
  have e_531_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_13
  simp only [← c33765, ← c33766, ← c33767] at e_531_13
  have hr := e_531_13
  linear_combination hr

theorem publicBatchWrapper86_f6881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 59) = a (.wire 27 19) * a (.virt 4927) := by
  have c33768 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.1
  have c33769 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.1
  have c33770 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_531_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_14
  simp only [← c33768, ← c33769, ← c33770] at e_531_14
  have hr := e_531_14
  linear_combination hr

theorem publicBatchWrapper86_f6882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 63) = a (.wire 27 19) * a (.virt 4928) := by
  have c33771 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33772 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33773 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_15
  simp only [← c33771, ← c33772, ← c33773] at e_531_15
  have hr := e_531_15
  linear_combination hr

theorem publicBatchWrapper86_f6883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 67) = a (.wire 27 19) * a (.virt 4929) := by
  have c33774 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33775 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33776 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_16
  simp only [← c33774, ← c33775, ← c33776] at e_531_16
  have hr := e_531_16
  linear_combination hr

theorem publicBatchWrapper86_f6884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 71) = a (.wire 27 19) * a (.virt 4930) := by
  have c33777 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33778 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33779 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_17
  simp only [← c33777, ← c33778, ← c33779] at e_531_17
  have hr := e_531_17
  linear_combination hr

theorem publicBatchWrapper86_f6885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 75) = a (.wire 27 19) * a (.virt 4931) := by
  have c33780 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33781 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33782 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_18
  simp only [← c33780, ← c33781, ← c33782] at e_531_18
  have hr := e_531_18
  linear_combination hr

theorem publicBatchWrapper86_f6886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 531 79) = a (.wire 27 19) * a (.virt 4932) := by
  have c33783 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33784 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33785 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_531_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row531 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_531_19
  simp only [← c33783, ← c33784, ← c33785] at e_531_19
  have hr := e_531_19
  linear_combination hr

theorem publicBatchWrapper86_f6887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 3) = a (.wire 27 19) * a (.virt 4933) := by
  have c33786 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33787 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33788 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_0
  simp only [← c33786, ← c33787, ← c33788] at e_532_0
  have hr := e_532_0
  linear_combination hr

theorem publicBatchWrapper86_f6888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 7) = a (.wire 27 19) * a (.virt 4934) := by
  have c33789 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33790 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33791 := (publicBatchWrapper86_copies1055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_532_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_1
  simp only [← c33789, ← c33790, ← c33791] at e_532_1
  have hr := e_532_1
  linear_combination hr

theorem publicBatchWrapper86_f6889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 11) = a (.wire 27 19) * a (.virt 4935) := by
  have c33792 := (publicBatchWrapper86_copies1056 a h).1
  have c33793 := (publicBatchWrapper86_copies1056 a h).2.1
  have c33794 := (publicBatchWrapper86_copies1056 a h).2.2.1
  have e_532_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_2
  simp only [← c33792, ← c33793, ← c33794] at e_532_2
  have hr := e_532_2
  linear_combination hr

theorem publicBatchWrapper86_f6890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 15) = a (.wire 27 19) * a (.virt 4936) := by
  have c33795 := (publicBatchWrapper86_copies1056 a h).2.2.2.1
  have c33796 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.1
  have c33797 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.1
  have e_532_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_3
  simp only [← c33795, ← c33796, ← c33797] at e_532_3
  have hr := e_532_3
  linear_combination hr

theorem publicBatchWrapper86_f6891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 19) = a (.wire 27 19) * a (.virt 4937) := by
  have c33798 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.1
  have c33799 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.1
  have c33800 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.1
  have e_532_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_4
  simp only [← c33798, ← c33799, ← c33800] at e_532_4
  have hr := e_532_4
  linear_combination hr

theorem publicBatchWrapper86_f6892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 23) = a (.wire 27 19) * a (.virt 4938) := by
  have c33801 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.1
  have c33802 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33803 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_5
  simp only [← c33801, ← c33802, ← c33803] at e_532_5
  have hr := e_532_5
  linear_combination hr

theorem publicBatchWrapper86_f6893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 27) = a (.wire 27 19) * a (.virt 4939) := by
  have c33804 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33805 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33806 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_6
  simp only [← c33804, ← c33805, ← c33806] at e_532_6
  have hr := e_532_6
  linear_combination hr

theorem publicBatchWrapper86_f6894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 31) = a (.wire 27 19) * a (.virt 4940) := by
  have c33807 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33808 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33809 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_7
  simp only [← c33807, ← c33808, ← c33809] at e_532_7
  have hr := e_532_7
  linear_combination hr

theorem publicBatchWrapper86_f6895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 35) = a (.wire 27 19) * a (.virt 4941) := by
  have c33810 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33811 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33812 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_8
  simp only [← c33810, ← c33811, ← c33812] at e_532_8
  have hr := e_532_8
  linear_combination hr

theorem publicBatchWrapper86_f6896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 39) = a (.wire 27 19) * a (.virt 4942) := by
  have c33813 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33814 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33815 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_9
  simp only [← c33813, ← c33814, ← c33815] at e_532_9
  have hr := e_532_9
  linear_combination hr

theorem publicBatchWrapper86_f6897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 43) = a (.wire 27 19) * a (.virt 4943) := by
  have c33816 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33817 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33818 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_10
  simp only [← c33816, ← c33817, ← c33818] at e_532_10
  have hr := e_532_10
  linear_combination hr

theorem publicBatchWrapper86_f6898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 47) = a (.wire 27 19) * a (.virt 4944) := by
  have c33819 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33820 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33821 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_11
  simp only [← c33819, ← c33820, ← c33821] at e_532_11
  have hr := e_532_11
  linear_combination hr

theorem publicBatchWrapper86_f6899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 51) = a (.wire 27 19) * a (.virt 4945) := by
  have c33822 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33823 := (publicBatchWrapper86_copies1056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33824 := (publicBatchWrapper86_copies1057 a h).1
  have e_532_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_12
  simp only [← c33822, ← c33823, ← c33824] at e_532_12
  have hr := e_532_12
  linear_combination hr

theorem publicBatchWrapper86_f6900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 55) = a (.wire 27 19) * a (.virt 4946) := by
  have c33825 := (publicBatchWrapper86_copies1057 a h).2.1
  have c33826 := (publicBatchWrapper86_copies1057 a h).2.2.1
  have c33827 := (publicBatchWrapper86_copies1057 a h).2.2.2.1
  have e_532_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_13
  simp only [← c33825, ← c33826, ← c33827] at e_532_13
  have hr := e_532_13
  linear_combination hr

theorem publicBatchWrapper86_f6901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 59) = a (.wire 27 19) * a (.virt 4947) := by
  have c33828 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.1
  have c33829 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.1
  have c33830 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.1
  have e_532_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_14
  simp only [← c33828, ← c33829, ← c33830] at e_532_14
  have hr := e_532_14
  linear_combination hr

theorem publicBatchWrapper86_f6902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 63) = a (.wire 27 19) * a (.virt 4948) := by
  have c33831 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.1
  have c33832 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.1
  have c33833 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.1
  have e_532_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_15
  simp only [← c33831, ← c33832, ← c33833] at e_532_15
  have hr := e_532_15
  linear_combination hr

theorem publicBatchWrapper86_f6903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 67) = a (.wire 27 19) * a (.virt 4949) := by
  have c33834 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33835 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33836 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_16
  simp only [← c33834, ← c33835, ← c33836] at e_532_16
  have hr := e_532_16
  linear_combination hr

theorem publicBatchWrapper86_f6904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 71) = a (.wire 27 19) * a (.virt 4950) := by
  have c33837 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33838 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33839 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_17
  simp only [← c33837, ← c33838, ← c33839] at e_532_17
  have hr := e_532_17
  linear_combination hr

theorem publicBatchWrapper86_f6905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 75) = a (.wire 27 19) * a (.virt 4951) := by
  have c33840 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33841 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33842 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_18
  simp only [← c33840, ← c33841, ← c33842] at e_532_18
  have hr := e_532_18
  linear_combination hr

theorem publicBatchWrapper86_f6906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 532 79) = a (.wire 27 19) * a (.virt 4952) := by
  have c33843 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33844 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33845 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_532_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row532 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_532_19
  simp only [← c33843, ← c33844, ← c33845] at e_532_19
  have hr := e_532_19
  linear_combination hr

theorem publicBatchWrapper86_f6907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 3) = a (.wire 27 19) * a (.virt 4953) := by
  have c33846 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33847 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33848 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_0
  simp only [← c33846, ← c33847, ← c33848] at e_533_0
  have hr := e_533_0
  linear_combination hr

theorem publicBatchWrapper86_f6908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 7) = a (.wire 27 19) * a (.virt 4954) := by
  have c33849 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33850 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33851 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_1
  simp only [← c33849, ← c33850, ← c33851] at e_533_1
  have hr := e_533_1
  linear_combination hr

theorem publicBatchWrapper86_f6909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 11) = a (.wire 27 19) * a (.virt 4955) := by
  have c33852 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33853 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33854 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_2
  simp only [← c33852, ← c33853, ← c33854] at e_533_2
  have hr := e_533_2
  linear_combination hr

theorem publicBatchWrapper86_f6910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 15) = a (.wire 27 19) * a (.virt 4956) := by
  have c33855 := (publicBatchWrapper86_copies1057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33856 := (publicBatchWrapper86_copies1058 a h).1
  have c33857 := (publicBatchWrapper86_copies1058 a h).2.1
  have e_533_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_3
  simp only [← c33855, ← c33856, ← c33857] at e_533_3
  have hr := e_533_3
  linear_combination hr

theorem publicBatchWrapper86_f6911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 19) = a (.wire 27 19) * a (.virt 4957) := by
  have c33858 := (publicBatchWrapper86_copies1058 a h).2.2.1
  have c33859 := (publicBatchWrapper86_copies1058 a h).2.2.2.1
  have c33860 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.1
  have e_533_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_4
  simp only [← c33858, ← c33859, ← c33860] at e_533_4
  have hr := e_533_4
  linear_combination hr

theorem publicBatchWrapper86_f6912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 23) = a (.wire 27 19) * a (.virt 4958) := by
  have c33861 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.1
  have c33862 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.1
  have c33863 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.1
  have e_533_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_5
  simp only [← c33861, ← c33862, ← c33863] at e_533_5
  have hr := e_533_5
  linear_combination hr

theorem publicBatchWrapper86_f6913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 27) = a (.wire 27 19) * a (.virt 4959) := by
  have c33864 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.1
  have c33865 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.1
  have c33866 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_533_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_6
  simp only [← c33864, ← c33865, ← c33866] at e_533_6
  have hr := e_533_6
  linear_combination hr

theorem publicBatchWrapper86_f6914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 31) = a (.wire 27 19) * a (.virt 4960) := by
  have c33867 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33868 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33869 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_7
  simp only [← c33867, ← c33868, ← c33869] at e_533_7
  have hr := e_533_7
  linear_combination hr

theorem publicBatchWrapper86_f6915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 35) = a (.wire 27 19) * a (.virt 4961) := by
  have c33870 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33871 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33872 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_8
  simp only [← c33870, ← c33871, ← c33872] at e_533_8
  have hr := e_533_8
  linear_combination hr

theorem publicBatchWrapper86_f6916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 39) = a (.wire 27 19) * a (.virt 4962) := by
  have c33873 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33874 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33875 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_9
  simp only [← c33873, ← c33874, ← c33875] at e_533_9
  have hr := e_533_9
  linear_combination hr

theorem publicBatchWrapper86_f6917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 43) = a (.wire 27 19) * a (.virt 4963) := by
  have c33876 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33877 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33878 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_10
  simp only [← c33876, ← c33877, ← c33878] at e_533_10
  have hr := e_533_10
  linear_combination hr

theorem publicBatchWrapper86_f6918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 47) = a (.wire 27 19) * a (.virt 4964) := by
  have c33879 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33880 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33881 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_11
  simp only [← c33879, ← c33880, ← c33881] at e_533_11
  have hr := e_533_11
  linear_combination hr

theorem publicBatchWrapper86_f6919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 51) = a (.wire 27 19) * a (.virt 4965) := by
  have c33882 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33883 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33884 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_12
  simp only [← c33882, ← c33883, ← c33884] at e_533_12
  have hr := e_533_12
  linear_combination hr

theorem publicBatchWrapper86_f6920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 55) = a (.wire 27 19) * a (.virt 4966) := by
  have c33885 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33886 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33887 := (publicBatchWrapper86_copies1058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_533_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_13
  simp only [← c33885, ← c33886, ← c33887] at e_533_13
  have hr := e_533_13
  linear_combination hr

theorem publicBatchWrapper86_f6921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 59) = a (.wire 27 19) * a (.virt 4967) := by
  have c33888 := (publicBatchWrapper86_copies1059 a h).1
  have c33889 := (publicBatchWrapper86_copies1059 a h).2.1
  have c33890 := (publicBatchWrapper86_copies1059 a h).2.2.1
  have e_533_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_14
  simp only [← c33888, ← c33889, ← c33890] at e_533_14
  have hr := e_533_14
  linear_combination hr

theorem publicBatchWrapper86_f6922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 63) = a (.wire 27 19) * a (.virt 4968) := by
  have c33891 := (publicBatchWrapper86_copies1059 a h).2.2.2.1
  have c33892 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.1
  have c33893 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.1
  have e_533_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_15
  simp only [← c33891, ← c33892, ← c33893] at e_533_15
  have hr := e_533_15
  linear_combination hr

theorem publicBatchWrapper86_f6923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 67) = a (.wire 27 19) * a (.virt 4969) := by
  have c33894 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.1
  have c33895 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.1
  have c33896 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.1
  have e_533_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_16
  simp only [← c33894, ← c33895, ← c33896] at e_533_16
  have hr := e_533_16
  linear_combination hr

theorem publicBatchWrapper86_f6924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 71) = a (.wire 27 55) * a (.virt 5010) := by
  have c33897 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.1
  have c33898 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33899 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_17
  simp only [← c33897, ← c33898, ← c33899] at e_533_17
  have hr := e_533_17
  linear_combination hr

theorem publicBatchWrapper86_f6925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 75) = a (.wire 27 55) * a (.virt 5011) := by
  have c33900 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33901 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33902 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_18
  simp only [← c33900, ← c33901, ← c33902] at e_533_18
  have hr := e_533_18
  linear_combination hr

theorem publicBatchWrapper86_f6926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 533 79) = a (.wire 27 55) * a (.virt 5012) := by
  have c33903 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33904 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33905 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_533_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row533 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_533_19
  simp only [← c33903, ← c33904, ← c33905] at e_533_19
  have hr := e_533_19
  linear_combination hr

theorem publicBatchWrapper86_f6927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 3) = a (.wire 27 55) * a (.virt 5013) := by
  have c33906 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33907 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33908 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_0
  simp only [← c33906, ← c33907, ← c33908] at e_534_0
  have hr := e_534_0
  linear_combination hr

theorem publicBatchWrapper86_f6928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 7) = a (.wire 27 55) * a (.virt 5014) := by
  have c33909 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33910 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33911 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_1
  simp only [← c33909, ← c33910, ← c33911] at e_534_1
  have hr := e_534_1
  linear_combination hr

theorem publicBatchWrapper86_f6929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 11) = a (.wire 27 55) * a (.virt 5015) := by
  have c33912 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33913 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33914 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_2
  simp only [← c33912, ← c33913, ← c33914] at e_534_2
  have hr := e_534_2
  linear_combination hr

theorem publicBatchWrapper86_f6930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 15) = a (.wire 27 55) * a (.virt 5016) := by
  have c33915 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33916 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33917 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_3
  simp only [← c33915, ← c33916, ← c33917] at e_534_3
  have hr := e_534_3
  linear_combination hr

theorem publicBatchWrapper86_f6931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 19) = a (.wire 27 55) * a (.virt 5017) := by
  have c33918 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33919 := (publicBatchWrapper86_copies1059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33920 := (publicBatchWrapper86_copies1060 a h).1
  have e_534_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_4
  simp only [← c33918, ← c33919, ← c33920] at e_534_4
  have hr := e_534_4
  linear_combination hr

theorem publicBatchWrapper86_f6932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 23) = a (.wire 27 55) * a (.virt 5018) := by
  have c33921 := (publicBatchWrapper86_copies1060 a h).2.1
  have c33922 := (publicBatchWrapper86_copies1060 a h).2.2.1
  have c33923 := (publicBatchWrapper86_copies1060 a h).2.2.2.1
  have e_534_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_5
  simp only [← c33921, ← c33922, ← c33923] at e_534_5
  have hr := e_534_5
  linear_combination hr

theorem publicBatchWrapper86_f6933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 27) = a (.wire 27 55) * a (.virt 5019) := by
  have c33924 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.1
  have c33925 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.1
  have c33926 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.1
  have e_534_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_6
  simp only [← c33924, ← c33925, ← c33926] at e_534_6
  have hr := e_534_6
  linear_combination hr

theorem publicBatchWrapper86_f6934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 31) = a (.wire 27 55) * a (.virt 5020) := by
  have c33927 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.1
  have c33928 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.1
  have c33929 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.1
  have e_534_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_7
  simp only [← c33927, ← c33928, ← c33929] at e_534_7
  have hr := e_534_7
  linear_combination hr

theorem publicBatchWrapper86_f6935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 35) = a (.wire 27 55) * a (.virt 5021) := by
  have c33930 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33931 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33932 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_8
  simp only [← c33930, ← c33931, ← c33932] at e_534_8
  have hr := e_534_8
  linear_combination hr

theorem publicBatchWrapper86_f6936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 39) = a (.wire 27 55) * a (.virt 5022) := by
  have c33933 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33934 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33935 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_9
  simp only [← c33933, ← c33934, ← c33935] at e_534_9
  have hr := e_534_9
  linear_combination hr

theorem publicBatchWrapper86_f6937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 43) = a (.wire 27 55) * a (.virt 5023) := by
  have c33936 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33937 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33938 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_10
  simp only [← c33936, ← c33937, ← c33938] at e_534_10
  have hr := e_534_10
  linear_combination hr

theorem publicBatchWrapper86_f6938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 47) = a (.wire 27 55) * a (.virt 5024) := by
  have c33939 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33940 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33941 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_11
  simp only [← c33939, ← c33940, ← c33941] at e_534_11
  have hr := e_534_11
  linear_combination hr

theorem publicBatchWrapper86_f6939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 51) = a (.wire 27 55) * a (.virt 5025) := by
  have c33942 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33943 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33944 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_12
  simp only [← c33942, ← c33943, ← c33944] at e_534_12
  have hr := e_534_12
  linear_combination hr

theorem publicBatchWrapper86_f6940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 55) = a (.wire 27 55) * a (.virt 5026) := by
  have c33945 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33946 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33947 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_13
  simp only [← c33945, ← c33946, ← c33947] at e_534_13
  have hr := e_534_13
  linear_combination hr

theorem publicBatchWrapper86_f6941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 59) = a (.wire 27 55) * a (.virt 5027) := by
  have c33948 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33949 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33950 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_14
  simp only [← c33948, ← c33949, ← c33950] at e_534_14
  have hr := e_534_14
  linear_combination hr

theorem publicBatchWrapper86_f6942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 63) = a (.wire 27 55) * a (.virt 5028) := by
  have c33951 := (publicBatchWrapper86_copies1060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c33952 := (publicBatchWrapper86_copies1061 a h).1
  have c33953 := (publicBatchWrapper86_copies1061 a h).2.1
  have e_534_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_15
  simp only [← c33951, ← c33952, ← c33953] at e_534_15
  have hr := e_534_15
  linear_combination hr

theorem publicBatchWrapper86_f6943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 67) = a (.wire 27 55) * a (.virt 5029) := by
  have c33954 := (publicBatchWrapper86_copies1061 a h).2.2.1
  have c33955 := (publicBatchWrapper86_copies1061 a h).2.2.2.1
  have c33956 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.1
  have e_534_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_16
  simp only [← c33954, ← c33955, ← c33956] at e_534_16
  have hr := e_534_16
  linear_combination hr

theorem publicBatchWrapper86_f6944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 71) = a (.wire 27 55) * a (.virt 5030) := by
  have c33957 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.1
  have c33958 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.1
  have c33959 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.1
  have e_534_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_17
  simp only [← c33957, ← c33958, ← c33959] at e_534_17
  have hr := e_534_17
  linear_combination hr

theorem publicBatchWrapper86_f6945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 75) = a (.wire 27 55) * a (.virt 5031) := by
  have c33960 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.1
  have c33961 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.1
  have c33962 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_534_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_18
  simp only [← c33960, ← c33961, ← c33962] at e_534_18
  have hr := e_534_18
  linear_combination hr

theorem publicBatchWrapper86_f6946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 534 79) = a (.wire 27 55) * a (.virt 5032) := by
  have c33963 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c33964 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33965 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_534_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row534 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_534_19
  simp only [← c33963, ← c33964, ← c33965] at e_534_19
  have hr := e_534_19
  linear_combination hr

theorem publicBatchWrapper86_f6947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 3) = a (.wire 27 55) * a (.virt 5033) := by
  have c33966 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33967 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33968 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_0
  simp only [← c33966, ← c33967, ← c33968] at e_535_0
  have hr := e_535_0
  linear_combination hr

theorem publicBatchWrapper86_f6948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 7) = a (.wire 27 55) * a (.virt 5034) := by
  have c33969 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33970 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33971 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_1
  simp only [← c33969, ← c33970, ← c33971] at e_535_1
  have hr := e_535_1
  linear_combination hr

theorem publicBatchWrapper86_f6949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 11) = a (.wire 27 55) * a (.virt 5035) := by
  have c33972 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33973 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33974 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_2
  simp only [← c33972, ← c33973, ← c33974] at e_535_2
  have hr := e_535_2
  linear_combination hr

theorem publicBatchWrapper86_f6950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 15) = a (.wire 27 55) * a (.virt 5036) := by
  have c33975 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33976 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33977 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_3
  simp only [← c33975, ← c33976, ← c33977] at e_535_3
  have hr := e_535_3
  linear_combination hr

theorem publicBatchWrapper86_f6951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 19) = a (.wire 27 55) * a (.virt 5037) := by
  have c33978 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33979 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33980 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_4
  simp only [← c33978, ← c33979, ← c33980] at e_535_4
  have hr := e_535_4
  linear_combination hr

theorem publicBatchWrapper86_f6952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 23) = a (.wire 27 55) * a (.virt 5038) := by
  have c33981 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33982 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33983 := (publicBatchWrapper86_copies1061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_535_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_5
  simp only [← c33981, ← c33982, ← c33983] at e_535_5
  have hr := e_535_5
  linear_combination hr

theorem publicBatchWrapper86_f6953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 27) = a (.wire 27 55) * a (.virt 5039) := by
  have c33984 := (publicBatchWrapper86_copies1062 a h).1
  have c33985 := (publicBatchWrapper86_copies1062 a h).2.1
  have c33986 := (publicBatchWrapper86_copies1062 a h).2.2.1
  have e_535_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_6
  simp only [← c33984, ← c33985, ← c33986] at e_535_6
  have hr := e_535_6
  linear_combination hr

theorem publicBatchWrapper86_f6954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 31) = a (.wire 27 55) * a (.virt 5040) := by
  have c33987 := (publicBatchWrapper86_copies1062 a h).2.2.2.1
  have c33988 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.1
  have c33989 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.1
  have e_535_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_7
  simp only [← c33987, ← c33988, ← c33989] at e_535_7
  have hr := e_535_7
  linear_combination hr

theorem publicBatchWrapper86_f6955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 35) = a (.wire 27 55) * a (.virt 5041) := by
  have c33990 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.1
  have c33991 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.1
  have c33992 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.1
  have e_535_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_8
  simp only [← c33990, ← c33991, ← c33992] at e_535_8
  have hr := e_535_8
  linear_combination hr

theorem publicBatchWrapper86_f6956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 39) = a (.wire 27 55) * a (.virt 5042) := by
  have c33993 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.1
  have c33994 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.1
  have c33995 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_9
  simp only [← c33993, ← c33994, ← c33995] at e_535_9
  have hr := e_535_9
  linear_combination hr

theorem publicBatchWrapper86_f6957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 43) = a (.wire 27 55) * a (.virt 5043) := by
  have c33996 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33997 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c33998 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_10
  simp only [← c33996, ← c33997, ← c33998] at e_535_10
  have hr := e_535_10
  linear_combination hr

theorem publicBatchWrapper86_f6958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 47) = a (.wire 27 55) * a (.virt 5044) := by
  have c33999 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34000 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34001 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_11
  simp only [← c33999, ← c34000, ← c34001] at e_535_11
  have hr := e_535_11
  linear_combination hr

theorem publicBatchWrapper86_f6959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 51) = a (.wire 27 55) * a (.virt 5045) := by
  have c34002 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34003 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34004 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_12
  simp only [← c34002, ← c34003, ← c34004] at e_535_12
  have hr := e_535_12
  linear_combination hr

theorem publicBatchWrapper86_f6960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 55) = a (.wire 27 55) * a (.virt 5046) := by
  have c34005 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34006 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34007 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_13
  simp only [← c34005, ← c34006, ← c34007] at e_535_13
  have hr := e_535_13
  linear_combination hr

theorem publicBatchWrapper86_f6961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 59) = a (.wire 27 55) * a (.virt 5047) := by
  have c34008 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34009 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34010 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_14
  simp only [← c34008, ← c34009, ← c34010] at e_535_14
  have hr := e_535_14
  linear_combination hr

theorem publicBatchWrapper86_f6962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 63) = a (.wire 27 55) * a (.virt 5048) := by
  have c34011 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34012 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34013 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_535_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_15
  simp only [← c34011, ← c34012, ← c34013] at e_535_15
  have hr := e_535_15
  linear_combination hr

theorem publicBatchWrapper86_f6963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 67) = a (.wire 27 55) * a (.virt 5049) := by
  have c34014 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34015 := (publicBatchWrapper86_copies1062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34016 := (publicBatchWrapper86_copies1063 a h).1
  have e_535_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_16
  simp only [← c34014, ← c34015, ← c34016] at e_535_16
  have hr := e_535_16
  linear_combination hr

theorem publicBatchWrapper86_f6964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 71) = a (.wire 27 55) * a (.virt 5050) := by
  have c34017 := (publicBatchWrapper86_copies1063 a h).2.1
  have c34018 := (publicBatchWrapper86_copies1063 a h).2.2.1
  have c34019 := (publicBatchWrapper86_copies1063 a h).2.2.2.1
  have e_535_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_17
  simp only [← c34017, ← c34018, ← c34019] at e_535_17
  have hr := e_535_17
  linear_combination hr

theorem publicBatchWrapper86_f6965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 75) = a (.wire 27 55) * a (.virt 5051) := by
  have c34020 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.1
  have c34021 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.1
  have c34022 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.1
  have e_535_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_18
  simp only [← c34020, ← c34021, ← c34022] at e_535_18
  have hr := e_535_18
  linear_combination hr

theorem publicBatchWrapper86_f6966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 535 79) = a (.wire 27 55) * a (.virt 5052) := by
  have c34023 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.1
  have c34024 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.1
  have c34025 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.1
  have e_535_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row535 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_535_19
  simp only [← c34023, ← c34024, ← c34025] at e_535_19
  have hr := e_535_19
  linear_combination hr

theorem publicBatchWrapper86_f6967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 3) = a (.wire 27 55) * a (.virt 5053) := by
  have c34026 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34027 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34028 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_0
  simp only [← c34026, ← c34027, ← c34028] at e_536_0
  have hr := e_536_0
  linear_combination hr

theorem publicBatchWrapper86_f6968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 7) = a (.wire 27 55) * a (.virt 5054) := by
  have c34029 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34030 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34031 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_1
  simp only [← c34029, ← c34030, ← c34031] at e_536_1
  have hr := e_536_1
  linear_combination hr

theorem publicBatchWrapper86_f6969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 11) = a (.wire 27 55) * a (.virt 5055) := by
  have c34032 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34033 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34034 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_2
  simp only [← c34032, ← c34033, ← c34034] at e_536_2
  have hr := e_536_2
  linear_combination hr

theorem publicBatchWrapper86_f6970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 15) = a (.wire 27 55) * a (.virt 5056) := by
  have c34035 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34036 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34037 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_3
  simp only [← c34035, ← c34036, ← c34037] at e_536_3
  have hr := e_536_3
  linear_combination hr

theorem publicBatchWrapper86_f6971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 19) = a (.wire 27 55) * a (.virt 5057) := by
  have c34038 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34039 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34040 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_4
  simp only [← c34038, ← c34039, ← c34040] at e_536_4
  have hr := e_536_4
  linear_combination hr

theorem publicBatchWrapper86_f6972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 23) = a (.wire 27 55) * a (.virt 5058) := by
  have c34041 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34042 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34043 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_5
  simp only [← c34041, ← c34042, ← c34043] at e_536_5
  have hr := e_536_5
  linear_combination hr

theorem publicBatchWrapper86_f6973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 27) = a (.wire 27 55) * a (.virt 5059) := by
  have c34044 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34045 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34046 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_6
  simp only [← c34044, ← c34045, ← c34046] at e_536_6
  have hr := e_536_6
  linear_combination hr

theorem publicBatchWrapper86_f6974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 31) = a (.wire 27 55) * a (.virt 5060) := by
  have c34047 := (publicBatchWrapper86_copies1063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34048 := (publicBatchWrapper86_copies1064 a h).1
  have c34049 := (publicBatchWrapper86_copies1064 a h).2.1
  have e_536_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_7
  simp only [← c34047, ← c34048, ← c34049] at e_536_7
  have hr := e_536_7
  linear_combination hr

theorem publicBatchWrapper86_f6975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 35) = a (.wire 27 55) * a (.virt 5061) := by
  have c34050 := (publicBatchWrapper86_copies1064 a h).2.2.1
  have c34051 := (publicBatchWrapper86_copies1064 a h).2.2.2.1
  have c34052 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.1
  have e_536_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_8
  simp only [← c34050, ← c34051, ← c34052] at e_536_8
  have hr := e_536_8
  linear_combination hr

theorem publicBatchWrapper86_f6976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 39) = a (.wire 27 55) * a (.virt 5062) := by
  have c34053 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.1
  have c34054 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.1
  have c34055 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.1
  have e_536_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_9
  simp only [← c34053, ← c34054, ← c34055] at e_536_9
  have hr := e_536_9
  linear_combination hr

theorem publicBatchWrapper86_f6977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 43) = a (.wire 27 55) * a (.virt 5063) := by
  have c34056 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.1
  have c34057 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.1
  have c34058 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_536_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_10
  simp only [← c34056, ← c34057, ← c34058] at e_536_10
  have hr := e_536_10
  linear_combination hr

theorem publicBatchWrapper86_f6978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 47) = a (.wire 27 55) * a (.virt 5064) := by
  have c34059 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34060 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34061 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_11
  simp only [← c34059, ← c34060, ← c34061] at e_536_11
  have hr := e_536_11
  linear_combination hr

theorem publicBatchWrapper86_f6979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 51) = a (.wire 27 55) * a (.virt 5065) := by
  have c34062 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34063 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34064 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_12
  simp only [← c34062, ← c34063, ← c34064] at e_536_12
  have hr := e_536_12
  linear_combination hr

theorem publicBatchWrapper86_f6980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 55) = a (.wire 27 55) * a (.virt 5066) := by
  have c34065 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34066 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34067 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_13
  simp only [← c34065, ← c34066, ← c34067] at e_536_13
  have hr := e_536_13
  linear_combination hr

theorem publicBatchWrapper86_f6981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 59) = a (.wire 27 55) * a (.virt 5067) := by
  have c34068 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34069 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34070 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_14
  simp only [← c34068, ← c34069, ← c34070] at e_536_14
  have hr := e_536_14
  linear_combination hr

theorem publicBatchWrapper86_f6982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 63) = a (.wire 27 55) * a (.virt 5068) := by
  have c34071 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34072 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34073 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_15
  simp only [← c34071, ← c34072, ← c34073] at e_536_15
  have hr := e_536_15
  linear_combination hr

theorem publicBatchWrapper86_f6983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 67) = a (.wire 27 55) * a (.virt 5069) := by
  have c34074 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34075 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34076 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_536_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_16
  simp only [← c34074, ← c34075, ← c34076] at e_536_16
  have hr := e_536_16
  linear_combination hr

theorem publicBatchWrapper86_f6984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 71) = a (.wire 27 55) * a (.virt 5070) := by
  have c34077 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34078 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34079 := (publicBatchWrapper86_copies1064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_536_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_17
  simp only [← c34077, ← c34078, ← c34079] at e_536_17
  have hr := e_536_17
  linear_combination hr

theorem publicBatchWrapper86_f6985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 75) = a (.wire 27 55) * a (.virt 5071) := by
  have c34080 := (publicBatchWrapper86_copies1065 a h).1
  have c34081 := (publicBatchWrapper86_copies1065 a h).2.1
  have c34082 := (publicBatchWrapper86_copies1065 a h).2.2.1
  have e_536_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_18
  simp only [← c34080, ← c34081, ← c34082] at e_536_18
  have hr := e_536_18
  linear_combination hr

theorem publicBatchWrapper86_f6986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 536 79) = a (.wire 27 55) * a (.virt 5072) := by
  have c34083 := (publicBatchWrapper86_copies1065 a h).2.2.2.1
  have c34084 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.1
  have c34085 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.1
  have e_536_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row536 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_536_19
  simp only [← c34083, ← c34084, ← c34085] at e_536_19
  have hr := e_536_19
  linear_combination hr

theorem publicBatchWrapper86_f6987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 3) = a (.wire 27 55) * a (.virt 5073) := by
  have c34086 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.1
  have c34087 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.1
  have c34088 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.1
  have e_537_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_0
  simp only [← c34086, ← c34087, ← c34088] at e_537_0
  have hr := e_537_0
  linear_combination hr

theorem publicBatchWrapper86_f6988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 7) = a (.wire 27 55) * a (.virt 5074) := by
  have c34089 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.1
  have c34090 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34091 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_1
  simp only [← c34089, ← c34090, ← c34091] at e_537_1
  have hr := e_537_1
  linear_combination hr

theorem publicBatchWrapper86_f6989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 11) = a (.wire 27 55) * a (.virt 5075) := by
  have c34092 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34093 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34094 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_2
  simp only [← c34092, ← c34093, ← c34094] at e_537_2
  have hr := e_537_2
  linear_combination hr

theorem publicBatchWrapper86_f6990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 15) = a (.wire 27 55) * a (.virt 5076) := by
  have c34095 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34096 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34097 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_3
  simp only [← c34095, ← c34096, ← c34097] at e_537_3
  have hr := e_537_3
  linear_combination hr

theorem publicBatchWrapper86_f6991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 19) = a (.wire 27 55) * a (.virt 5077) := by
  have c34098 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34099 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34100 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_4
  simp only [← c34098, ← c34099, ← c34100] at e_537_4
  have hr := e_537_4
  linear_combination hr

theorem publicBatchWrapper86_f6992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 23) = a (.wire 27 55) * a (.virt 5078) := by
  have c34101 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34102 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34103 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_5
  simp only [← c34101, ← c34102, ← c34103] at e_537_5
  have hr := e_537_5
  linear_combination hr

theorem publicBatchWrapper86_f6993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 27) = a (.wire 27 55) * a (.virt 5079) := by
  have c34104 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34105 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34106 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_6
  simp only [← c34104, ← c34105, ← c34106] at e_537_6
  have hr := e_537_6
  linear_combination hr

theorem publicBatchWrapper86_f6994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 31) = a (.wire 27 55) * a (.virt 5080) := by
  have c34107 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34108 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34109 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_7
  simp only [← c34107, ← c34108, ← c34109] at e_537_7
  have hr := e_537_7
  linear_combination hr

theorem publicBatchWrapper86_f6995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 35) = a (.wire 27 55) * a (.virt 5081) := by
  have c34110 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34111 := (publicBatchWrapper86_copies1065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34112 := (publicBatchWrapper86_copies1066 a h).1
  have e_537_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_8
  simp only [← c34110, ← c34111, ← c34112] at e_537_8
  have hr := e_537_8
  linear_combination hr

theorem publicBatchWrapper86_f6996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 39) = a (.wire 27 55) * a (.virt 5082) := by
  have c34113 := (publicBatchWrapper86_copies1066 a h).2.1
  have c34114 := (publicBatchWrapper86_copies1066 a h).2.2.1
  have c34115 := (publicBatchWrapper86_copies1066 a h).2.2.2.1
  have e_537_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_9
  simp only [← c34113, ← c34114, ← c34115] at e_537_9
  have hr := e_537_9
  linear_combination hr

theorem publicBatchWrapper86_f6997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 43) = a (.wire 27 55) * a (.virt 5083) := by
  have c34116 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.1
  have c34117 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.1
  have c34118 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.1
  have e_537_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_10
  simp only [← c34116, ← c34117, ← c34118] at e_537_10
  have hr := e_537_10
  linear_combination hr

theorem publicBatchWrapper86_f6998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 47) = a (.wire 27 55) * a (.virt 5084) := by
  have c34119 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.1
  have c34120 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.1
  have c34121 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.1
  have e_537_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_11
  simp only [← c34119, ← c34120, ← c34121] at e_537_11
  have hr := e_537_11
  linear_combination hr

theorem publicBatchWrapper86_f6999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 51) = a (.wire 27 55) * a (.virt 5085) := by
  have c34122 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34123 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34124 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_12
  simp only [← c34122, ← c34123, ← c34124] at e_537_12
  have hr := e_537_12
  linear_combination hr

theorem publicBatchWrapper86_f7000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 55) = a (.wire 27 55) * a (.virt 5086) := by
  have c34125 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34126 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34127 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_13
  simp only [← c34125, ← c34126, ← c34127] at e_537_13
  have hr := e_537_13
  linear_combination hr

theorem publicBatchWrapper86_f7001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 59) = a (.wire 27 55) * a (.virt 5087) := by
  have c34128 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34129 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34130 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_14
  simp only [← c34128, ← c34129, ← c34130] at e_537_14
  have hr := e_537_14
  linear_combination hr

theorem publicBatchWrapper86_f7002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 63) = a (.wire 27 55) * a (.virt 5088) := by
  have c34131 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34132 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34133 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_15
  simp only [← c34131, ← c34132, ← c34133] at e_537_15
  have hr := e_537_15
  linear_combination hr

theorem publicBatchWrapper86_f7003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 67) = a (.wire 27 55) * a (.virt 5089) := by
  have c34134 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34135 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34136 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_16
  simp only [← c34134, ← c34135, ← c34136] at e_537_16
  have hr := e_537_16
  linear_combination hr

theorem publicBatchWrapper86_f7004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 71) = a (.wire 27 55) * a (.virt 5090) := by
  have c34137 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34138 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34139 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_17
  simp only [← c34137, ← c34138, ← c34139] at e_537_17
  have hr := e_537_17
  linear_combination hr

theorem publicBatchWrapper86_f7005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 75) = a (.wire 27 55) * a (.virt 5091) := by
  have c34140 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34141 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34142 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_537_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_18
  simp only [← c34140, ← c34141, ← c34142] at e_537_18
  have hr := e_537_18
  linear_combination hr

theorem publicBatchWrapper86_f7006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 537 79) = a (.wire 27 55) * a (.virt 5092) := by
  have c34143 := (publicBatchWrapper86_copies1066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34144 := (publicBatchWrapper86_copies1067 a h).1
  have c34145 := (publicBatchWrapper86_copies1067 a h).2.1
  have e_537_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row537 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_537_19
  simp only [← c34143, ← c34144, ← c34145] at e_537_19
  have hr := e_537_19
  linear_combination hr

theorem publicBatchWrapper86_f7007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 3) = a (.wire 27 55) * a (.virt 5093) := by
  have c34146 := (publicBatchWrapper86_copies1067 a h).2.2.1
  have c34147 := (publicBatchWrapper86_copies1067 a h).2.2.2.1
  have c34148 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.1
  have e_538_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_0
  simp only [← c34146, ← c34147, ← c34148] at e_538_0
  have hr := e_538_0
  linear_combination hr

theorem publicBatchWrapper86_f7008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 7) = a (.wire 27 55) * a (.virt 5094) := by
  have c34149 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.1
  have c34150 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.1
  have c34151 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.1
  have e_538_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_1
  simp only [← c34149, ← c34150, ← c34151] at e_538_1
  have hr := e_538_1
  linear_combination hr

theorem publicBatchWrapper86_f7009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 11) = a (.wire 27 55) * a (.virt 5095) := by
  have c34152 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.1
  have c34153 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.1
  have c34154 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_538_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_2
  simp only [← c34152, ← c34153, ← c34154] at e_538_2
  have hr := e_538_2
  linear_combination hr

theorem publicBatchWrapper86_f7010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 15) = a (.wire 27 55) * a (.virt 5096) := by
  have c34155 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34156 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34157 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_3
  simp only [← c34155, ← c34156, ← c34157] at e_538_3
  have hr := e_538_3
  linear_combination hr

theorem publicBatchWrapper86_f7011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 19) = a (.wire 27 55) * a (.virt 5097) := by
  have c34158 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34159 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34160 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_4
  simp only [← c34158, ← c34159, ← c34160] at e_538_4
  have hr := e_538_4
  linear_combination hr

theorem publicBatchWrapper86_f7012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 23) = a (.wire 27 55) * a (.virt 5098) := by
  have c34161 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34162 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34163 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_5
  simp only [← c34161, ← c34162, ← c34163] at e_538_5
  have hr := e_538_5
  linear_combination hr

theorem publicBatchWrapper86_f7013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 27) = a (.wire 27 55) * a (.virt 5099) := by
  have c34164 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34165 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34166 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_6
  simp only [← c34164, ← c34165, ← c34166] at e_538_6
  have hr := e_538_6
  linear_combination hr

theorem publicBatchWrapper86_f7014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 31) = a (.wire 27 55) * a (.virt 5100) := by
  have c34167 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34168 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34169 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_7
  simp only [← c34167, ← c34168, ← c34169] at e_538_7
  have hr := e_538_7
  linear_combination hr

theorem publicBatchWrapper86_f7015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 35) = a (.wire 27 55) * a (.virt 5101) := by
  have c34170 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34171 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34172 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_8
  simp only [← c34170, ← c34171, ← c34172] at e_538_8
  have hr := e_538_8
  linear_combination hr

theorem publicBatchWrapper86_f7016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 39) = a (.wire 27 55) * a (.virt 5102) := by
  have c34173 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34174 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34175 := (publicBatchWrapper86_copies1067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_538_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_9
  simp only [← c34173, ← c34174, ← c34175] at e_538_9
  have hr := e_538_9
  linear_combination hr

theorem publicBatchWrapper86_f7017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 43) = a (.wire 27 55) * a (.virt 5103) := by
  have c34176 := (publicBatchWrapper86_copies1068 a h).1
  have c34177 := (publicBatchWrapper86_copies1068 a h).2.1
  have c34178 := (publicBatchWrapper86_copies1068 a h).2.2.1
  have e_538_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_10
  simp only [← c34176, ← c34177, ← c34178] at e_538_10
  have hr := e_538_10
  linear_combination hr

theorem publicBatchWrapper86_f7018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 47) = a (.wire 27 55) * a (.virt 5104) := by
  have c34179 := (publicBatchWrapper86_copies1068 a h).2.2.2.1
  have c34180 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.1
  have c34181 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.1
  have e_538_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_11
  simp only [← c34179, ← c34180, ← c34181] at e_538_11
  have hr := e_538_11
  linear_combination hr

theorem publicBatchWrapper86_f7019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 51) = a (.wire 27 55) * a (.virt 5105) := by
  have c34182 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.1
  have c34183 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.1
  have c34184 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.1
  have e_538_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_12
  simp only [← c34182, ← c34183, ← c34184] at e_538_12
  have hr := e_538_12
  linear_combination hr

theorem publicBatchWrapper86_f7020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 55) = a (.wire 27 55) * a (.virt 5106) := by
  have c34185 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.1
  have c34186 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34187 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_13
  simp only [← c34185, ← c34186, ← c34187] at e_538_13
  have hr := e_538_13
  linear_combination hr

theorem publicBatchWrapper86_f7021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 59) = a (.wire 27 55) * a (.virt 5107) := by
  have c34188 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34189 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34190 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_14
  simp only [← c34188, ← c34189, ← c34190] at e_538_14
  have hr := e_538_14
  linear_combination hr

theorem publicBatchWrapper86_f7022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 63) = a (.wire 27 55) * a (.virt 5108) := by
  have c34191 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34192 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34193 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_15
  simp only [← c34191, ← c34192, ← c34193] at e_538_15
  have hr := e_538_15
  linear_combination hr

theorem publicBatchWrapper86_f7023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 67) = a (.wire 27 55) * a (.virt 5109) := by
  have c34194 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34195 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34196 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_16
  simp only [← c34194, ← c34195, ← c34196] at e_538_16
  have hr := e_538_16
  linear_combination hr

theorem publicBatchWrapper86_f7024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 71) = a (.wire 27 55) * a (.virt 5110) := by
  have c34197 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34198 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34199 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_17
  simp only [← c34197, ← c34198, ← c34199] at e_538_17
  have hr := e_538_17
  linear_combination hr

theorem publicBatchWrapper86_f7025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 75) = a (.wire 27 55) * a (.virt 5111) := by
  have c34200 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34201 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34202 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_18
  simp only [← c34200, ← c34201, ← c34202] at e_538_18
  have hr := e_538_18
  linear_combination hr

theorem publicBatchWrapper86_f7026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 538 79) = a (.wire 27 55) * a (.virt 5112) := by
  have c34203 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34204 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34205 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_538_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row538 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_538_19
  simp only [← c34203, ← c34204, ← c34205] at e_538_19
  have hr := e_538_19
  linear_combination hr

theorem publicBatchWrapper86_f7027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 3) = a (.wire 27 55) * a (.virt 5113) := by
  have c34206 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34207 := (publicBatchWrapper86_copies1068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34208 := (publicBatchWrapper86_copies1069 a h).1
  have e_539_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_0
  simp only [← c34206, ← c34207, ← c34208] at e_539_0
  have hr := e_539_0
  linear_combination hr

theorem publicBatchWrapper86_f7028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 7) = a (.wire 27 55) * a (.virt 5114) := by
  have c34209 := (publicBatchWrapper86_copies1069 a h).2.1
  have c34210 := (publicBatchWrapper86_copies1069 a h).2.2.1
  have c34211 := (publicBatchWrapper86_copies1069 a h).2.2.2.1
  have e_539_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_1
  simp only [← c34209, ← c34210, ← c34211] at e_539_1
  have hr := e_539_1
  linear_combination hr

theorem publicBatchWrapper86_f7029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 11) = a (.wire 27 55) * a (.virt 5115) := by
  have c34212 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.1
  have c34213 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.1
  have c34214 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.1
  have e_539_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_2
  simp only [← c34212, ← c34213, ← c34214] at e_539_2
  have hr := e_539_2
  linear_combination hr

theorem publicBatchWrapper86_f7030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 15) = a (.wire 27 55) * a (.virt 5116) := by
  have c34215 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.1
  have c34216 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.1
  have c34217 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.1
  have e_539_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_3
  simp only [← c34215, ← c34216, ← c34217] at e_539_3
  have hr := e_539_3
  linear_combination hr

theorem publicBatchWrapper86_f7031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 19) = a (.wire 27 55) * a (.virt 5117) := by
  have c34218 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34219 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34220 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_4
  simp only [← c34218, ← c34219, ← c34220] at e_539_4
  have hr := e_539_4
  linear_combination hr

theorem publicBatchWrapper86_f7032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 23) = a (.wire 27 55) * a (.virt 5118) := by
  have c34221 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34222 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34223 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_5
  simp only [← c34221, ← c34222, ← c34223] at e_539_5
  have hr := e_539_5
  linear_combination hr

theorem publicBatchWrapper86_f7033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 27) = a (.wire 27 55) * a (.virt 5119) := by
  have c34224 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34225 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34226 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_6
  simp only [← c34224, ← c34225, ← c34226] at e_539_6
  have hr := e_539_6
  linear_combination hr

theorem publicBatchWrapper86_f7034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 31) = a (.wire 27 55) * a (.virt 5120) := by
  have c34227 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34228 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34229 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_7
  simp only [← c34227, ← c34228, ← c34229] at e_539_7
  have hr := e_539_7
  linear_combination hr

theorem publicBatchWrapper86_f7035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 35) = a (.wire 27 55) * a (.virt 5121) := by
  have c34230 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34231 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34232 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_8
  simp only [← c34230, ← c34231, ← c34232] at e_539_8
  have hr := e_539_8
  linear_combination hr

theorem publicBatchWrapper86_f7036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 39) = a (.wire 27 55) * a (.virt 5122) := by
  have c34233 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34234 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34235 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_9
  simp only [← c34233, ← c34234, ← c34235] at e_539_9
  have hr := e_539_9
  linear_combination hr

theorem publicBatchWrapper86_f7037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 43) = a (.wire 27 55) * a (.virt 5123) := by
  have c34236 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34237 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34238 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_10
  simp only [← c34236, ← c34237, ← c34238] at e_539_10
  have hr := e_539_10
  linear_combination hr

theorem publicBatchWrapper86_f7038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 47) = a (.wire 27 55) * a (.virt 5124) := by
  have c34239 := (publicBatchWrapper86_copies1069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34240 := (publicBatchWrapper86_copies1070 a h).1
  have c34241 := (publicBatchWrapper86_copies1070 a h).2.1
  have e_539_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_11
  simp only [← c34239, ← c34240, ← c34241] at e_539_11
  have hr := e_539_11
  linear_combination hr

theorem publicBatchWrapper86_f7039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 51) = a (.wire 27 55) * a (.virt 5125) := by
  have c34242 := (publicBatchWrapper86_copies1070 a h).2.2.1
  have c34243 := (publicBatchWrapper86_copies1070 a h).2.2.2.1
  have c34244 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.1
  have e_539_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_12
  simp only [← c34242, ← c34243, ← c34244] at e_539_12
  have hr := e_539_12
  linear_combination hr

theorem publicBatchWrapper86_f7040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 55) = a (.wire 27 55) * a (.virt 5126) := by
  have c34245 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.1
  have c34246 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.1
  have c34247 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.1
  have e_539_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_13
  simp only [← c34245, ← c34246, ← c34247] at e_539_13
  have hr := e_539_13
  linear_combination hr

theorem publicBatchWrapper86_f7041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 59) = a (.wire 27 55) * a (.virt 5127) := by
  have c34248 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.1
  have c34249 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.1
  have c34250 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_539_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_14
  simp only [← c34248, ← c34249, ← c34250] at e_539_14
  have hr := e_539_14
  linear_combination hr

theorem publicBatchWrapper86_f7042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 63) = a (.wire 27 55) * a (.virt 5128) := by
  have c34251 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34252 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34253 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_15
  simp only [← c34251, ← c34252, ← c34253] at e_539_15
  have hr := e_539_15
  linear_combination hr

theorem publicBatchWrapper86_f7043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 67) = a (.wire 27 55) * a (.virt 5129) := by
  have c34254 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34255 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34256 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_16
  simp only [← c34254, ← c34255, ← c34256] at e_539_16
  have hr := e_539_16
  linear_combination hr

theorem publicBatchWrapper86_f7044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 71) = a (.wire 27 55) * a (.virt 5130) := by
  have c34257 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34258 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34259 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_17
  simp only [← c34257, ← c34258, ← c34259] at e_539_17
  have hr := e_539_17
  linear_combination hr

theorem publicBatchWrapper86_f7045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 75) = a (.wire 27 55) * a (.virt 5131) := by
  have c34260 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34261 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34262 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_18
  simp only [← c34260, ← c34261, ← c34262] at e_539_18
  have hr := e_539_18
  linear_combination hr

theorem publicBatchWrapper86_f7046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 539 79) = a (.wire 27 55) * a (.virt 5132) := by
  have c34263 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34264 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34265 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_539_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row539 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_539_19
  simp only [← c34263, ← c34264, ← c34265] at e_539_19
  have hr := e_539_19
  linear_combination hr

theorem publicBatchWrapper86_f7047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 3) = a (.wire 27 55) * a (.virt 5133) := by
  have c34266 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34267 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34268 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_0
  simp only [← c34266, ← c34267, ← c34268] at e_540_0
  have hr := e_540_0
  linear_combination hr

theorem publicBatchWrapper86_f7048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 7) = a (.wire 27 55) * a (.virt 5134) := by
  have c34269 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34270 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34271 := (publicBatchWrapper86_copies1070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_540_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_1
  simp only [← c34269, ← c34270, ← c34271] at e_540_1
  have hr := e_540_1
  linear_combination hr

theorem publicBatchWrapper86_f7049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 11) = a (.wire 27 55) * a (.virt 5135) := by
  have c34272 := (publicBatchWrapper86_copies1071 a h).1
  have c34273 := (publicBatchWrapper86_copies1071 a h).2.1
  have c34274 := (publicBatchWrapper86_copies1071 a h).2.2.1
  have e_540_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_2
  simp only [← c34272, ← c34273, ← c34274] at e_540_2
  have hr := e_540_2
  linear_combination hr

theorem publicBatchWrapper86_f7050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 15) = a (.wire 27 55) * a (.virt 5136) := by
  have c34275 := (publicBatchWrapper86_copies1071 a h).2.2.2.1
  have c34276 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.1
  have c34277 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.1
  have e_540_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_3
  simp only [← c34275, ← c34276, ← c34277] at e_540_3
  have hr := e_540_3
  linear_combination hr

theorem publicBatchWrapper86_f7051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 19) = a (.wire 27 55) * a (.virt 5137) := by
  have c34278 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.1
  have c34279 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.1
  have c34280 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.1
  have e_540_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_4
  simp only [← c34278, ← c34279, ← c34280] at e_540_4
  have hr := e_540_4
  linear_combination hr

theorem publicBatchWrapper86_f7052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 23) = a (.wire 27 55) * a (.virt 5138) := by
  have c34281 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.1
  have c34282 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34283 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_5
  simp only [← c34281, ← c34282, ← c34283] at e_540_5
  have hr := e_540_5
  linear_combination hr

theorem publicBatchWrapper86_f7053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 27) = a (.wire 27 55) * a (.virt 5139) := by
  have c34284 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34285 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34286 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_6
  simp only [← c34284, ← c34285, ← c34286] at e_540_6
  have hr := e_540_6
  linear_combination hr

theorem publicBatchWrapper86_f7054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 31) = a (.wire 27 55) * a (.virt 5140) := by
  have c34287 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34288 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34289 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_7
  simp only [← c34287, ← c34288, ← c34289] at e_540_7
  have hr := e_540_7
  linear_combination hr

theorem publicBatchWrapper86_f7055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 35) = a (.wire 27 55) * a (.virt 5141) := by
  have c34290 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34291 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34292 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_8
  simp only [← c34290, ← c34291, ← c34292] at e_540_8
  have hr := e_540_8
  linear_combination hr

theorem publicBatchWrapper86_f7056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 39) = a (.wire 27 55) * a (.virt 5142) := by
  have c34293 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34294 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34295 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_9
  simp only [← c34293, ← c34294, ← c34295] at e_540_9
  have hr := e_540_9
  linear_combination hr

theorem publicBatchWrapper86_f7057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 43) = a (.wire 27 55) * a (.virt 5143) := by
  have c34296 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34297 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34298 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_10
  simp only [← c34296, ← c34297, ← c34298] at e_540_10
  have hr := e_540_10
  linear_combination hr

theorem publicBatchWrapper86_f7058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 47) = a (.wire 27 55) * a (.virt 5144) := by
  have c34299 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34300 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34301 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_11
  simp only [← c34299, ← c34300, ← c34301] at e_540_11
  have hr := e_540_11
  linear_combination hr

theorem publicBatchWrapper86_f7059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 51) = a (.wire 27 55) * a (.virt 5145) := by
  have c34302 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34303 := (publicBatchWrapper86_copies1071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34304 := (publicBatchWrapper86_copies1072 a h).1
  have e_540_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_12
  simp only [← c34302, ← c34303, ← c34304] at e_540_12
  have hr := e_540_12
  linear_combination hr

theorem publicBatchWrapper86_f7060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 55) = a (.wire 27 55) * a (.virt 5146) := by
  have c34305 := (publicBatchWrapper86_copies1072 a h).2.1
  have c34306 := (publicBatchWrapper86_copies1072 a h).2.2.1
  have c34307 := (publicBatchWrapper86_copies1072 a h).2.2.2.1
  have e_540_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_13
  simp only [← c34305, ← c34306, ← c34307] at e_540_13
  have hr := e_540_13
  linear_combination hr

theorem publicBatchWrapper86_f7061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 59) = a (.wire 27 55) * a (.virt 5147) := by
  have c34308 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.1
  have c34309 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.1
  have c34310 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.1
  have e_540_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_14
  simp only [← c34308, ← c34309, ← c34310] at e_540_14
  have hr := e_540_14
  linear_combination hr

theorem publicBatchWrapper86_f7062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 63) = a (.wire 27 55) * a (.virt 5148) := by
  have c34311 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.1
  have c34312 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.1
  have c34313 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.1
  have e_540_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_15
  simp only [← c34311, ← c34312, ← c34313] at e_540_15
  have hr := e_540_15
  linear_combination hr

theorem publicBatchWrapper86_f7063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 67) = a (.wire 27 55) * a (.virt 5149) := by
  have c34314 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34315 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34316 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_16
  simp only [← c34314, ← c34315, ← c34316] at e_540_16
  have hr := e_540_16
  linear_combination hr

theorem publicBatchWrapper86_f7064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 71) = a (.wire 27 55) * a (.virt 5150) := by
  have c34317 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34318 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34319 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_17
  simp only [← c34317, ← c34318, ← c34319] at e_540_17
  have hr := e_540_17
  linear_combination hr

theorem publicBatchWrapper86_f7065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 75) = a (.wire 27 55) * a (.virt 5151) := by
  have c34320 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34321 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34322 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_18
  simp only [← c34320, ← c34321, ← c34322] at e_540_18
  have hr := e_540_18
  linear_combination hr

theorem publicBatchWrapper86_f7066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 540 79) = a (.wire 27 55) * a (.virt 5152) := by
  have c34323 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34324 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34325 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_540_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row540 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_540_19
  simp only [← c34323, ← c34324, ← c34325] at e_540_19
  have hr := e_540_19
  linear_combination hr

theorem publicBatchWrapper86_f7067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 3) = a (.wire 27 55) * a (.virt 5153) := by
  have c34326 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34327 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34328 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_0
  simp only [← c34326, ← c34327, ← c34328] at e_541_0
  have hr := e_541_0
  linear_combination hr

theorem publicBatchWrapper86_f7068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 7) = a (.wire 27 55) * a (.virt 5154) := by
  have c34329 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34330 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34331 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_1
  simp only [← c34329, ← c34330, ← c34331] at e_541_1
  have hr := e_541_1
  linear_combination hr

theorem publicBatchWrapper86_f7069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 11) = a (.wire 27 55) * a (.virt 5155) := by
  have c34332 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34333 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34334 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_2
  simp only [← c34332, ← c34333, ← c34334] at e_541_2
  have hr := e_541_2
  linear_combination hr

theorem publicBatchWrapper86_f7070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 15) = a (.wire 27 55) * a (.virt 5156) := by
  have c34335 := (publicBatchWrapper86_copies1072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34336 := (publicBatchWrapper86_copies1073 a h).1
  have c34337 := (publicBatchWrapper86_copies1073 a h).2.1
  have e_541_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_3
  simp only [← c34335, ← c34336, ← c34337] at e_541_3
  have hr := e_541_3
  linear_combination hr

theorem publicBatchWrapper86_f7071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 19) = a (.wire 27 55) * a (.virt 5157) := by
  have c34338 := (publicBatchWrapper86_copies1073 a h).2.2.1
  have c34339 := (publicBatchWrapper86_copies1073 a h).2.2.2.1
  have c34340 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.1
  have e_541_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_4
  simp only [← c34338, ← c34339, ← c34340] at e_541_4
  have hr := e_541_4
  linear_combination hr

theorem publicBatchWrapper86_f7072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 23) = a (.wire 27 55) * a (.virt 5158) := by
  have c34341 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.1
  have c34342 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.1
  have c34343 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.1
  have e_541_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_5
  simp only [← c34341, ← c34342, ← c34343] at e_541_5
  have hr := e_541_5
  linear_combination hr

theorem publicBatchWrapper86_f7073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 27) = a (.wire 27 55) * a (.virt 5159) := by
  have c34344 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.1
  have c34345 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.1
  have c34346 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_541_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_6
  simp only [← c34344, ← c34345, ← c34346] at e_541_6
  have hr := e_541_6
  linear_combination hr

theorem publicBatchWrapper86_f7074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 31) = a (.wire 27 55) * a (.virt 5160) := by
  have c34347 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34348 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34349 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_7
  simp only [← c34347, ← c34348, ← c34349] at e_541_7
  have hr := e_541_7
  linear_combination hr

theorem publicBatchWrapper86_f7075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 35) = a (.wire 27 55) * a (.virt 5161) := by
  have c34350 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34351 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34352 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_8
  simp only [← c34350, ← c34351, ← c34352] at e_541_8
  have hr := e_541_8
  linear_combination hr

theorem publicBatchWrapper86_f7076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 39) = a (.wire 27 55) * a (.virt 5162) := by
  have c34353 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34354 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34355 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_9
  simp only [← c34353, ← c34354, ← c34355] at e_541_9
  have hr := e_541_9
  linear_combination hr

theorem publicBatchWrapper86_f7077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 43) = a (.wire 27 55) * a (.virt 5163) := by
  have c34356 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34357 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34358 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_10
  simp only [← c34356, ← c34357, ← c34358] at e_541_10
  have hr := e_541_10
  linear_combination hr

theorem publicBatchWrapper86_f7078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 47) = a (.wire 27 55) * a (.virt 5164) := by
  have c34359 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34360 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34361 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_11
  simp only [← c34359, ← c34360, ← c34361] at e_541_11
  have hr := e_541_11
  linear_combination hr

theorem publicBatchWrapper86_f7079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 51) = a (.wire 27 55) * a (.virt 5165) := by
  have c34362 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34363 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34364 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_12
  simp only [← c34362, ← c34363, ← c34364] at e_541_12
  have hr := e_541_12
  linear_combination hr

theorem publicBatchWrapper86_f7080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 55) = a (.wire 27 55) * a (.virt 5166) := by
  have c34365 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34366 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34367 := (publicBatchWrapper86_copies1073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_541_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_13
  simp only [← c34365, ← c34366, ← c34367] at e_541_13
  have hr := e_541_13
  linear_combination hr

theorem publicBatchWrapper86_f7081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 59) = a (.wire 27 55) * a (.virt 5167) := by
  have c34368 := (publicBatchWrapper86_copies1074 a h).1
  have c34369 := (publicBatchWrapper86_copies1074 a h).2.1
  have c34370 := (publicBatchWrapper86_copies1074 a h).2.2.1
  have e_541_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_14
  simp only [← c34368, ← c34369, ← c34370] at e_541_14
  have hr := e_541_14
  linear_combination hr

theorem publicBatchWrapper86_f7082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 63) = a (.wire 27 55) * a (.virt 5168) := by
  have c34371 := (publicBatchWrapper86_copies1074 a h).2.2.2.1
  have c34372 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.1
  have c34373 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.1
  have e_541_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_15
  simp only [← c34371, ← c34372, ← c34373] at e_541_15
  have hr := e_541_15
  linear_combination hr

theorem publicBatchWrapper86_f7083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 67) = a (.wire 27 55) * a (.virt 5169) := by
  have c34374 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.1
  have c34375 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.1
  have c34376 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.1
  have e_541_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_16
  simp only [← c34374, ← c34375, ← c34376] at e_541_16
  have hr := e_541_16
  linear_combination hr

theorem publicBatchWrapper86_f7084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 71) = a (.wire 29 11) * a (.virt 5210) := by
  have c34377 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.1
  have c34378 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34379 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_17
  simp only [← c34377, ← c34378, ← c34379] at e_541_17
  have hr := e_541_17
  linear_combination hr

theorem publicBatchWrapper86_f7085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 75) = a (.wire 29 11) * a (.virt 5211) := by
  have c34380 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34381 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34382 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_18
  simp only [← c34380, ← c34381, ← c34382] at e_541_18
  have hr := e_541_18
  linear_combination hr

theorem publicBatchWrapper86_f7086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 541 79) = a (.wire 29 11) * a (.virt 5212) := by
  have c34383 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34384 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34385 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_541_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row541 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_541_19
  simp only [← c34383, ← c34384, ← c34385] at e_541_19
  have hr := e_541_19
  linear_combination hr

theorem publicBatchWrapper86_f7087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 3) = a (.wire 29 11) * a (.virt 5213) := by
  have c34386 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34387 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34388 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_0
  simp only [← c34386, ← c34387, ← c34388] at e_542_0
  have hr := e_542_0
  linear_combination hr

theorem publicBatchWrapper86_f7088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 7) = a (.wire 29 11) * a (.virt 5214) := by
  have c34389 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34390 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34391 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_1
  simp only [← c34389, ← c34390, ← c34391] at e_542_1
  have hr := e_542_1
  linear_combination hr

theorem publicBatchWrapper86_f7089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 11) = a (.wire 29 11) * a (.virt 5215) := by
  have c34392 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34393 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34394 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_2
  simp only [← c34392, ← c34393, ← c34394] at e_542_2
  have hr := e_542_2
  linear_combination hr

theorem publicBatchWrapper86_f7090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 15) = a (.wire 29 11) * a (.virt 5216) := by
  have c34395 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34396 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34397 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_3
  simp only [← c34395, ← c34396, ← c34397] at e_542_3
  have hr := e_542_3
  linear_combination hr

theorem publicBatchWrapper86_f7091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 19) = a (.wire 29 11) * a (.virt 5217) := by
  have c34398 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34399 := (publicBatchWrapper86_copies1074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34400 := (publicBatchWrapper86_copies1075 a h).1
  have e_542_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_4
  simp only [← c34398, ← c34399, ← c34400] at e_542_4
  have hr := e_542_4
  linear_combination hr

theorem publicBatchWrapper86_f7092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 23) = a (.wire 29 11) * a (.virt 5218) := by
  have c34401 := (publicBatchWrapper86_copies1075 a h).2.1
  have c34402 := (publicBatchWrapper86_copies1075 a h).2.2.1
  have c34403 := (publicBatchWrapper86_copies1075 a h).2.2.2.1
  have e_542_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_5
  simp only [← c34401, ← c34402, ← c34403] at e_542_5
  have hr := e_542_5
  linear_combination hr

theorem publicBatchWrapper86_f7093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 27) = a (.wire 29 11) * a (.virt 5219) := by
  have c34404 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.1
  have c34405 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.1
  have c34406 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.1
  have e_542_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_6
  simp only [← c34404, ← c34405, ← c34406] at e_542_6
  have hr := e_542_6
  linear_combination hr

theorem publicBatchWrapper86_f7094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 31) = a (.wire 29 11) * a (.virt 5220) := by
  have c34407 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.1
  have c34408 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.1
  have c34409 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.1
  have e_542_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_7
  simp only [← c34407, ← c34408, ← c34409] at e_542_7
  have hr := e_542_7
  linear_combination hr

theorem publicBatchWrapper86_f7095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 35) = a (.wire 29 11) * a (.virt 5221) := by
  have c34410 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34411 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34412 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_8
  simp only [← c34410, ← c34411, ← c34412] at e_542_8
  have hr := e_542_8
  linear_combination hr

theorem publicBatchWrapper86_f7096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 39) = a (.wire 29 11) * a (.virt 5222) := by
  have c34413 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34414 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34415 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_9
  simp only [← c34413, ← c34414, ← c34415] at e_542_9
  have hr := e_542_9
  linear_combination hr

theorem publicBatchWrapper86_f7097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 43) = a (.wire 29 11) * a (.virt 5223) := by
  have c34416 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34417 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34418 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_10
  simp only [← c34416, ← c34417, ← c34418] at e_542_10
  have hr := e_542_10
  linear_combination hr

theorem publicBatchWrapper86_f7098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 47) = a (.wire 29 11) * a (.virt 5224) := by
  have c34419 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34420 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34421 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_11
  simp only [← c34419, ← c34420, ← c34421] at e_542_11
  have hr := e_542_11
  linear_combination hr

theorem publicBatchWrapper86_f7099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 51) = a (.wire 29 11) * a (.virt 5225) := by
  have c34422 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34423 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34424 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_12
  simp only [← c34422, ← c34423, ← c34424] at e_542_12
  have hr := e_542_12
  linear_combination hr

theorem publicBatchWrapper86_f7100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 55) = a (.wire 29 11) * a (.virt 5226) := by
  have c34425 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34426 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34427 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_13
  simp only [← c34425, ← c34426, ← c34427] at e_542_13
  have hr := e_542_13
  linear_combination hr

theorem publicBatchWrapper86_f7101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 59) = a (.wire 29 11) * a (.virt 5227) := by
  have c34428 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34429 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34430 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_14
  simp only [← c34428, ← c34429, ← c34430] at e_542_14
  have hr := e_542_14
  linear_combination hr

theorem publicBatchWrapper86_f7102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 63) = a (.wire 29 11) * a (.virt 5228) := by
  have c34431 := (publicBatchWrapper86_copies1075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34432 := (publicBatchWrapper86_copies1076 a h).1
  have c34433 := (publicBatchWrapper86_copies1076 a h).2.1
  have e_542_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_15
  simp only [← c34431, ← c34432, ← c34433] at e_542_15
  have hr := e_542_15
  linear_combination hr

theorem publicBatchWrapper86_f7103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 67) = a (.wire 29 11) * a (.virt 5229) := by
  have c34434 := (publicBatchWrapper86_copies1076 a h).2.2.1
  have c34435 := (publicBatchWrapper86_copies1076 a h).2.2.2.1
  have c34436 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.1
  have e_542_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_16
  simp only [← c34434, ← c34435, ← c34436] at e_542_16
  have hr := e_542_16
  linear_combination hr

theorem publicBatchWrapper86_f7104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 71) = a (.wire 29 11) * a (.virt 5230) := by
  have c34437 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.1
  have c34438 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.1
  have c34439 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.1
  have e_542_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_17
  simp only [← c34437, ← c34438, ← c34439] at e_542_17
  have hr := e_542_17
  linear_combination hr

theorem publicBatchWrapper86_f7105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 75) = a (.wire 29 11) * a (.virt 5231) := by
  have c34440 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.1
  have c34441 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.1
  have c34442 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_542_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_18
  simp only [← c34440, ← c34441, ← c34442] at e_542_18
  have hr := e_542_18
  linear_combination hr

theorem publicBatchWrapper86_f7106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 542 79) = a (.wire 29 11) * a (.virt 5232) := by
  have c34443 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34444 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34445 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_542_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row542 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_542_19
  simp only [← c34443, ← c34444, ← c34445] at e_542_19
  have hr := e_542_19
  linear_combination hr

theorem publicBatchWrapper86_f7107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 3) = a (.wire 29 11) * a (.virt 5233) := by
  have c34446 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34447 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34448 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_0
  simp only [← c34446, ← c34447, ← c34448] at e_543_0
  have hr := e_543_0
  linear_combination hr

theorem publicBatchWrapper86_f7108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 7) = a (.wire 29 11) * a (.virt 5234) := by
  have c34449 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34450 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34451 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_1
  simp only [← c34449, ← c34450, ← c34451] at e_543_1
  have hr := e_543_1
  linear_combination hr

theorem publicBatchWrapper86_f7109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 11) = a (.wire 29 11) * a (.virt 5235) := by
  have c34452 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34453 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34454 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_2
  simp only [← c34452, ← c34453, ← c34454] at e_543_2
  have hr := e_543_2
  linear_combination hr

theorem publicBatchWrapper86_f7110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 15) = a (.wire 29 11) * a (.virt 5236) := by
  have c34455 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34456 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34457 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_3
  simp only [← c34455, ← c34456, ← c34457] at e_543_3
  have hr := e_543_3
  linear_combination hr

theorem publicBatchWrapper86_f7111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 19) = a (.wire 29 11) * a (.virt 5237) := by
  have c34458 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34459 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34460 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_4
  simp only [← c34458, ← c34459, ← c34460] at e_543_4
  have hr := e_543_4
  linear_combination hr

theorem publicBatchWrapper86_f7112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 23) = a (.wire 29 11) * a (.virt 5238) := by
  have c34461 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34462 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34463 := (publicBatchWrapper86_copies1076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_543_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_5
  simp only [← c34461, ← c34462, ← c34463] at e_543_5
  have hr := e_543_5
  linear_combination hr

theorem publicBatchWrapper86_f7113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 27) = a (.wire 29 11) * a (.virt 5239) := by
  have c34464 := (publicBatchWrapper86_copies1077 a h).1
  have c34465 := (publicBatchWrapper86_copies1077 a h).2.1
  have c34466 := (publicBatchWrapper86_copies1077 a h).2.2.1
  have e_543_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_6
  simp only [← c34464, ← c34465, ← c34466] at e_543_6
  have hr := e_543_6
  linear_combination hr

theorem publicBatchWrapper86_f7114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 31) = a (.wire 29 11) * a (.virt 5240) := by
  have c34467 := (publicBatchWrapper86_copies1077 a h).2.2.2.1
  have c34468 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.1
  have c34469 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.1
  have e_543_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_7
  simp only [← c34467, ← c34468, ← c34469] at e_543_7
  have hr := e_543_7
  linear_combination hr

theorem publicBatchWrapper86_f7115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 35) = a (.wire 29 11) * a (.virt 5241) := by
  have c34470 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.1
  have c34471 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.1
  have c34472 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.1
  have e_543_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_8
  simp only [← c34470, ← c34471, ← c34472] at e_543_8
  have hr := e_543_8
  linear_combination hr

theorem publicBatchWrapper86_f7116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 39) = a (.wire 29 11) * a (.virt 5242) := by
  have c34473 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.1
  have c34474 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34475 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_9
  simp only [← c34473, ← c34474, ← c34475] at e_543_9
  have hr := e_543_9
  linear_combination hr

theorem publicBatchWrapper86_f7117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 43) = a (.wire 29 11) * a (.virt 5243) := by
  have c34476 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34477 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34478 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_10
  simp only [← c34476, ← c34477, ← c34478] at e_543_10
  have hr := e_543_10
  linear_combination hr

theorem publicBatchWrapper86_f7118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 47) = a (.wire 29 11) * a (.virt 5244) := by
  have c34479 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34480 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34481 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_11
  simp only [← c34479, ← c34480, ← c34481] at e_543_11
  have hr := e_543_11
  linear_combination hr

theorem publicBatchWrapper86_f7119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 51) = a (.wire 29 11) * a (.virt 5245) := by
  have c34482 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34483 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34484 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_12
  simp only [← c34482, ← c34483, ← c34484] at e_543_12
  have hr := e_543_12
  linear_combination hr

theorem publicBatchWrapper86_f7120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 55) = a (.wire 29 11) * a (.virt 5246) := by
  have c34485 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34486 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34487 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_13
  simp only [← c34485, ← c34486, ← c34487] at e_543_13
  have hr := e_543_13
  linear_combination hr

theorem publicBatchWrapper86_f7121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 59) = a (.wire 29 11) * a (.virt 5247) := by
  have c34488 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34489 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34490 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_14
  simp only [← c34488, ← c34489, ← c34490] at e_543_14
  have hr := e_543_14
  linear_combination hr

theorem publicBatchWrapper86_f7122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 63) = a (.wire 29 11) * a (.virt 5248) := by
  have c34491 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34492 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34493 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_543_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_15
  simp only [← c34491, ← c34492, ← c34493] at e_543_15
  have hr := e_543_15
  linear_combination hr

theorem publicBatchWrapper86_f7123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 67) = a (.wire 29 11) * a (.virt 5249) := by
  have c34494 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34495 := (publicBatchWrapper86_copies1077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34496 := (publicBatchWrapper86_copies1078 a h).1
  have e_543_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_16
  simp only [← c34494, ← c34495, ← c34496] at e_543_16
  have hr := e_543_16
  linear_combination hr

theorem publicBatchWrapper86_f7124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 71) = a (.wire 29 11) * a (.virt 5250) := by
  have c34497 := (publicBatchWrapper86_copies1078 a h).2.1
  have c34498 := (publicBatchWrapper86_copies1078 a h).2.2.1
  have c34499 := (publicBatchWrapper86_copies1078 a h).2.2.2.1
  have e_543_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_17
  simp only [← c34497, ← c34498, ← c34499] at e_543_17
  have hr := e_543_17
  linear_combination hr

theorem publicBatchWrapper86_f7125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 75) = a (.wire 29 11) * a (.virt 5251) := by
  have c34500 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.1
  have c34501 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.1
  have c34502 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.1
  have e_543_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_18
  simp only [← c34500, ← c34501, ← c34502] at e_543_18
  have hr := e_543_18
  linear_combination hr

theorem publicBatchWrapper86_f7126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 543 79) = a (.wire 29 11) * a (.virt 5252) := by
  have c34503 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.1
  have c34504 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.1
  have c34505 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.1
  have e_543_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row543 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_543_19
  simp only [← c34503, ← c34504, ← c34505] at e_543_19
  have hr := e_543_19
  linear_combination hr

theorem publicBatchWrapper86_f7127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 3) = a (.wire 29 11) * a (.virt 5253) := by
  have c34506 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34507 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34508 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_0
  simp only [← c34506, ← c34507, ← c34508] at e_544_0
  have hr := e_544_0
  linear_combination hr

theorem publicBatchWrapper86_f7128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 7) = a (.wire 29 11) * a (.virt 5254) := by
  have c34509 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34510 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34511 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_1
  simp only [← c34509, ← c34510, ← c34511] at e_544_1
  have hr := e_544_1
  linear_combination hr

theorem publicBatchWrapper86_f7129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 11) = a (.wire 29 11) * a (.virt 5255) := by
  have c34512 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34513 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34514 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_2
  simp only [← c34512, ← c34513, ← c34514] at e_544_2
  have hr := e_544_2
  linear_combination hr

theorem publicBatchWrapper86_f7130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 15) = a (.wire 29 11) * a (.virt 5256) := by
  have c34515 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34516 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34517 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_3
  simp only [← c34515, ← c34516, ← c34517] at e_544_3
  have hr := e_544_3
  linear_combination hr

theorem publicBatchWrapper86_f7131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 19) = a (.wire 29 11) * a (.virt 5257) := by
  have c34518 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34519 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34520 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_4
  simp only [← c34518, ← c34519, ← c34520] at e_544_4
  have hr := e_544_4
  linear_combination hr

theorem publicBatchWrapper86_f7132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 23) = a (.wire 29 11) * a (.virt 5258) := by
  have c34521 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34522 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34523 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_5
  simp only [← c34521, ← c34522, ← c34523] at e_544_5
  have hr := e_544_5
  linear_combination hr

theorem publicBatchWrapper86_f7133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 27) = a (.wire 29 11) * a (.virt 5259) := by
  have c34524 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34525 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34526 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_6
  simp only [← c34524, ← c34525, ← c34526] at e_544_6
  have hr := e_544_6
  linear_combination hr

theorem publicBatchWrapper86_f7134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 31) = a (.wire 29 11) * a (.virt 5260) := by
  have c34527 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34528 := (publicBatchWrapper86_copies1079 a h).1
  have c34529 := (publicBatchWrapper86_copies1079 a h).2.1
  have e_544_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_7
  simp only [← c34527, ← c34528, ← c34529] at e_544_7
  have hr := e_544_7
  linear_combination hr

theorem publicBatchWrapper86_f7135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 35) = a (.wire 29 11) * a (.virt 5261) := by
  have c34530 := (publicBatchWrapper86_copies1079 a h).2.2.1
  have c34531 := (publicBatchWrapper86_copies1079 a h).2.2.2.1
  have c34532 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.1
  have e_544_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_8
  simp only [← c34530, ← c34531, ← c34532] at e_544_8
  have hr := e_544_8
  linear_combination hr

theorem publicBatchWrapper86_f7136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 39) = a (.wire 29 11) * a (.virt 5262) := by
  have c34533 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.1
  have c34534 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.1
  have c34535 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.1
  have e_544_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_9
  simp only [← c34533, ← c34534, ← c34535] at e_544_9
  have hr := e_544_9
  linear_combination hr

theorem publicBatchWrapper86_f7137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 43) = a (.wire 29 11) * a (.virt 5263) := by
  have c34536 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.1
  have c34537 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.1
  have c34538 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_544_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_10
  simp only [← c34536, ← c34537, ← c34538] at e_544_10
  have hr := e_544_10
  linear_combination hr

theorem publicBatchWrapper86_f7138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 47) = a (.wire 29 11) * a (.virt 5264) := by
  have c34539 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34540 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34541 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_11
  simp only [← c34539, ← c34540, ← c34541] at e_544_11
  have hr := e_544_11
  linear_combination hr

theorem publicBatchWrapper86_f7139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 51) = a (.wire 29 11) * a (.virt 5265) := by
  have c34542 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34543 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34544 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_12
  simp only [← c34542, ← c34543, ← c34544] at e_544_12
  have hr := e_544_12
  linear_combination hr

theorem publicBatchWrapper86_f7140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 55) = a (.wire 29 11) * a (.virt 5266) := by
  have c34545 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34546 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34547 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_13
  simp only [← c34545, ← c34546, ← c34547] at e_544_13
  have hr := e_544_13
  linear_combination hr

theorem publicBatchWrapper86_f7141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 59) = a (.wire 29 11) * a (.virt 5267) := by
  have c34548 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34549 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34550 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_14
  simp only [← c34548, ← c34549, ← c34550] at e_544_14
  have hr := e_544_14
  linear_combination hr

theorem publicBatchWrapper86_f7142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 63) = a (.wire 29 11) * a (.virt 5268) := by
  have c34551 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34552 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34553 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_15
  simp only [← c34551, ← c34552, ← c34553] at e_544_15
  have hr := e_544_15
  linear_combination hr

theorem publicBatchWrapper86_f7143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 67) = a (.wire 29 11) * a (.virt 5269) := by
  have c34554 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34555 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34556 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_544_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_16
  simp only [← c34554, ← c34555, ← c34556] at e_544_16
  have hr := e_544_16
  linear_combination hr

theorem publicBatchWrapper86_f7144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 71) = a (.wire 29 11) * a (.virt 5270) := by
  have c34557 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34558 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34559 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_544_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_17
  simp only [← c34557, ← c34558, ← c34559] at e_544_17
  have hr := e_544_17
  linear_combination hr

theorem publicBatchWrapper86_f7145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 75) = a (.wire 29 11) * a (.virt 5271) := by
  have c34560 := (publicBatchWrapper86_copies1080 a h).1
  have c34561 := (publicBatchWrapper86_copies1080 a h).2.1
  have c34562 := (publicBatchWrapper86_copies1080 a h).2.2.1
  have e_544_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_18
  simp only [← c34560, ← c34561, ← c34562] at e_544_18
  have hr := e_544_18
  linear_combination hr

theorem publicBatchWrapper86_f7146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 544 79) = a (.wire 29 11) * a (.virt 5272) := by
  have c34563 := (publicBatchWrapper86_copies1080 a h).2.2.2.1
  have c34564 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.1
  have c34565 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.1
  have e_544_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row544 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_544_19
  simp only [← c34563, ← c34564, ← c34565] at e_544_19
  have hr := e_544_19
  linear_combination hr

theorem publicBatchWrapper86_f7147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 3) = a (.wire 29 11) * a (.virt 5273) := by
  have c34566 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.1
  have c34567 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.1
  have c34568 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.1
  have e_545_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_0
  simp only [← c34566, ← c34567, ← c34568] at e_545_0
  have hr := e_545_0
  linear_combination hr

theorem publicBatchWrapper86_f7148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 7) = a (.wire 29 11) * a (.virt 5274) := by
  have c34569 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.1
  have c34570 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34571 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_1
  simp only [← c34569, ← c34570, ← c34571] at e_545_1
  have hr := e_545_1
  linear_combination hr

theorem publicBatchWrapper86_f7149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 11) = a (.wire 29 11) * a (.virt 5275) := by
  have c34572 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34573 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34574 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_2
  simp only [← c34572, ← c34573, ← c34574] at e_545_2
  have hr := e_545_2
  linear_combination hr

theorem publicBatchWrapper86_f7150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 15) = a (.wire 29 11) * a (.virt 5276) := by
  have c34575 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34576 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34577 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_3
  simp only [← c34575, ← c34576, ← c34577] at e_545_3
  have hr := e_545_3
  linear_combination hr

theorem publicBatchWrapper86_f7151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 19) = a (.wire 29 11) * a (.virt 5277) := by
  have c34578 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34579 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34580 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_4
  simp only [← c34578, ← c34579, ← c34580] at e_545_4
  have hr := e_545_4
  linear_combination hr

theorem publicBatchWrapper86_f7152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 23) = a (.wire 29 11) * a (.virt 5278) := by
  have c34581 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34582 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34583 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_5
  simp only [← c34581, ← c34582, ← c34583] at e_545_5
  have hr := e_545_5
  linear_combination hr

theorem publicBatchWrapper86_f7153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 27) = a (.wire 29 11) * a (.virt 5279) := by
  have c34584 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34585 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34586 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_6
  simp only [← c34584, ← c34585, ← c34586] at e_545_6
  have hr := e_545_6
  linear_combination hr

theorem publicBatchWrapper86_f7154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 31) = a (.wire 29 11) * a (.virt 5280) := by
  have c34587 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34588 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34589 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_7
  simp only [← c34587, ← c34588, ← c34589] at e_545_7
  have hr := e_545_7
  linear_combination hr

theorem publicBatchWrapper86_f7155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 35) = a (.wire 29 11) * a (.virt 5281) := by
  have c34590 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34591 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34592 := (publicBatchWrapper86_copies1081 a h).1
  have e_545_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_8
  simp only [← c34590, ← c34591, ← c34592] at e_545_8
  have hr := e_545_8
  linear_combination hr

theorem publicBatchWrapper86_f7156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 39) = a (.wire 29 11) * a (.virt 5282) := by
  have c34593 := (publicBatchWrapper86_copies1081 a h).2.1
  have c34594 := (publicBatchWrapper86_copies1081 a h).2.2.1
  have c34595 := (publicBatchWrapper86_copies1081 a h).2.2.2.1
  have e_545_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_9
  simp only [← c34593, ← c34594, ← c34595] at e_545_9
  have hr := e_545_9
  linear_combination hr

theorem publicBatchWrapper86_f7157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 43) = a (.wire 29 11) * a (.virt 5283) := by
  have c34596 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.1
  have c34597 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.1
  have c34598 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.1
  have e_545_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_10
  simp only [← c34596, ← c34597, ← c34598] at e_545_10
  have hr := e_545_10
  linear_combination hr

theorem publicBatchWrapper86_f7158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 47) = a (.wire 29 11) * a (.virt 5284) := by
  have c34599 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.1
  have c34600 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.1
  have c34601 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.1
  have e_545_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_11
  simp only [← c34599, ← c34600, ← c34601] at e_545_11
  have hr := e_545_11
  linear_combination hr

theorem publicBatchWrapper86_f7159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 51) = a (.wire 29 11) * a (.virt 5285) := by
  have c34602 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34603 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34604 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_12
  simp only [← c34602, ← c34603, ← c34604] at e_545_12
  have hr := e_545_12
  linear_combination hr

theorem publicBatchWrapper86_f7160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 55) = a (.wire 29 11) * a (.virt 5286) := by
  have c34605 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34606 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34607 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_13
  simp only [← c34605, ← c34606, ← c34607] at e_545_13
  have hr := e_545_13
  linear_combination hr

theorem publicBatchWrapper86_f7161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 59) = a (.wire 29 11) * a (.virt 5287) := by
  have c34608 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34609 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34610 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_14
  simp only [← c34608, ← c34609, ← c34610] at e_545_14
  have hr := e_545_14
  linear_combination hr

theorem publicBatchWrapper86_f7162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 63) = a (.wire 29 11) * a (.virt 5288) := by
  have c34611 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34612 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34613 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_15
  simp only [← c34611, ← c34612, ← c34613] at e_545_15
  have hr := e_545_15
  linear_combination hr

theorem publicBatchWrapper86_f7163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 67) = a (.wire 29 11) * a (.virt 5289) := by
  have c34614 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34615 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34616 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_16
  simp only [← c34614, ← c34615, ← c34616] at e_545_16
  have hr := e_545_16
  linear_combination hr

theorem publicBatchWrapper86_f7164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 71) = a (.wire 29 11) * a (.virt 5290) := by
  have c34617 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34618 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34619 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_17
  simp only [← c34617, ← c34618, ← c34619] at e_545_17
  have hr := e_545_17
  linear_combination hr

theorem publicBatchWrapper86_f7165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 75) = a (.wire 29 11) * a (.virt 5291) := by
  have c34620 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34621 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34622 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_545_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_18
  simp only [← c34620, ← c34621, ← c34622] at e_545_18
  have hr := e_545_18
  linear_combination hr

theorem publicBatchWrapper86_f7166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 545 79) = a (.wire 29 11) * a (.virt 5292) := by
  have c34623 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34624 := (publicBatchWrapper86_copies1082 a h).1
  have c34625 := (publicBatchWrapper86_copies1082 a h).2.1
  have e_545_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row545 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_545_19
  simp only [← c34623, ← c34624, ← c34625] at e_545_19
  have hr := e_545_19
  linear_combination hr

theorem publicBatchWrapper86_f7167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 3) = a (.wire 29 11) * a (.virt 5293) := by
  have c34626 := (publicBatchWrapper86_copies1082 a h).2.2.1
  have c34627 := (publicBatchWrapper86_copies1082 a h).2.2.2.1
  have c34628 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.1
  have e_546_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_0
  simp only [← c34626, ← c34627, ← c34628] at e_546_0
  have hr := e_546_0
  linear_combination hr

theorem publicBatchWrapper86_f7168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 7) = a (.wire 29 11) * a (.virt 5294) := by
  have c34629 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.1
  have c34630 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.1
  have c34631 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.1
  have e_546_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_1
  simp only [← c34629, ← c34630, ← c34631] at e_546_1
  have hr := e_546_1
  linear_combination hr

theorem publicBatchWrapper86_f7169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 11) = a (.wire 29 11) * a (.virt 5295) := by
  have c34632 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.1
  have c34633 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.1
  have c34634 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_546_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_2
  simp only [← c34632, ← c34633, ← c34634] at e_546_2
  have hr := e_546_2
  linear_combination hr

theorem publicBatchWrapper86_f7170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 15) = a (.wire 29 11) * a (.virt 5296) := by
  have c34635 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34636 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34637 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_3
  simp only [← c34635, ← c34636, ← c34637] at e_546_3
  have hr := e_546_3
  linear_combination hr

theorem publicBatchWrapper86_f7171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 19) = a (.wire 29 11) * a (.virt 5297) := by
  have c34638 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34639 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34640 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_4
  simp only [← c34638, ← c34639, ← c34640] at e_546_4
  have hr := e_546_4
  linear_combination hr

theorem publicBatchWrapper86_f7172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 23) = a (.wire 29 11) * a (.virt 5298) := by
  have c34641 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34642 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34643 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_5
  simp only [← c34641, ← c34642, ← c34643] at e_546_5
  have hr := e_546_5
  linear_combination hr

theorem publicBatchWrapper86_f7173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 27) = a (.wire 29 11) * a (.virt 5299) := by
  have c34644 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34645 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34646 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_6
  simp only [← c34644, ← c34645, ← c34646] at e_546_6
  have hr := e_546_6
  linear_combination hr

theorem publicBatchWrapper86_f7174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 31) = a (.wire 29 11) * a (.virt 5300) := by
  have c34647 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34648 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34649 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_7
  simp only [← c34647, ← c34648, ← c34649] at e_546_7
  have hr := e_546_7
  linear_combination hr

theorem publicBatchWrapper86_f7175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 35) = a (.wire 29 11) * a (.virt 5301) := by
  have c34650 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34651 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34652 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_8
  simp only [← c34650, ← c34651, ← c34652] at e_546_8
  have hr := e_546_8
  linear_combination hr

theorem publicBatchWrapper86_f7176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 39) = a (.wire 29 11) * a (.virt 5302) := by
  have c34653 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34654 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34655 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_546_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_9
  simp only [← c34653, ← c34654, ← c34655] at e_546_9
  have hr := e_546_9
  linear_combination hr

theorem publicBatchWrapper86_f7177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 43) = a (.wire 29 11) * a (.virt 5303) := by
  have c34656 := (publicBatchWrapper86_copies1083 a h).1
  have c34657 := (publicBatchWrapper86_copies1083 a h).2.1
  have c34658 := (publicBatchWrapper86_copies1083 a h).2.2.1
  have e_546_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_10
  simp only [← c34656, ← c34657, ← c34658] at e_546_10
  have hr := e_546_10
  linear_combination hr

theorem publicBatchWrapper86_f7178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 47) = a (.wire 29 11) * a (.virt 5304) := by
  have c34659 := (publicBatchWrapper86_copies1083 a h).2.2.2.1
  have c34660 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.1
  have c34661 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.1
  have e_546_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_11
  simp only [← c34659, ← c34660, ← c34661] at e_546_11
  have hr := e_546_11
  linear_combination hr

theorem publicBatchWrapper86_f7179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 51) = a (.wire 29 11) * a (.virt 5305) := by
  have c34662 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.1
  have c34663 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.1
  have c34664 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.1
  have e_546_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_12
  simp only [← c34662, ← c34663, ← c34664] at e_546_12
  have hr := e_546_12
  linear_combination hr

theorem publicBatchWrapper86_f7180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 55) = a (.wire 29 11) * a (.virt 5306) := by
  have c34665 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.1
  have c34666 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34667 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_13
  simp only [← c34665, ← c34666, ← c34667] at e_546_13
  have hr := e_546_13
  linear_combination hr

theorem publicBatchWrapper86_f7181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 59) = a (.wire 29 11) * a (.virt 5307) := by
  have c34668 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34669 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34670 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_14
  simp only [← c34668, ← c34669, ← c34670] at e_546_14
  have hr := e_546_14
  linear_combination hr

theorem publicBatchWrapper86_f7182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 63) = a (.wire 29 11) * a (.virt 5308) := by
  have c34671 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34672 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34673 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_15
  simp only [← c34671, ← c34672, ← c34673] at e_546_15
  have hr := e_546_15
  linear_combination hr

theorem publicBatchWrapper86_f7183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 67) = a (.wire 29 11) * a (.virt 5309) := by
  have c34674 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34675 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34676 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_16
  simp only [← c34674, ← c34675, ← c34676] at e_546_16
  have hr := e_546_16
  linear_combination hr

theorem publicBatchWrapper86_f7184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 71) = a (.wire 29 11) * a (.virt 5310) := by
  have c34677 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34678 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34679 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_17
  simp only [← c34677, ← c34678, ← c34679] at e_546_17
  have hr := e_546_17
  linear_combination hr

theorem publicBatchWrapper86_f7185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 75) = a (.wire 29 11) * a (.virt 5311) := by
  have c34680 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34681 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34682 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_18
  simp only [← c34680, ← c34681, ← c34682] at e_546_18
  have hr := e_546_18
  linear_combination hr

theorem publicBatchWrapper86_f7186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 546 79) = a (.wire 29 11) * a (.virt 5312) := by
  have c34683 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34684 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34685 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_546_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row546 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_546_19
  simp only [← c34683, ← c34684, ← c34685] at e_546_19
  have hr := e_546_19
  linear_combination hr

theorem publicBatchWrapper86_f7187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 3) = a (.wire 29 11) * a (.virt 5313) := by
  have c34686 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34687 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34688 := (publicBatchWrapper86_copies1084 a h).1
  have e_547_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_0
  simp only [← c34686, ← c34687, ← c34688] at e_547_0
  have hr := e_547_0
  linear_combination hr

theorem publicBatchWrapper86_f7188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 7) = a (.wire 29 11) * a (.virt 5314) := by
  have c34689 := (publicBatchWrapper86_copies1084 a h).2.1
  have c34690 := (publicBatchWrapper86_copies1084 a h).2.2.1
  have c34691 := (publicBatchWrapper86_copies1084 a h).2.2.2.1
  have e_547_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_1
  simp only [← c34689, ← c34690, ← c34691] at e_547_1
  have hr := e_547_1
  linear_combination hr

theorem publicBatchWrapper86_f7189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 11) = a (.wire 29 11) * a (.virt 5315) := by
  have c34692 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.1
  have c34693 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.1
  have c34694 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.1
  have e_547_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_2
  simp only [← c34692, ← c34693, ← c34694] at e_547_2
  have hr := e_547_2
  linear_combination hr

theorem publicBatchWrapper86_f7190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 15) = a (.wire 29 11) * a (.virt 5316) := by
  have c34695 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.1
  have c34696 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.1
  have c34697 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.1
  have e_547_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_3
  simp only [← c34695, ← c34696, ← c34697] at e_547_3
  have hr := e_547_3
  linear_combination hr

theorem publicBatchWrapper86_f7191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 19) = a (.wire 29 11) * a (.virt 5317) := by
  have c34698 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34699 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34700 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_4
  simp only [← c34698, ← c34699, ← c34700] at e_547_4
  have hr := e_547_4
  linear_combination hr

theorem publicBatchWrapper86_f7192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 23) = a (.wire 29 11) * a (.virt 5318) := by
  have c34701 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34702 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34703 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_5
  simp only [← c34701, ← c34702, ← c34703] at e_547_5
  have hr := e_547_5
  linear_combination hr

theorem publicBatchWrapper86_f7193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 27) = a (.wire 29 11) * a (.virt 5319) := by
  have c34704 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34705 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34706 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_6
  simp only [← c34704, ← c34705, ← c34706] at e_547_6
  have hr := e_547_6
  linear_combination hr

theorem publicBatchWrapper86_f7194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 31) = a (.wire 29 11) * a (.virt 5320) := by
  have c34707 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34708 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34709 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_7
  simp only [← c34707, ← c34708, ← c34709] at e_547_7
  have hr := e_547_7
  linear_combination hr

theorem publicBatchWrapper86_f7195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 35) = a (.wire 29 11) * a (.virt 5321) := by
  have c34710 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34711 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34712 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_8
  simp only [← c34710, ← c34711, ← c34712] at e_547_8
  have hr := e_547_8
  linear_combination hr

theorem publicBatchWrapper86_f7196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 39) = a (.wire 29 11) * a (.virt 5322) := by
  have c34713 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34714 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34715 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_9
  simp only [← c34713, ← c34714, ← c34715] at e_547_9
  have hr := e_547_9
  linear_combination hr

theorem publicBatchWrapper86_f7197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 43) = a (.wire 29 11) * a (.virt 5323) := by
  have c34716 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34717 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34718 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_10
  simp only [← c34716, ← c34717, ← c34718] at e_547_10
  have hr := e_547_10
  linear_combination hr

theorem publicBatchWrapper86_f7198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 47) = a (.wire 29 11) * a (.virt 5324) := by
  have c34719 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34720 := (publicBatchWrapper86_copies1085 a h).1
  have c34721 := (publicBatchWrapper86_copies1085 a h).2.1
  have e_547_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_11
  simp only [← c34719, ← c34720, ← c34721] at e_547_11
  have hr := e_547_11
  linear_combination hr

theorem publicBatchWrapper86_f7199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 51) = a (.wire 29 11) * a (.virt 5325) := by
  have c34722 := (publicBatchWrapper86_copies1085 a h).2.2.1
  have c34723 := (publicBatchWrapper86_copies1085 a h).2.2.2.1
  have c34724 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.1
  have e_547_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_12
  simp only [← c34722, ← c34723, ← c34724] at e_547_12
  have hr := e_547_12
  linear_combination hr

theorem publicBatchWrapper86_f7200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 55) = a (.wire 29 11) * a (.virt 5326) := by
  have c34725 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.1
  have c34726 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.1
  have c34727 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.1
  have e_547_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_13
  simp only [← c34725, ← c34726, ← c34727] at e_547_13
  have hr := e_547_13
  linear_combination hr

theorem publicBatchWrapper86_f7201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 59) = a (.wire 29 11) * a (.virt 5327) := by
  have c34728 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.1
  have c34729 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.1
  have c34730 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_547_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_14
  simp only [← c34728, ← c34729, ← c34730] at e_547_14
  have hr := e_547_14
  linear_combination hr

theorem publicBatchWrapper86_f7202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 63) = a (.wire 29 11) * a (.virt 5328) := by
  have c34731 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34732 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34733 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_15
  simp only [← c34731, ← c34732, ← c34733] at e_547_15
  have hr := e_547_15
  linear_combination hr

theorem publicBatchWrapper86_f7203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 67) = a (.wire 29 11) * a (.virt 5329) := by
  have c34734 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34735 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34736 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_16
  simp only [← c34734, ← c34735, ← c34736] at e_547_16
  have hr := e_547_16
  linear_combination hr

theorem publicBatchWrapper86_f7204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 71) = a (.wire 29 11) * a (.virt 5330) := by
  have c34737 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34738 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34739 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_17
  simp only [← c34737, ← c34738, ← c34739] at e_547_17
  have hr := e_547_17
  linear_combination hr

theorem publicBatchWrapper86_f7205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 75) = a (.wire 29 11) * a (.virt 5331) := by
  have c34740 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34741 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34742 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_18
  simp only [← c34740, ← c34741, ← c34742] at e_547_18
  have hr := e_547_18
  linear_combination hr

theorem publicBatchWrapper86_f7206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 547 79) = a (.wire 29 11) * a (.virt 5332) := by
  have c34743 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34744 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34745 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_547_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row547 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_547_19
  simp only [← c34743, ← c34744, ← c34745] at e_547_19
  have hr := e_547_19
  linear_combination hr

theorem publicBatchWrapper86_f7207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 3) = a (.wire 29 11) * a (.virt 5333) := by
  have c34746 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34747 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34748 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_0
  simp only [← c34746, ← c34747, ← c34748] at e_548_0
  have hr := e_548_0
  linear_combination hr

theorem publicBatchWrapper86_f7208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 7) = a (.wire 29 11) * a (.virt 5334) := by
  have c34749 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34750 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34751 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_548_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_1
  simp only [← c34749, ← c34750, ← c34751] at e_548_1
  have hr := e_548_1
  linear_combination hr

theorem publicBatchWrapper86_f7209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 11) = a (.wire 29 11) * a (.virt 5335) := by
  have c34752 := (publicBatchWrapper86_copies1086 a h).1
  have c34753 := (publicBatchWrapper86_copies1086 a h).2.1
  have c34754 := (publicBatchWrapper86_copies1086 a h).2.2.1
  have e_548_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_2
  simp only [← c34752, ← c34753, ← c34754] at e_548_2
  have hr := e_548_2
  linear_combination hr

theorem publicBatchWrapper86_f7210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 15) = a (.wire 29 11) * a (.virt 5336) := by
  have c34755 := (publicBatchWrapper86_copies1086 a h).2.2.2.1
  have c34756 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.1
  have c34757 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.1
  have e_548_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_3
  simp only [← c34755, ← c34756, ← c34757] at e_548_3
  have hr := e_548_3
  linear_combination hr

theorem publicBatchWrapper86_f7211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 19) = a (.wire 29 11) * a (.virt 5337) := by
  have c34758 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.1
  have c34759 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.1
  have c34760 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.1
  have e_548_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_4
  simp only [← c34758, ← c34759, ← c34760] at e_548_4
  have hr := e_548_4
  linear_combination hr

theorem publicBatchWrapper86_f7212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 23) = a (.wire 29 11) * a (.virt 5338) := by
  have c34761 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.1
  have c34762 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34763 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_5
  simp only [← c34761, ← c34762, ← c34763] at e_548_5
  have hr := e_548_5
  linear_combination hr

theorem publicBatchWrapper86_f7213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 27) = a (.wire 29 11) * a (.virt 5339) := by
  have c34764 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34765 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34766 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_6
  simp only [← c34764, ← c34765, ← c34766] at e_548_6
  have hr := e_548_6
  linear_combination hr

theorem publicBatchWrapper86_f7214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 31) = a (.wire 29 11) * a (.virt 5340) := by
  have c34767 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34768 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34769 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_7
  simp only [← c34767, ← c34768, ← c34769] at e_548_7
  have hr := e_548_7
  linear_combination hr

theorem publicBatchWrapper86_f7215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 35) = a (.wire 29 11) * a (.virt 5341) := by
  have c34770 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34771 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34772 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_8
  simp only [← c34770, ← c34771, ← c34772] at e_548_8
  have hr := e_548_8
  linear_combination hr

theorem publicBatchWrapper86_f7216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 39) = a (.wire 29 11) * a (.virt 5342) := by
  have c34773 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34774 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34775 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_9
  simp only [← c34773, ← c34774, ← c34775] at e_548_9
  have hr := e_548_9
  linear_combination hr

theorem publicBatchWrapper86_f7217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 43) = a (.wire 29 11) * a (.virt 5343) := by
  have c34776 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34777 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34778 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_10
  simp only [← c34776, ← c34777, ← c34778] at e_548_10
  have hr := e_548_10
  linear_combination hr

theorem publicBatchWrapper86_f7218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 47) = a (.wire 29 11) * a (.virt 5344) := by
  have c34779 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34780 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34781 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_11
  simp only [← c34779, ← c34780, ← c34781] at e_548_11
  have hr := e_548_11
  linear_combination hr

theorem publicBatchWrapper86_f7219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 51) = a (.wire 29 11) * a (.virt 5345) := by
  have c34782 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34783 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34784 := (publicBatchWrapper86_copies1087 a h).1
  have e_548_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_12
  simp only [← c34782, ← c34783, ← c34784] at e_548_12
  have hr := e_548_12
  linear_combination hr

theorem publicBatchWrapper86_f7220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 55) = a (.wire 29 11) * a (.virt 5346) := by
  have c34785 := (publicBatchWrapper86_copies1087 a h).2.1
  have c34786 := (publicBatchWrapper86_copies1087 a h).2.2.1
  have c34787 := (publicBatchWrapper86_copies1087 a h).2.2.2.1
  have e_548_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_13
  simp only [← c34785, ← c34786, ← c34787] at e_548_13
  have hr := e_548_13
  linear_combination hr

theorem publicBatchWrapper86_f7221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 59) = a (.wire 29 11) * a (.virt 5347) := by
  have c34788 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.1
  have c34789 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.1
  have c34790 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.1
  have e_548_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_14
  simp only [← c34788, ← c34789, ← c34790] at e_548_14
  have hr := e_548_14
  linear_combination hr

theorem publicBatchWrapper86_f7222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 63) = a (.wire 29 11) * a (.virt 5348) := by
  have c34791 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.1
  have c34792 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.1
  have c34793 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.1
  have e_548_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_15
  simp only [← c34791, ← c34792, ← c34793] at e_548_15
  have hr := e_548_15
  linear_combination hr

theorem publicBatchWrapper86_f7223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 67) = a (.wire 29 11) * a (.virt 5349) := by
  have c34794 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34795 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34796 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_16
  simp only [← c34794, ← c34795, ← c34796] at e_548_16
  have hr := e_548_16
  linear_combination hr

theorem publicBatchWrapper86_f7224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 71) = a (.wire 29 11) * a (.virt 5350) := by
  have c34797 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34798 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34799 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_17
  simp only [← c34797, ← c34798, ← c34799] at e_548_17
  have hr := e_548_17
  linear_combination hr

theorem publicBatchWrapper86_f7225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 75) = a (.wire 29 11) * a (.virt 5351) := by
  have c34800 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34801 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34802 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_18
  simp only [← c34800, ← c34801, ← c34802] at e_548_18
  have hr := e_548_18
  linear_combination hr

theorem publicBatchWrapper86_f7226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 548 79) = a (.wire 29 11) * a (.virt 5352) := by
  have c34803 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34804 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34805 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_548_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row548 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_548_19
  simp only [← c34803, ← c34804, ← c34805] at e_548_19
  have hr := e_548_19
  linear_combination hr

theorem publicBatchWrapper86_f7227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 3) = a (.wire 29 11) * a (.virt 5353) := by
  have c34806 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34807 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34808 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_0
  simp only [← c34806, ← c34807, ← c34808] at e_549_0
  have hr := e_549_0
  linear_combination hr

theorem publicBatchWrapper86_f7228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 7) = a (.wire 29 11) * a (.virt 5354) := by
  have c34809 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34810 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34811 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_1
  simp only [← c34809, ← c34810, ← c34811] at e_549_1
  have hr := e_549_1
  linear_combination hr

theorem publicBatchWrapper86_f7229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 11) = a (.wire 29 11) * a (.virt 5355) := by
  have c34812 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34813 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34814 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_2
  simp only [← c34812, ← c34813, ← c34814] at e_549_2
  have hr := e_549_2
  linear_combination hr

theorem publicBatchWrapper86_f7230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 15) = a (.wire 29 11) * a (.virt 5356) := by
  have c34815 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34816 := (publicBatchWrapper86_copies1088 a h).1
  have c34817 := (publicBatchWrapper86_copies1088 a h).2.1
  have e_549_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_3
  simp only [← c34815, ← c34816, ← c34817] at e_549_3
  have hr := e_549_3
  linear_combination hr

theorem publicBatchWrapper86_f7231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 19) = a (.wire 29 11) * a (.virt 5357) := by
  have c34818 := (publicBatchWrapper86_copies1088 a h).2.2.1
  have c34819 := (publicBatchWrapper86_copies1088 a h).2.2.2.1
  have c34820 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.1
  have e_549_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_4
  simp only [← c34818, ← c34819, ← c34820] at e_549_4
  have hr := e_549_4
  linear_combination hr

theorem publicBatchWrapper86_f7232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 23) = a (.wire 29 11) * a (.virt 5358) := by
  have c34821 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.1
  have c34822 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.1
  have c34823 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.1
  have e_549_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_5
  simp only [← c34821, ← c34822, ← c34823] at e_549_5
  have hr := e_549_5
  linear_combination hr

theorem publicBatchWrapper86_f7233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 27) = a (.wire 29 11) * a (.virt 5359) := by
  have c34824 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.1
  have c34825 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.1
  have c34826 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_549_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_6
  simp only [← c34824, ← c34825, ← c34826] at e_549_6
  have hr := e_549_6
  linear_combination hr

theorem publicBatchWrapper86_f7234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 31) = a (.wire 29 11) * a (.virt 5360) := by
  have c34827 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34828 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34829 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_7
  simp only [← c34827, ← c34828, ← c34829] at e_549_7
  have hr := e_549_7
  linear_combination hr

theorem publicBatchWrapper86_f7235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 35) = a (.wire 29 11) * a (.virt 5361) := by
  have c34830 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34831 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34832 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_8
  simp only [← c34830, ← c34831, ← c34832] at e_549_8
  have hr := e_549_8
  linear_combination hr

theorem publicBatchWrapper86_f7236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 39) = a (.wire 29 11) * a (.virt 5362) := by
  have c34833 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34834 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34835 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_9
  simp only [← c34833, ← c34834, ← c34835] at e_549_9
  have hr := e_549_9
  linear_combination hr

theorem publicBatchWrapper86_f7237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 43) = a (.wire 29 11) * a (.virt 5363) := by
  have c34836 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34837 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34838 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_10
  simp only [← c34836, ← c34837, ← c34838] at e_549_10
  have hr := e_549_10
  linear_combination hr

theorem publicBatchWrapper86_f7238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 47) = a (.wire 29 11) * a (.virt 5364) := by
  have c34839 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34840 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34841 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_11
  simp only [← c34839, ← c34840, ← c34841] at e_549_11
  have hr := e_549_11
  linear_combination hr

theorem publicBatchWrapper86_f7239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 51) = a (.wire 29 11) * a (.virt 5365) := by
  have c34842 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34843 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34844 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_12
  simp only [← c34842, ← c34843, ← c34844] at e_549_12
  have hr := e_549_12
  linear_combination hr

theorem publicBatchWrapper86_f7240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 55) = a (.wire 29 11) * a (.virt 5366) := by
  have c34845 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34846 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34847 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_549_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_13
  simp only [← c34845, ← c34846, ← c34847] at e_549_13
  have hr := e_549_13
  linear_combination hr

theorem publicBatchWrapper86_f7241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 59) = a (.wire 29 11) * a (.virt 5367) := by
  have c34848 := (publicBatchWrapper86_copies1089 a h).1
  have c34849 := (publicBatchWrapper86_copies1089 a h).2.1
  have c34850 := (publicBatchWrapper86_copies1089 a h).2.2.1
  have e_549_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_14
  simp only [← c34848, ← c34849, ← c34850] at e_549_14
  have hr := e_549_14
  linear_combination hr

theorem publicBatchWrapper86_f7242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 63) = a (.wire 29 11) * a (.virt 5368) := by
  have c34851 := (publicBatchWrapper86_copies1089 a h).2.2.2.1
  have c34852 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.1
  have c34853 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.1
  have e_549_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_15
  simp only [← c34851, ← c34852, ← c34853] at e_549_15
  have hr := e_549_15
  linear_combination hr

theorem publicBatchWrapper86_f7243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 67) = a (.wire 29 11) * a (.virt 5369) := by
  have c34854 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.1
  have c34855 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.1
  have c34856 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.1
  have e_549_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_16
  simp only [← c34854, ← c34855, ← c34856] at e_549_16
  have hr := e_549_16
  linear_combination hr

theorem publicBatchWrapper86_f7244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 71) = a (.wire 29 47) * a (.virt 5410) := by
  have c34857 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.1
  have c34858 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34859 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_17
  simp only [← c34857, ← c34858, ← c34859] at e_549_17
  have hr := e_549_17
  linear_combination hr

theorem publicBatchWrapper86_f7245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 75) = a (.wire 29 47) * a (.virt 5411) := by
  have c34860 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34861 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34862 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_18
  simp only [← c34860, ← c34861, ← c34862] at e_549_18
  have hr := e_549_18
  linear_combination hr

theorem publicBatchWrapper86_f7246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 549 79) = a (.wire 29 47) * a (.virt 5412) := by
  have c34863 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34864 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34865 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_549_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row549 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_549_19
  simp only [← c34863, ← c34864, ← c34865] at e_549_19
  have hr := e_549_19
  linear_combination hr

theorem publicBatchWrapper86_f7247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 3) = a (.wire 29 47) * a (.virt 5413) := by
  have c34866 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34867 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34868 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_0
  simp only [← c34866, ← c34867, ← c34868] at e_550_0
  have hr := e_550_0
  linear_combination hr

theorem publicBatchWrapper86_f7248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 7) = a (.wire 29 47) * a (.virt 5414) := by
  have c34869 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34870 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34871 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_1
  simp only [← c34869, ← c34870, ← c34871] at e_550_1
  have hr := e_550_1
  linear_combination hr

theorem publicBatchWrapper86_f7249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 11) = a (.wire 29 47) * a (.virt 5415) := by
  have c34872 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34873 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34874 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_2
  simp only [← c34872, ← c34873, ← c34874] at e_550_2
  have hr := e_550_2
  linear_combination hr

theorem publicBatchWrapper86_f7250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 15) = a (.wire 29 47) * a (.virt 5416) := by
  have c34875 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34876 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34877 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_3
  simp only [← c34875, ← c34876, ← c34877] at e_550_3
  have hr := e_550_3
  linear_combination hr

theorem publicBatchWrapper86_f7251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 19) = a (.wire 29 47) * a (.virt 5417) := by
  have c34878 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34879 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34880 := (publicBatchWrapper86_copies1090 a h).1
  have e_550_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_4
  simp only [← c34878, ← c34879, ← c34880] at e_550_4
  have hr := e_550_4
  linear_combination hr

theorem publicBatchWrapper86_f7252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 23) = a (.wire 29 47) * a (.virt 5418) := by
  have c34881 := (publicBatchWrapper86_copies1090 a h).2.1
  have c34882 := (publicBatchWrapper86_copies1090 a h).2.2.1
  have c34883 := (publicBatchWrapper86_copies1090 a h).2.2.2.1
  have e_550_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_5
  simp only [← c34881, ← c34882, ← c34883] at e_550_5
  have hr := e_550_5
  linear_combination hr

theorem publicBatchWrapper86_f7253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 27) = a (.wire 29 47) * a (.virt 5419) := by
  have c34884 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.1
  have c34885 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.1
  have c34886 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.1
  have e_550_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_6
  simp only [← c34884, ← c34885, ← c34886] at e_550_6
  have hr := e_550_6
  linear_combination hr

theorem publicBatchWrapper86_f7254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 31) = a (.wire 29 47) * a (.virt 5420) := by
  have c34887 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.1
  have c34888 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.1
  have c34889 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.1
  have e_550_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_7
  simp only [← c34887, ← c34888, ← c34889] at e_550_7
  have hr := e_550_7
  linear_combination hr

theorem publicBatchWrapper86_f7255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 35) = a (.wire 29 47) * a (.virt 5421) := by
  have c34890 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34891 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34892 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_8
  simp only [← c34890, ← c34891, ← c34892] at e_550_8
  have hr := e_550_8
  linear_combination hr

theorem publicBatchWrapper86_f7256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 39) = a (.wire 29 47) * a (.virt 5422) := by
  have c34893 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34894 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34895 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_9
  simp only [← c34893, ← c34894, ← c34895] at e_550_9
  have hr := e_550_9
  linear_combination hr

theorem publicBatchWrapper86_f7257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 43) = a (.wire 29 47) * a (.virt 5423) := by
  have c34896 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34897 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34898 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_10
  simp only [← c34896, ← c34897, ← c34898] at e_550_10
  have hr := e_550_10
  linear_combination hr

theorem publicBatchWrapper86_f7258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 47) = a (.wire 29 47) * a (.virt 5424) := by
  have c34899 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34900 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34901 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_11
  simp only [← c34899, ← c34900, ← c34901] at e_550_11
  have hr := e_550_11
  linear_combination hr

theorem publicBatchWrapper86_f7259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 51) = a (.wire 29 47) * a (.virt 5425) := by
  have c34902 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34903 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34904 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_12
  simp only [← c34902, ← c34903, ← c34904] at e_550_12
  have hr := e_550_12
  linear_combination hr

theorem publicBatchWrapper86_f7260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 55) = a (.wire 29 47) * a (.virt 5426) := by
  have c34905 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34906 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34907 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_13
  simp only [← c34905, ← c34906, ← c34907] at e_550_13
  have hr := e_550_13
  linear_combination hr

theorem publicBatchWrapper86_f7261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 59) = a (.wire 29 47) * a (.virt 5427) := by
  have c34908 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34909 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34910 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_14
  simp only [← c34908, ← c34909, ← c34910] at e_550_14
  have hr := e_550_14
  linear_combination hr

theorem publicBatchWrapper86_f7262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 63) = a (.wire 29 47) * a (.virt 5428) := by
  have c34911 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34912 := (publicBatchWrapper86_copies1091 a h).1
  have c34913 := (publicBatchWrapper86_copies1091 a h).2.1
  have e_550_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_15
  simp only [← c34911, ← c34912, ← c34913] at e_550_15
  have hr := e_550_15
  linear_combination hr

theorem publicBatchWrapper86_f7263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 67) = a (.wire 29 47) * a (.virt 5429) := by
  have c34914 := (publicBatchWrapper86_copies1091 a h).2.2.1
  have c34915 := (publicBatchWrapper86_copies1091 a h).2.2.2.1
  have c34916 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.1
  have e_550_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_16
  simp only [← c34914, ← c34915, ← c34916] at e_550_16
  have hr := e_550_16
  linear_combination hr

theorem publicBatchWrapper86_f7264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 71) = a (.wire 29 47) * a (.virt 5430) := by
  have c34917 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.1
  have c34918 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.1
  have c34919 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.1
  have e_550_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_17
  simp only [← c34917, ← c34918, ← c34919] at e_550_17
  have hr := e_550_17
  linear_combination hr

theorem publicBatchWrapper86_f7265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 75) = a (.wire 29 47) * a (.virt 5431) := by
  have c34920 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.1
  have c34921 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.1
  have c34922 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_550_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_18
  simp only [← c34920, ← c34921, ← c34922] at e_550_18
  have hr := e_550_18
  linear_combination hr

theorem publicBatchWrapper86_f7266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 550 79) = a (.wire 29 47) * a (.virt 5432) := by
  have c34923 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34924 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34925 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_550_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row550 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_550_19
  simp only [← c34923, ← c34924, ← c34925] at e_550_19
  have hr := e_550_19
  linear_combination hr

theorem publicBatchWrapper86_f7267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 3) = a (.wire 29 47) * a (.virt 5433) := by
  have c34926 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34927 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34928 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_0
  simp only [← c34926, ← c34927, ← c34928] at e_551_0
  have hr := e_551_0
  linear_combination hr

theorem publicBatchWrapper86_f7268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 7) = a (.wire 29 47) * a (.virt 5434) := by
  have c34929 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34930 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34931 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_1
  simp only [← c34929, ← c34930, ← c34931] at e_551_1
  have hr := e_551_1
  linear_combination hr

theorem publicBatchWrapper86_f7269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 11) = a (.wire 29 47) * a (.virt 5435) := by
  have c34932 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34933 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34934 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_2
  simp only [← c34932, ← c34933, ← c34934] at e_551_2
  have hr := e_551_2
  linear_combination hr

theorem publicBatchWrapper86_f7270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 15) = a (.wire 29 47) * a (.virt 5436) := by
  have c34935 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34936 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34937 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_3
  simp only [← c34935, ← c34936, ← c34937] at e_551_3
  have hr := e_551_3
  linear_combination hr

theorem publicBatchWrapper86_f7271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 19) = a (.wire 29 47) * a (.virt 5437) := by
  have c34938 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34939 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34940 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_4
  simp only [← c34938, ← c34939, ← c34940] at e_551_4
  have hr := e_551_4
  linear_combination hr

theorem publicBatchWrapper86_f7272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 23) = a (.wire 29 47) * a (.virt 5438) := by
  have c34941 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34942 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34943 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_551_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_5
  simp only [← c34941, ← c34942, ← c34943] at e_551_5
  have hr := e_551_5
  linear_combination hr

theorem publicBatchWrapper86_f7273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 27) = a (.wire 29 47) * a (.virt 5439) := by
  have c34944 := (publicBatchWrapper86_copies1092 a h).1
  have c34945 := (publicBatchWrapper86_copies1092 a h).2.1
  have c34946 := (publicBatchWrapper86_copies1092 a h).2.2.1
  have e_551_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_6
  simp only [← c34944, ← c34945, ← c34946] at e_551_6
  have hr := e_551_6
  linear_combination hr

theorem publicBatchWrapper86_f7274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 31) = a (.wire 29 47) * a (.virt 5440) := by
  have c34947 := (publicBatchWrapper86_copies1092 a h).2.2.2.1
  have c34948 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.1
  have c34949 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.1
  have e_551_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_7
  simp only [← c34947, ← c34948, ← c34949] at e_551_7
  have hr := e_551_7
  linear_combination hr

theorem publicBatchWrapper86_f7275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 35) = a (.wire 29 47) * a (.virt 5441) := by
  have c34950 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.1
  have c34951 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.1
  have c34952 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.1
  have e_551_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_8
  simp only [← c34950, ← c34951, ← c34952] at e_551_8
  have hr := e_551_8
  linear_combination hr

theorem publicBatchWrapper86_f7276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 39) = a (.wire 29 47) * a (.virt 5442) := by
  have c34953 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.1
  have c34954 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34955 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_9
  simp only [← c34953, ← c34954, ← c34955] at e_551_9
  have hr := e_551_9
  linear_combination hr

theorem publicBatchWrapper86_f7277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 43) = a (.wire 29 47) * a (.virt 5443) := by
  have c34956 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34957 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34958 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_10
  simp only [← c34956, ← c34957, ← c34958] at e_551_10
  have hr := e_551_10
  linear_combination hr

theorem publicBatchWrapper86_f7278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 47) = a (.wire 29 47) * a (.virt 5444) := by
  have c34959 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34960 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34961 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_11
  simp only [← c34959, ← c34960, ← c34961] at e_551_11
  have hr := e_551_11
  linear_combination hr

theorem publicBatchWrapper86_f7279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 51) = a (.wire 29 47) * a (.virt 5445) := by
  have c34962 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34963 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34964 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_12
  simp only [← c34962, ← c34963, ← c34964] at e_551_12
  have hr := e_551_12
  linear_combination hr

theorem publicBatchWrapper86_f7280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 55) = a (.wire 29 47) * a (.virt 5446) := by
  have c34965 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34966 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34967 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_13
  simp only [← c34965, ← c34966, ← c34967] at e_551_13
  have hr := e_551_13
  linear_combination hr

theorem publicBatchWrapper86_f7281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 59) = a (.wire 29 47) * a (.virt 5447) := by
  have c34968 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34969 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34970 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_14
  simp only [← c34968, ← c34969, ← c34970] at e_551_14
  have hr := e_551_14
  linear_combination hr

theorem publicBatchWrapper86_f7282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 63) = a (.wire 29 47) * a (.virt 5448) := by
  have c34971 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34972 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34973 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_551_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_15
  simp only [← c34971, ← c34972, ← c34973] at e_551_15
  have hr := e_551_15
  linear_combination hr

theorem publicBatchWrapper86_f7283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 67) = a (.wire 29 47) * a (.virt 5449) := by
  have c34974 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34975 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34976 := (publicBatchWrapper86_copies1093 a h).1
  have e_551_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_16
  simp only [← c34974, ← c34975, ← c34976] at e_551_16
  have hr := e_551_16
  linear_combination hr

theorem publicBatchWrapper86_f7284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 71) = a (.wire 29 47) * a (.virt 5450) := by
  have c34977 := (publicBatchWrapper86_copies1093 a h).2.1
  have c34978 := (publicBatchWrapper86_copies1093 a h).2.2.1
  have c34979 := (publicBatchWrapper86_copies1093 a h).2.2.2.1
  have e_551_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_17
  simp only [← c34977, ← c34978, ← c34979] at e_551_17
  have hr := e_551_17
  linear_combination hr

theorem publicBatchWrapper86_f7285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 75) = a (.wire 29 47) * a (.virt 5451) := by
  have c34980 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.1
  have c34981 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.1
  have c34982 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.1
  have e_551_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_18
  simp only [← c34980, ← c34981, ← c34982] at e_551_18
  have hr := e_551_18
  linear_combination hr

theorem publicBatchWrapper86_f7286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 551 79) = a (.wire 29 47) * a (.virt 5452) := by
  have c34983 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.1
  have c34984 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.1
  have c34985 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.1
  have e_551_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row551 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_551_19
  simp only [← c34983, ← c34984, ← c34985] at e_551_19
  have hr := e_551_19
  linear_combination hr

theorem publicBatchWrapper86_f7287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 3) = a (.wire 29 47) * a (.virt 5453) := by
  have c34986 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34987 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34988 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_0
  simp only [← c34986, ← c34987, ← c34988] at e_552_0
  have hr := e_552_0
  linear_combination hr

theorem publicBatchWrapper86_f7288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 7) = a (.wire 29 47) * a (.virt 5454) := by
  have c34989 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34990 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34991 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_1
  simp only [← c34989, ← c34990, ← c34991] at e_552_1
  have hr := e_552_1
  linear_combination hr

theorem publicBatchWrapper86_f7289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 11) = a (.wire 29 47) * a (.virt 5455) := by
  have c34992 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34993 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34994 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_2
  simp only [← c34992, ← c34993, ← c34994] at e_552_2
  have hr := e_552_2
  linear_combination hr

theorem publicBatchWrapper86_f7290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 15) = a (.wire 29 47) * a (.virt 5456) := by
  have c34995 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34996 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34997 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_3
  simp only [← c34995, ← c34996, ← c34997] at e_552_3
  have hr := e_552_3
  linear_combination hr

theorem publicBatchWrapper86_f7291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 19) = a (.wire 29 47) * a (.virt 5457) := by
  have c34998 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34999 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35000 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_4
  simp only [← c34998, ← c34999, ← c35000] at e_552_4
  have hr := e_552_4
  linear_combination hr

theorem publicBatchWrapper86_f7292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 23) = a (.wire 29 47) * a (.virt 5458) := by
  have c35001 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35002 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35003 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_5
  simp only [← c35001, ← c35002, ← c35003] at e_552_5
  have hr := e_552_5
  linear_combination hr

theorem publicBatchWrapper86_f7293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 27) = a (.wire 29 47) * a (.virt 5459) := by
  have c35004 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35005 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35006 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_6
  simp only [← c35004, ← c35005, ← c35006] at e_552_6
  have hr := e_552_6
  linear_combination hr

theorem publicBatchWrapper86_f7294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 31) = a (.wire 29 47) * a (.virt 5460) := by
  have c35007 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35008 := (publicBatchWrapper86_copies1094 a h).1
  have c35009 := (publicBatchWrapper86_copies1094 a h).2.1
  have e_552_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_7
  simp only [← c35007, ← c35008, ← c35009] at e_552_7
  have hr := e_552_7
  linear_combination hr

theorem publicBatchWrapper86_f7295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 35) = a (.wire 29 47) * a (.virt 5461) := by
  have c35010 := (publicBatchWrapper86_copies1094 a h).2.2.1
  have c35011 := (publicBatchWrapper86_copies1094 a h).2.2.2.1
  have c35012 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.1
  have e_552_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_8
  simp only [← c35010, ← c35011, ← c35012] at e_552_8
  have hr := e_552_8
  linear_combination hr

theorem publicBatchWrapper86_f7296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 39) = a (.wire 29 47) * a (.virt 5462) := by
  have c35013 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.1
  have c35014 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.1
  have c35015 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.1
  have e_552_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_9
  simp only [← c35013, ← c35014, ← c35015] at e_552_9
  have hr := e_552_9
  linear_combination hr

theorem publicBatchWrapper86_f7297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 43) = a (.wire 29 47) * a (.virt 5463) := by
  have c35016 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.1
  have c35017 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.1
  have c35018 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_552_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_10
  simp only [← c35016, ← c35017, ← c35018] at e_552_10
  have hr := e_552_10
  linear_combination hr

theorem publicBatchWrapper86_f7298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 47) = a (.wire 29 47) * a (.virt 5464) := by
  have c35019 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35020 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35021 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_11
  simp only [← c35019, ← c35020, ← c35021] at e_552_11
  have hr := e_552_11
  linear_combination hr

theorem publicBatchWrapper86_f7299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 51) = a (.wire 29 47) * a (.virt 5465) := by
  have c35022 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35023 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35024 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_12
  simp only [← c35022, ← c35023, ← c35024] at e_552_12
  have hr := e_552_12
  linear_combination hr

theorem publicBatchWrapper86_f7300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 55) = a (.wire 29 47) * a (.virt 5466) := by
  have c35025 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35026 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35027 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_13
  simp only [← c35025, ← c35026, ← c35027] at e_552_13
  have hr := e_552_13
  linear_combination hr

theorem publicBatchWrapper86_f7301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 59) = a (.wire 29 47) * a (.virt 5467) := by
  have c35028 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35029 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35030 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_14
  simp only [← c35028, ← c35029, ← c35030] at e_552_14
  have hr := e_552_14
  linear_combination hr

theorem publicBatchWrapper86_f7302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 63) = a (.wire 29 47) * a (.virt 5468) := by
  have c35031 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35032 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35033 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_15
  simp only [← c35031, ← c35032, ← c35033] at e_552_15
  have hr := e_552_15
  linear_combination hr

theorem publicBatchWrapper86_f7303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 67) = a (.wire 29 47) * a (.virt 5469) := by
  have c35034 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35035 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35036 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_552_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_16
  simp only [← c35034, ← c35035, ← c35036] at e_552_16
  have hr := e_552_16
  linear_combination hr

theorem publicBatchWrapper86_f7304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 71) = a (.wire 29 47) * a (.virt 5470) := by
  have c35037 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35038 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35039 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_552_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_17
  simp only [← c35037, ← c35038, ← c35039] at e_552_17
  have hr := e_552_17
  linear_combination hr

theorem publicBatchWrapper86_f7305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 75) = a (.wire 29 47) * a (.virt 5471) := by
  have c35040 := (publicBatchWrapper86_copies1095 a h).1
  have c35041 := (publicBatchWrapper86_copies1095 a h).2.1
  have c35042 := (publicBatchWrapper86_copies1095 a h).2.2.1
  have e_552_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_18
  simp only [← c35040, ← c35041, ← c35042] at e_552_18
  have hr := e_552_18
  linear_combination hr

theorem publicBatchWrapper86_f7306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 552 79) = a (.wire 29 47) * a (.virt 5472) := by
  have c35043 := (publicBatchWrapper86_copies1095 a h).2.2.2.1
  have c35044 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.1
  have c35045 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.1
  have e_552_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row552 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_552_19
  simp only [← c35043, ← c35044, ← c35045] at e_552_19
  have hr := e_552_19
  linear_combination hr

theorem publicBatchWrapper86_f7307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 3) = a (.wire 29 47) * a (.virt 5473) := by
  have c35046 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.1
  have c35047 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.1
  have c35048 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.1
  have e_553_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_0
  simp only [← c35046, ← c35047, ← c35048] at e_553_0
  have hr := e_553_0
  linear_combination hr

theorem publicBatchWrapper86_f7308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 7) = a (.wire 29 47) * a (.virt 5474) := by
  have c35049 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.1
  have c35050 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35051 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_1
  simp only [← c35049, ← c35050, ← c35051] at e_553_1
  have hr := e_553_1
  linear_combination hr

theorem publicBatchWrapper86_f7309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 11) = a (.wire 29 47) * a (.virt 5475) := by
  have c35052 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35053 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35054 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_2
  simp only [← c35052, ← c35053, ← c35054] at e_553_2
  have hr := e_553_2
  linear_combination hr

theorem publicBatchWrapper86_f7310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 15) = a (.wire 29 47) * a (.virt 5476) := by
  have c35055 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35056 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35057 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_3
  simp only [← c35055, ← c35056, ← c35057] at e_553_3
  have hr := e_553_3
  linear_combination hr

theorem publicBatchWrapper86_f7311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 19) = a (.wire 29 47) * a (.virt 5477) := by
  have c35058 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35059 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35060 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_4
  simp only [← c35058, ← c35059, ← c35060] at e_553_4
  have hr := e_553_4
  linear_combination hr

theorem publicBatchWrapper86_f7312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 23) = a (.wire 29 47) * a (.virt 5478) := by
  have c35061 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35062 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35063 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_5
  simp only [← c35061, ← c35062, ← c35063] at e_553_5
  have hr := e_553_5
  linear_combination hr

theorem publicBatchWrapper86_f7313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 27) = a (.wire 29 47) * a (.virt 5479) := by
  have c35064 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35065 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35066 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_6
  simp only [← c35064, ← c35065, ← c35066] at e_553_6
  have hr := e_553_6
  linear_combination hr

theorem publicBatchWrapper86_f7314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 31) = a (.wire 29 47) * a (.virt 5480) := by
  have c35067 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35068 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35069 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_7
  simp only [← c35067, ← c35068, ← c35069] at e_553_7
  have hr := e_553_7
  linear_combination hr

theorem publicBatchWrapper86_f7315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 35) = a (.wire 29 47) * a (.virt 5481) := by
  have c35070 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35071 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35072 := (publicBatchWrapper86_copies1096 a h).1
  have e_553_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_8
  simp only [← c35070, ← c35071, ← c35072] at e_553_8
  have hr := e_553_8
  linear_combination hr

theorem publicBatchWrapper86_f7316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 39) = a (.wire 29 47) * a (.virt 5482) := by
  have c35073 := (publicBatchWrapper86_copies1096 a h).2.1
  have c35074 := (publicBatchWrapper86_copies1096 a h).2.2.1
  have c35075 := (publicBatchWrapper86_copies1096 a h).2.2.2.1
  have e_553_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_9
  simp only [← c35073, ← c35074, ← c35075] at e_553_9
  have hr := e_553_9
  linear_combination hr

theorem publicBatchWrapper86_f7317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 43) = a (.wire 29 47) * a (.virt 5483) := by
  have c35076 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.1
  have c35077 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.1
  have c35078 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.1
  have e_553_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_10
  simp only [← c35076, ← c35077, ← c35078] at e_553_10
  have hr := e_553_10
  linear_combination hr

theorem publicBatchWrapper86_f7318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 47) = a (.wire 29 47) * a (.virt 5484) := by
  have c35079 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.1
  have c35080 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.1
  have c35081 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.1
  have e_553_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_11
  simp only [← c35079, ← c35080, ← c35081] at e_553_11
  have hr := e_553_11
  linear_combination hr

theorem publicBatchWrapper86_f7319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 51) = a (.wire 29 47) * a (.virt 5485) := by
  have c35082 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35083 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35084 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_12
  simp only [← c35082, ← c35083, ← c35084] at e_553_12
  have hr := e_553_12
  linear_combination hr

theorem publicBatchWrapper86_f7320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 55) = a (.wire 29 47) * a (.virt 5486) := by
  have c35085 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35086 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35087 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_13
  simp only [← c35085, ← c35086, ← c35087] at e_553_13
  have hr := e_553_13
  linear_combination hr

theorem publicBatchWrapper86_f7321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 59) = a (.wire 29 47) * a (.virt 5487) := by
  have c35088 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35089 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35090 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_14
  simp only [← c35088, ← c35089, ← c35090] at e_553_14
  have hr := e_553_14
  linear_combination hr

theorem publicBatchWrapper86_f7322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 63) = a (.wire 29 47) * a (.virt 5488) := by
  have c35091 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35092 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35093 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_15
  simp only [← c35091, ← c35092, ← c35093] at e_553_15
  have hr := e_553_15
  linear_combination hr

theorem publicBatchWrapper86_f7323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 67) = a (.wire 29 47) * a (.virt 5489) := by
  have c35094 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35095 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35096 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_16
  simp only [← c35094, ← c35095, ← c35096] at e_553_16
  have hr := e_553_16
  linear_combination hr

theorem publicBatchWrapper86_f7324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 71) = a (.wire 29 47) * a (.virt 5490) := by
  have c35097 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35098 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35099 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_17
  simp only [← c35097, ← c35098, ← c35099] at e_553_17
  have hr := e_553_17
  linear_combination hr

theorem publicBatchWrapper86_f7325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 75) = a (.wire 29 47) * a (.virt 5491) := by
  have c35100 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35101 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35102 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_18
  simp only [← c35100, ← c35101, ← c35102] at e_553_18
  have hr := e_553_18
  linear_combination hr

theorem publicBatchWrapper86_f7326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 79) = a (.wire 29 47) * a (.virt 5492) := by
  have c35103 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35104 := (publicBatchWrapper86_copies1097 a h).1
  have c35105 := (publicBatchWrapper86_copies1097 a h).2.1
  have e_553_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_19
  simp only [← c35103, ← c35104, ← c35105] at e_553_19
  have hr := e_553_19
  linear_combination hr

theorem publicBatchWrapper86_f7327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 3) = a (.wire 29 47) * a (.virt 5493) := by
  have c35106 := (publicBatchWrapper86_copies1097 a h).2.2.1
  have c35107 := (publicBatchWrapper86_copies1097 a h).2.2.2.1
  have c35108 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.1
  have e_554_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_0
  simp only [← c35106, ← c35107, ← c35108] at e_554_0
  have hr := e_554_0
  linear_combination hr

theorem publicBatchWrapper86_f7328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 7) = a (.wire 29 47) * a (.virt 5494) := by
  have c35109 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.1
  have c35110 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.1
  have c35111 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.1
  have e_554_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_1
  simp only [← c35109, ← c35110, ← c35111] at e_554_1
  have hr := e_554_1
  linear_combination hr

theorem publicBatchWrapper86_f7329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 11) = a (.wire 29 47) * a (.virt 5495) := by
  have c35112 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.1
  have c35113 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.1
  have c35114 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_554_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_2
  simp only [← c35112, ← c35113, ← c35114] at e_554_2
  have hr := e_554_2
  linear_combination hr

theorem publicBatchWrapper86_f7330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 15) = a (.wire 29 47) * a (.virt 5496) := by
  have c35115 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35116 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35117 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_3
  simp only [← c35115, ← c35116, ← c35117] at e_554_3
  have hr := e_554_3
  linear_combination hr

theorem publicBatchWrapper86_f7331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 19) = a (.wire 29 47) * a (.virt 5497) := by
  have c35118 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35119 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35120 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_4
  simp only [← c35118, ← c35119, ← c35120] at e_554_4
  have hr := e_554_4
  linear_combination hr

theorem publicBatchWrapper86_f7332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 23) = a (.wire 29 47) * a (.virt 5498) := by
  have c35121 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35122 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35123 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_5
  simp only [← c35121, ← c35122, ← c35123] at e_554_5
  have hr := e_554_5
  linear_combination hr

theorem publicBatchWrapper86_f7333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 27) = a (.wire 29 47) * a (.virt 5499) := by
  have c35124 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35125 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35126 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_6
  simp only [← c35124, ← c35125, ← c35126] at e_554_6
  have hr := e_554_6
  linear_combination hr

theorem publicBatchWrapper86_f7334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 31) = a (.wire 29 47) * a (.virt 5500) := by
  have c35127 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35128 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35129 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_7
  simp only [← c35127, ← c35128, ← c35129] at e_554_7
  have hr := e_554_7
  linear_combination hr

theorem publicBatchWrapper86_f7335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 35) = a (.wire 29 47) * a (.virt 5501) := by
  have c35130 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35131 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35132 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_8
  simp only [← c35130, ← c35131, ← c35132] at e_554_8
  have hr := e_554_8
  linear_combination hr

theorem publicBatchWrapper86_f7336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 39) = a (.wire 29 47) * a (.virt 5502) := by
  have c35133 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35134 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35135 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_554_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_9
  simp only [← c35133, ← c35134, ← c35135] at e_554_9
  have hr := e_554_9
  linear_combination hr

theorem publicBatchWrapper86_f7337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 43) = a (.wire 29 47) * a (.virt 5503) := by
  have c35136 := (publicBatchWrapper86_copies1098 a h).1
  have c35137 := (publicBatchWrapper86_copies1098 a h).2.1
  have c35138 := (publicBatchWrapper86_copies1098 a h).2.2.1
  have e_554_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_10
  simp only [← c35136, ← c35137, ← c35138] at e_554_10
  have hr := e_554_10
  linear_combination hr

theorem publicBatchWrapper86_f7338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 47) = a (.wire 29 47) * a (.virt 5504) := by
  have c35139 := (publicBatchWrapper86_copies1098 a h).2.2.2.1
  have c35140 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.1
  have c35141 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.1
  have e_554_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_11
  simp only [← c35139, ← c35140, ← c35141] at e_554_11
  have hr := e_554_11
  linear_combination hr

theorem publicBatchWrapper86_f7339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 51) = a (.wire 29 47) * a (.virt 5505) := by
  have c35142 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.1
  have c35143 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.1
  have c35144 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.1
  have e_554_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_12
  simp only [← c35142, ← c35143, ← c35144] at e_554_12
  have hr := e_554_12
  linear_combination hr

theorem publicBatchWrapper86_f7340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 55) = a (.wire 29 47) * a (.virt 5506) := by
  have c35145 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.1
  have c35146 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35147 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_13
  simp only [← c35145, ← c35146, ← c35147] at e_554_13
  have hr := e_554_13
  linear_combination hr

theorem publicBatchWrapper86_f7341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 59) = a (.wire 29 47) * a (.virt 5507) := by
  have c35148 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35149 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35150 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_14
  simp only [← c35148, ← c35149, ← c35150] at e_554_14
  have hr := e_554_14
  linear_combination hr

theorem publicBatchWrapper86_f7342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 63) = a (.wire 29 47) * a (.virt 5508) := by
  have c35151 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35152 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35153 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_15
  simp only [← c35151, ← c35152, ← c35153] at e_554_15
  have hr := e_554_15
  linear_combination hr

theorem publicBatchWrapper86_f7343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 67) = a (.wire 29 47) * a (.virt 5509) := by
  have c35154 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35155 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35156 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_16
  simp only [← c35154, ← c35155, ← c35156] at e_554_16
  have hr := e_554_16
  linear_combination hr

theorem publicBatchWrapper86_f7344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 71) = a (.wire 29 47) * a (.virt 5510) := by
  have c35157 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35158 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35159 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_17
  simp only [← c35157, ← c35158, ← c35159] at e_554_17
  have hr := e_554_17
  linear_combination hr

theorem publicBatchWrapper86_f7345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 75) = a (.wire 29 47) * a (.virt 5511) := by
  have c35160 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35161 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35162 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_18
  simp only [← c35160, ← c35161, ← c35162] at e_554_18
  have hr := e_554_18
  linear_combination hr

theorem publicBatchWrapper86_f7346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 79) = a (.wire 29 47) * a (.virt 5512) := by
  have c35163 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35164 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35165 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_19
  simp only [← c35163, ← c35164, ← c35165] at e_554_19
  have hr := e_554_19
  linear_combination hr

theorem publicBatchWrapper86_f7347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 3) = a (.wire 29 47) * a (.virt 5513) := by
  have c35166 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35167 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35168 := (publicBatchWrapper86_copies1099 a h).1
  have e_555_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_0
  simp only [← c35166, ← c35167, ← c35168] at e_555_0
  have hr := e_555_0
  linear_combination hr

theorem publicBatchWrapper86_f7348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 7) = a (.wire 29 47) * a (.virt 5514) := by
  have c35169 := (publicBatchWrapper86_copies1099 a h).2.1
  have c35170 := (publicBatchWrapper86_copies1099 a h).2.2.1
  have c35171 := (publicBatchWrapper86_copies1099 a h).2.2.2.1
  have e_555_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_1
  simp only [← c35169, ← c35170, ← c35171] at e_555_1
  have hr := e_555_1
  linear_combination hr

theorem publicBatchWrapper86_f7349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 11) = a (.wire 29 47) * a (.virt 5515) := by
  have c35172 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.1
  have c35173 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.1
  have c35174 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.1
  have e_555_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_2
  simp only [← c35172, ← c35173, ← c35174] at e_555_2
  have hr := e_555_2
  linear_combination hr

theorem publicBatchWrapper86_f7350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 15) = a (.wire 29 47) * a (.virt 5516) := by
  have c35175 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.1
  have c35176 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.1
  have c35177 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.1
  have e_555_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_3
  simp only [← c35175, ← c35176, ← c35177] at e_555_3
  have hr := e_555_3
  linear_combination hr

theorem publicBatchWrapper86_f7351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 19) = a (.wire 29 47) * a (.virt 5517) := by
  have c35178 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35179 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35180 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_4
  simp only [← c35178, ← c35179, ← c35180] at e_555_4
  have hr := e_555_4
  linear_combination hr

theorem publicBatchWrapper86_f7352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 23) = a (.wire 29 47) * a (.virt 5518) := by
  have c35181 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35182 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35183 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_5
  simp only [← c35181, ← c35182, ← c35183] at e_555_5
  have hr := e_555_5
  linear_combination hr

theorem publicBatchWrapper86_f7353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 27) = a (.wire 29 47) * a (.virt 5519) := by
  have c35184 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35185 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35186 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_6
  simp only [← c35184, ← c35185, ← c35186] at e_555_6
  have hr := e_555_6
  linear_combination hr

theorem publicBatchWrapper86_f7354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 31) = a (.wire 29 47) * a (.virt 5520) := by
  have c35187 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35188 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35189 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_7
  simp only [← c35187, ← c35188, ← c35189] at e_555_7
  have hr := e_555_7
  linear_combination hr

theorem publicBatchWrapper86_f7355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 35) = a (.wire 29 47) * a (.virt 5521) := by
  have c35190 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35191 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35192 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_8
  simp only [← c35190, ← c35191, ← c35192] at e_555_8
  have hr := e_555_8
  linear_combination hr

theorem publicBatchWrapper86_f7356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 39) = a (.wire 29 47) * a (.virt 5522) := by
  have c35193 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35194 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35195 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_9
  simp only [← c35193, ← c35194, ← c35195] at e_555_9
  have hr := e_555_9
  linear_combination hr

theorem publicBatchWrapper86_f7357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 43) = a (.wire 29 47) * a (.virt 5523) := by
  have c35196 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35197 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35198 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_10
  simp only [← c35196, ← c35197, ← c35198] at e_555_10
  have hr := e_555_10
  linear_combination hr

theorem publicBatchWrapper86_f7358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 47) = a (.wire 29 47) * a (.virt 5524) := by
  have c35199 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35200 := (publicBatchWrapper86_copies1100 a h).1
  have c35201 := (publicBatchWrapper86_copies1100 a h).2.1
  have e_555_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_11
  simp only [← c35199, ← c35200, ← c35201] at e_555_11
  have hr := e_555_11
  linear_combination hr

theorem publicBatchWrapper86_f7359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 51) = a (.wire 29 47) * a (.virt 5525) := by
  have c35202 := (publicBatchWrapper86_copies1100 a h).2.2.1
  have c35203 := (publicBatchWrapper86_copies1100 a h).2.2.2.1
  have c35204 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.1
  have e_555_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_12
  simp only [← c35202, ← c35203, ← c35204] at e_555_12
  have hr := e_555_12
  linear_combination hr

theorem publicBatchWrapper86_f7360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 55) = a (.wire 29 47) * a (.virt 5526) := by
  have c35205 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.1
  have c35206 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.1
  have c35207 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.1
  have e_555_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_13
  simp only [← c35205, ← c35206, ← c35207] at e_555_13
  have hr := e_555_13
  linear_combination hr

theorem publicBatchWrapper86_f7361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 59) = a (.wire 29 47) * a (.virt 5527) := by
  have c35208 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.1
  have c35209 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.1
  have c35210 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_555_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_14
  simp only [← c35208, ← c35209, ← c35210] at e_555_14
  have hr := e_555_14
  linear_combination hr

theorem publicBatchWrapper86_f7362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 63) = a (.wire 29 47) * a (.virt 5528) := by
  have c35211 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35212 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35213 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_15
  simp only [← c35211, ← c35212, ← c35213] at e_555_15
  have hr := e_555_15
  linear_combination hr

theorem publicBatchWrapper86_f7363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 67) = a (.wire 29 47) * a (.virt 5529) := by
  have c35214 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35215 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35216 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_16
  simp only [← c35214, ← c35215, ← c35216] at e_555_16
  have hr := e_555_16
  linear_combination hr

theorem publicBatchWrapper86_f7364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 71) = a (.wire 29 47) * a (.virt 5530) := by
  have c35217 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35218 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35219 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_17
  simp only [← c35217, ← c35218, ← c35219] at e_555_17
  have hr := e_555_17
  linear_combination hr

theorem publicBatchWrapper86_f7365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 75) = a (.wire 29 47) * a (.virt 5531) := by
  have c35220 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35221 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35222 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_18
  simp only [← c35220, ← c35221, ← c35222] at e_555_18
  have hr := e_555_18
  linear_combination hr

theorem publicBatchWrapper86_f7366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 79) = a (.wire 29 47) * a (.virt 5532) := by
  have c35223 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35224 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35225 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_19
  simp only [← c35223, ← c35224, ← c35225] at e_555_19
  have hr := e_555_19
  linear_combination hr

theorem publicBatchWrapper86_f7367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 3) = a (.wire 29 47) * a (.virt 5533) := by
  have c35226 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35227 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35228 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_0
  simp only [← c35226, ← c35227, ← c35228] at e_556_0
  have hr := e_556_0
  linear_combination hr

theorem publicBatchWrapper86_f7368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 7) = a (.wire 29 47) * a (.virt 5534) := by
  have c35229 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35230 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35231 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_556_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_1
  simp only [← c35229, ← c35230, ← c35231] at e_556_1
  have hr := e_556_1
  linear_combination hr

theorem publicBatchWrapper86_f7369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 11) = a (.wire 29 47) * a (.virt 5535) := by
  have c35232 := (publicBatchWrapper86_copies1101 a h).1
  have c35233 := (publicBatchWrapper86_copies1101 a h).2.1
  have c35234 := (publicBatchWrapper86_copies1101 a h).2.2.1
  have e_556_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_2
  simp only [← c35232, ← c35233, ← c35234] at e_556_2
  have hr := e_556_2
  linear_combination hr

theorem publicBatchWrapper86_f7370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 15) = a (.wire 29 47) * a (.virt 5536) := by
  have c35235 := (publicBatchWrapper86_copies1101 a h).2.2.2.1
  have c35236 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.1
  have c35237 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.1
  have e_556_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_3
  simp only [← c35235, ← c35236, ← c35237] at e_556_3
  have hr := e_556_3
  linear_combination hr

theorem publicBatchWrapper86_f7371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 19) = a (.wire 29 47) * a (.virt 5537) := by
  have c35238 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.1
  have c35239 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.1
  have c35240 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.1
  have e_556_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_4
  simp only [← c35238, ← c35239, ← c35240] at e_556_4
  have hr := e_556_4
  linear_combination hr

theorem publicBatchWrapper86_f7372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 23) = a (.wire 29 47) * a (.virt 5538) := by
  have c35241 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.1
  have c35242 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35243 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_5
  simp only [← c35241, ← c35242, ← c35243] at e_556_5
  have hr := e_556_5
  linear_combination hr

theorem publicBatchWrapper86_f7373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 27) = a (.wire 29 47) * a (.virt 5539) := by
  have c35244 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35245 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35246 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_6
  simp only [← c35244, ← c35245, ← c35246] at e_556_6
  have hr := e_556_6
  linear_combination hr

theorem publicBatchWrapper86_f7374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 31) = a (.wire 29 47) * a (.virt 5540) := by
  have c35247 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35248 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35249 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_7
  simp only [← c35247, ← c35248, ← c35249] at e_556_7
  have hr := e_556_7
  linear_combination hr

theorem publicBatchWrapper86_f7375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 35) = a (.wire 29 47) * a (.virt 5541) := by
  have c35250 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35251 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35252 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_8
  simp only [← c35250, ← c35251, ← c35252] at e_556_8
  have hr := e_556_8
  linear_combination hr

theorem publicBatchWrapper86_f7376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 39) = a (.wire 29 47) * a (.virt 5542) := by
  have c35253 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35254 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35255 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_9
  simp only [← c35253, ← c35254, ← c35255] at e_556_9
  have hr := e_556_9
  linear_combination hr

theorem publicBatchWrapper86_f7377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 43) = a (.wire 29 47) * a (.virt 5543) := by
  have c35256 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35257 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35258 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_10
  simp only [← c35256, ← c35257, ← c35258] at e_556_10
  have hr := e_556_10
  linear_combination hr

theorem publicBatchWrapper86_f7378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 47) = a (.wire 29 47) * a (.virt 5544) := by
  have c35259 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35260 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35261 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_11
  simp only [← c35259, ← c35260, ← c35261] at e_556_11
  have hr := e_556_11
  linear_combination hr

theorem publicBatchWrapper86_f7379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 51) = a (.wire 29 47) * a (.virt 5545) := by
  have c35262 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35263 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35264 := (publicBatchWrapper86_copies1102 a h).1
  have e_556_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_12
  simp only [← c35262, ← c35263, ← c35264] at e_556_12
  have hr := e_556_12
  linear_combination hr

theorem publicBatchWrapper86_f7380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 55) = a (.wire 29 47) * a (.virt 5546) := by
  have c35265 := (publicBatchWrapper86_copies1102 a h).2.1
  have c35266 := (publicBatchWrapper86_copies1102 a h).2.2.1
  have c35267 := (publicBatchWrapper86_copies1102 a h).2.2.2.1
  have e_556_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_13
  simp only [← c35265, ← c35266, ← c35267] at e_556_13
  have hr := e_556_13
  linear_combination hr

theorem publicBatchWrapper86_f7381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 59) = a (.wire 29 47) * a (.virt 5547) := by
  have c35268 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.1
  have c35269 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.1
  have c35270 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.1
  have e_556_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_14
  simp only [← c35268, ← c35269, ← c35270] at e_556_14
  have hr := e_556_14
  linear_combination hr

theorem publicBatchWrapper86_f7382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 63) = a (.wire 29 47) * a (.virt 5548) := by
  have c35271 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.1
  have c35272 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.1
  have c35273 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.1
  have e_556_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_15
  simp only [← c35271, ← c35272, ← c35273] at e_556_15
  have hr := e_556_15
  linear_combination hr

theorem publicBatchWrapper86_f7383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 67) = a (.wire 29 47) * a (.virt 5549) := by
  have c35274 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35275 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35276 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_16
  simp only [← c35274, ← c35275, ← c35276] at e_556_16
  have hr := e_556_16
  linear_combination hr

theorem publicBatchWrapper86_f7384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 71) = a (.wire 29 47) * a (.virt 5550) := by
  have c35277 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35278 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35279 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_17
  simp only [← c35277, ← c35278, ← c35279] at e_556_17
  have hr := e_556_17
  linear_combination hr

theorem publicBatchWrapper86_f7385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 75) = a (.wire 29 47) * a (.virt 5551) := by
  have c35280 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35281 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35282 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_18
  simp only [← c35280, ← c35281, ← c35282] at e_556_18
  have hr := e_556_18
  linear_combination hr

theorem publicBatchWrapper86_f7386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 79) = a (.wire 29 47) * a (.virt 5552) := by
  have c35283 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35284 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35285 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_19
  simp only [← c35283, ← c35284, ← c35285] at e_556_19
  have hr := e_556_19
  linear_combination hr

theorem publicBatchWrapper86_f7387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 3) = a (.wire 29 47) * a (.virt 5553) := by
  have c35286 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35287 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35288 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_0
  simp only [← c35286, ← c35287, ← c35288] at e_557_0
  have hr := e_557_0
  linear_combination hr

theorem publicBatchWrapper86_f7388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 7) = a (.wire 29 47) * a (.virt 5554) := by
  have c35289 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35290 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35291 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_1
  simp only [← c35289, ← c35290, ← c35291] at e_557_1
  have hr := e_557_1
  linear_combination hr

theorem publicBatchWrapper86_f7389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 11) = a (.wire 29 47) * a (.virt 5555) := by
  have c35292 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35293 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35294 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_2
  simp only [← c35292, ← c35293, ← c35294] at e_557_2
  have hr := e_557_2
  linear_combination hr

theorem publicBatchWrapper86_f7390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 15) = a (.wire 29 47) * a (.virt 5556) := by
  have c35295 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35296 := (publicBatchWrapper86_copies1103 a h).1
  have c35297 := (publicBatchWrapper86_copies1103 a h).2.1
  have e_557_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_3
  simp only [← c35295, ← c35296, ← c35297] at e_557_3
  have hr := e_557_3
  linear_combination hr

theorem publicBatchWrapper86_f7391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 19) = a (.wire 29 47) * a (.virt 5557) := by
  have c35298 := (publicBatchWrapper86_copies1103 a h).2.2.1
  have c35299 := (publicBatchWrapper86_copies1103 a h).2.2.2.1
  have c35300 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.1
  have e_557_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_4
  simp only [← c35298, ← c35299, ← c35300] at e_557_4
  have hr := e_557_4
  linear_combination hr

theorem publicBatchWrapper86_f7392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 23) = a (.wire 29 47) * a (.virt 5558) := by
  have c35301 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.1
  have c35302 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.1
  have c35303 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.1
  have e_557_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_5
  simp only [← c35301, ← c35302, ← c35303] at e_557_5
  have hr := e_557_5
  linear_combination hr

theorem publicBatchWrapper86_f7393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 27) = a (.wire 29 47) * a (.virt 5559) := by
  have c35304 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.1
  have c35305 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.1
  have c35306 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_557_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_6
  simp only [← c35304, ← c35305, ← c35306] at e_557_6
  have hr := e_557_6
  linear_combination hr

theorem publicBatchWrapper86_f7394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 31) = a (.wire 29 47) * a (.virt 5560) := by
  have c35307 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35308 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35309 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_7
  simp only [← c35307, ← c35308, ← c35309] at e_557_7
  have hr := e_557_7
  linear_combination hr

theorem publicBatchWrapper86_f7395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 35) = a (.wire 29 47) * a (.virt 5561) := by
  have c35310 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35311 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35312 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_8
  simp only [← c35310, ← c35311, ← c35312] at e_557_8
  have hr := e_557_8
  linear_combination hr

theorem publicBatchWrapper86_f7396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 39) = a (.wire 29 47) * a (.virt 5562) := by
  have c35313 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35314 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35315 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_9
  simp only [← c35313, ← c35314, ← c35315] at e_557_9
  have hr := e_557_9
  linear_combination hr

theorem publicBatchWrapper86_f7397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 43) = a (.wire 29 47) * a (.virt 5563) := by
  have c35316 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35317 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35318 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_10
  simp only [← c35316, ← c35317, ← c35318] at e_557_10
  have hr := e_557_10
  linear_combination hr

theorem publicBatchWrapper86_f7398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 47) = a (.wire 29 47) * a (.virt 5564) := by
  have c35319 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35320 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35321 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_11
  simp only [← c35319, ← c35320, ← c35321] at e_557_11
  have hr := e_557_11
  linear_combination hr

theorem publicBatchWrapper86_f7399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 51) = a (.wire 29 47) * a (.virt 5565) := by
  have c35322 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35323 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35324 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_12
  simp only [← c35322, ← c35323, ← c35324] at e_557_12
  have hr := e_557_12
  linear_combination hr

theorem publicBatchWrapper86_f7400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 55) = a (.wire 29 47) * a (.virt 5566) := by
  have c35325 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35326 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35327 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_557_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_13
  simp only [← c35325, ← c35326, ← c35327] at e_557_13
  have hr := e_557_13
  linear_combination hr

theorem publicBatchWrapper86_f7401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 59) = a (.wire 29 47) * a (.virt 5567) := by
  have c35328 := (publicBatchWrapper86_copies1104 a h).1
  have c35329 := (publicBatchWrapper86_copies1104 a h).2.1
  have c35330 := (publicBatchWrapper86_copies1104 a h).2.2.1
  have e_557_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_14
  simp only [← c35328, ← c35329, ← c35330] at e_557_14
  have hr := e_557_14
  linear_combination hr

theorem publicBatchWrapper86_f7402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 63) = a (.wire 29 47) * a (.virt 5568) := by
  have c35331 := (publicBatchWrapper86_copies1104 a h).2.2.2.1
  have c35332 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.1
  have c35333 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.1
  have e_557_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_15
  simp only [← c35331, ← c35332, ← c35333] at e_557_15
  have hr := e_557_15
  linear_combination hr

theorem publicBatchWrapper86_f7403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 67) = a (.wire 29 47) * a (.virt 5569) := by
  have c35334 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.1
  have c35335 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.1
  have c35336 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.1
  have e_557_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_16
  simp only [← c35334, ← c35335, ← c35336] at e_557_16
  have hr := e_557_16
  linear_combination hr

theorem publicBatchWrapper86_f7404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 71) = a (.wire 31 3) * a (.virt 5610) := by
  have c35337 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.1
  have c35338 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35339 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_17
  simp only [← c35337, ← c35338, ← c35339] at e_557_17
  have hr := e_557_17
  linear_combination hr

theorem publicBatchWrapper86_f7405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 75) = a (.wire 31 3) * a (.virt 5611) := by
  have c35340 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35341 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35342 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_18
  simp only [← c35340, ← c35341, ← c35342] at e_557_18
  have hr := e_557_18
  linear_combination hr

theorem publicBatchWrapper86_f7406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 79) = a (.wire 31 3) * a (.virt 5612) := by
  have c35343 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35344 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35345 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_19
  simp only [← c35343, ← c35344, ← c35345] at e_557_19
  have hr := e_557_19
  linear_combination hr

theorem publicBatchWrapper86_f7407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 3) = a (.wire 31 3) * a (.virt 5613) := by
  have c35346 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35347 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35348 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_0
  simp only [← c35346, ← c35347, ← c35348] at e_558_0
  have hr := e_558_0
  linear_combination hr

theorem publicBatchWrapper86_f7408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 7) = a (.wire 31 3) * a (.virt 5614) := by
  have c35349 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35350 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35351 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_1
  simp only [← c35349, ← c35350, ← c35351] at e_558_1
  have hr := e_558_1
  linear_combination hr

theorem publicBatchWrapper86_f7409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 11) = a (.wire 31 3) * a (.virt 5615) := by
  have c35352 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35353 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35354 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_2
  simp only [← c35352, ← c35353, ← c35354] at e_558_2
  have hr := e_558_2
  linear_combination hr

theorem publicBatchWrapper86_f7410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 15) = a (.wire 31 3) * a (.virt 5616) := by
  have c35355 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35356 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35357 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_3
  simp only [← c35355, ← c35356, ← c35357] at e_558_3
  have hr := e_558_3
  linear_combination hr

theorem publicBatchWrapper86_f7411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 19) = a (.wire 31 3) * a (.virt 5617) := by
  have c35358 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35359 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35360 := (publicBatchWrapper86_copies1105 a h).1
  have e_558_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_4
  simp only [← c35358, ← c35359, ← c35360] at e_558_4
  have hr := e_558_4
  linear_combination hr

theorem publicBatchWrapper86_f7412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 23) = a (.wire 31 3) * a (.virt 5618) := by
  have c35361 := (publicBatchWrapper86_copies1105 a h).2.1
  have c35362 := (publicBatchWrapper86_copies1105 a h).2.2.1
  have c35363 := (publicBatchWrapper86_copies1105 a h).2.2.2.1
  have e_558_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_5
  simp only [← c35361, ← c35362, ← c35363] at e_558_5
  have hr := e_558_5
  linear_combination hr

theorem publicBatchWrapper86_f7413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 27) = a (.wire 31 3) * a (.virt 5619) := by
  have c35364 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.1
  have c35365 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.1
  have c35366 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.1
  have e_558_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_6
  simp only [← c35364, ← c35365, ← c35366] at e_558_6
  have hr := e_558_6
  linear_combination hr

theorem publicBatchWrapper86_f7414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 31) = a (.wire 31 3) * a (.virt 5620) := by
  have c35367 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.1
  have c35368 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.1
  have c35369 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.1
  have e_558_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_7
  simp only [← c35367, ← c35368, ← c35369] at e_558_7
  have hr := e_558_7
  linear_combination hr

theorem publicBatchWrapper86_f7415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 35) = a (.wire 31 3) * a (.virt 5621) := by
  have c35370 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35371 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35372 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_8
  simp only [← c35370, ← c35371, ← c35372] at e_558_8
  have hr := e_558_8
  linear_combination hr

theorem publicBatchWrapper86_f7416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 39) = a (.wire 31 3) * a (.virt 5622) := by
  have c35373 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35374 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35375 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_9
  simp only [← c35373, ← c35374, ← c35375] at e_558_9
  have hr := e_558_9
  linear_combination hr

theorem publicBatchWrapper86_f7417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 43) = a (.wire 31 3) * a (.virt 5623) := by
  have c35376 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35377 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35378 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_10
  simp only [← c35376, ← c35377, ← c35378] at e_558_10
  have hr := e_558_10
  linear_combination hr

theorem publicBatchWrapper86_f7418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 47) = a (.wire 31 3) * a (.virt 5624) := by
  have c35379 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35380 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35381 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_11
  simp only [← c35379, ← c35380, ← c35381] at e_558_11
  have hr := e_558_11
  linear_combination hr

theorem publicBatchWrapper86_f7419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 51) = a (.wire 31 3) * a (.virt 5625) := by
  have c35382 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35383 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35384 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_12
  simp only [← c35382, ← c35383, ← c35384] at e_558_12
  have hr := e_558_12
  linear_combination hr

theorem publicBatchWrapper86_f7420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 55) = a (.wire 31 3) * a (.virt 5626) := by
  have c35385 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35386 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35387 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_13
  simp only [← c35385, ← c35386, ← c35387] at e_558_13
  have hr := e_558_13
  linear_combination hr

theorem publicBatchWrapper86_f7421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 59) = a (.wire 31 3) * a (.virt 5627) := by
  have c35388 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35389 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35390 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_14
  simp only [← c35388, ← c35389, ← c35390] at e_558_14
  have hr := e_558_14
  linear_combination hr

theorem publicBatchWrapper86_f7422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 63) = a (.wire 31 3) * a (.virt 5628) := by
  have c35391 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35392 := (publicBatchWrapper86_copies1106 a h).1
  have c35393 := (publicBatchWrapper86_copies1106 a h).2.1
  have e_558_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_15
  simp only [← c35391, ← c35392, ← c35393] at e_558_15
  have hr := e_558_15
  linear_combination hr

theorem publicBatchWrapper86_f7423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 67) = a (.wire 31 3) * a (.virt 5629) := by
  have c35394 := (publicBatchWrapper86_copies1106 a h).2.2.1
  have c35395 := (publicBatchWrapper86_copies1106 a h).2.2.2.1
  have c35396 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.1
  have e_558_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_16
  simp only [← c35394, ← c35395, ← c35396] at e_558_16
  have hr := e_558_16
  linear_combination hr

theorem publicBatchWrapper86_f7424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 71) = a (.wire 31 3) * a (.virt 5630) := by
  have c35397 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.1
  have c35398 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.1
  have c35399 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.1
  have e_558_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_17
  simp only [← c35397, ← c35398, ← c35399] at e_558_17
  have hr := e_558_17
  linear_combination hr

theorem publicBatchWrapper86_f7425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 75) = a (.wire 31 3) * a (.virt 5631) := by
  have c35400 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.1
  have c35401 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.1
  have c35402 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_558_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_18
  simp only [← c35400, ← c35401, ← c35402] at e_558_18
  have hr := e_558_18
  linear_combination hr

theorem publicBatchWrapper86_f7426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 79) = a (.wire 31 3) * a (.virt 5632) := by
  have c35403 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35404 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35405 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_19
  simp only [← c35403, ← c35404, ← c35405] at e_558_19
  have hr := e_558_19
  linear_combination hr

theorem publicBatchWrapper86_f7427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 3) = a (.wire 31 3) * a (.virt 5633) := by
  have c35406 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35407 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35408 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_0
  simp only [← c35406, ← c35407, ← c35408] at e_559_0
  have hr := e_559_0
  linear_combination hr

theorem publicBatchWrapper86_f7428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 7) = a (.wire 31 3) * a (.virt 5634) := by
  have c35409 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35410 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35411 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_1
  simp only [← c35409, ← c35410, ← c35411] at e_559_1
  have hr := e_559_1
  linear_combination hr

theorem publicBatchWrapper86_f7429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 11) = a (.wire 31 3) * a (.virt 5635) := by
  have c35412 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35413 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35414 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_2
  simp only [← c35412, ← c35413, ← c35414] at e_559_2
  have hr := e_559_2
  linear_combination hr

theorem publicBatchWrapper86_f7430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 15) = a (.wire 31 3) * a (.virt 5636) := by
  have c35415 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35416 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35417 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_3
  simp only [← c35415, ← c35416, ← c35417] at e_559_3
  have hr := e_559_3
  linear_combination hr

theorem publicBatchWrapper86_f7431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 19) = a (.wire 31 3) * a (.virt 5637) := by
  have c35418 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35419 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35420 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_4
  simp only [← c35418, ← c35419, ← c35420] at e_559_4
  have hr := e_559_4
  linear_combination hr

theorem publicBatchWrapper86_f7432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 23) = a (.wire 31 3) * a (.virt 5638) := by
  have c35421 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35422 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35423 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_559_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_5
  simp only [← c35421, ← c35422, ← c35423] at e_559_5
  have hr := e_559_5
  linear_combination hr

theorem publicBatchWrapper86_f7433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 27) = a (.wire 31 3) * a (.virt 5639) := by
  have c35424 := (publicBatchWrapper86_copies1107 a h).1
  have c35425 := (publicBatchWrapper86_copies1107 a h).2.1
  have c35426 := (publicBatchWrapper86_copies1107 a h).2.2.1
  have e_559_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_6
  simp only [← c35424, ← c35425, ← c35426] at e_559_6
  have hr := e_559_6
  linear_combination hr

theorem publicBatchWrapper86_f7434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 31) = a (.wire 31 3) * a (.virt 5640) := by
  have c35427 := (publicBatchWrapper86_copies1107 a h).2.2.2.1
  have c35428 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.1
  have c35429 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.1
  have e_559_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_7
  simp only [← c35427, ← c35428, ← c35429] at e_559_7
  have hr := e_559_7
  linear_combination hr

theorem publicBatchWrapper86_f7435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 35) = a (.wire 31 3) * a (.virt 5641) := by
  have c35430 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.1
  have c35431 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.1
  have c35432 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.1
  have e_559_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_8
  simp only [← c35430, ← c35431, ← c35432] at e_559_8
  have hr := e_559_8
  linear_combination hr

theorem publicBatchWrapper86_f7436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 39) = a (.wire 31 3) * a (.virt 5642) := by
  have c35433 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.1
  have c35434 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35435 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_9
  simp only [← c35433, ← c35434, ← c35435] at e_559_9
  have hr := e_559_9
  linear_combination hr

theorem publicBatchWrapper86_f7437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 43) = a (.wire 31 3) * a (.virt 5643) := by
  have c35436 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35437 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35438 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_10
  simp only [← c35436, ← c35437, ← c35438] at e_559_10
  have hr := e_559_10
  linear_combination hr

theorem publicBatchWrapper86_f7438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 47) = a (.wire 31 3) * a (.virt 5644) := by
  have c35439 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35440 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35441 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_11
  simp only [← c35439, ← c35440, ← c35441] at e_559_11
  have hr := e_559_11
  linear_combination hr

theorem publicBatchWrapper86_f7439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 51) = a (.wire 31 3) * a (.virt 5645) := by
  have c35442 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35443 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35444 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_12
  simp only [← c35442, ← c35443, ← c35444] at e_559_12
  have hr := e_559_12
  linear_combination hr

theorem publicBatchWrapper86_f7440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 55) = a (.wire 31 3) * a (.virt 5646) := by
  have c35445 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35446 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35447 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_13
  simp only [← c35445, ← c35446, ← c35447] at e_559_13
  have hr := e_559_13
  linear_combination hr

theorem publicBatchWrapper86_f7441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 59) = a (.wire 31 3) * a (.virt 5647) := by
  have c35448 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35449 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35450 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_14
  simp only [← c35448, ← c35449, ← c35450] at e_559_14
  have hr := e_559_14
  linear_combination hr

theorem publicBatchWrapper86_f7442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 63) = a (.wire 31 3) * a (.virt 5648) := by
  have c35451 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35452 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35453 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_15
  simp only [← c35451, ← c35452, ← c35453] at e_559_15
  have hr := e_559_15
  linear_combination hr

theorem publicBatchWrapper86_f7443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 67) = a (.wire 31 3) * a (.virt 5649) := by
  have c35454 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35455 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35456 := (publicBatchWrapper86_copies1108 a h).1
  have e_559_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_16
  simp only [← c35454, ← c35455, ← c35456] at e_559_16
  have hr := e_559_16
  linear_combination hr

theorem publicBatchWrapper86_f7444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 71) = a (.wire 31 3) * a (.virt 5650) := by
  have c35457 := (publicBatchWrapper86_copies1108 a h).2.1
  have c35458 := (publicBatchWrapper86_copies1108 a h).2.2.1
  have c35459 := (publicBatchWrapper86_copies1108 a h).2.2.2.1
  have e_559_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_17
  simp only [← c35457, ← c35458, ← c35459] at e_559_17
  have hr := e_559_17
  linear_combination hr

theorem publicBatchWrapper86_f7445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 75) = a (.wire 31 3) * a (.virt 5651) := by
  have c35460 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.1
  have c35461 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.1
  have c35462 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.1
  have e_559_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_18
  simp only [← c35460, ← c35461, ← c35462] at e_559_18
  have hr := e_559_18
  linear_combination hr

theorem publicBatchWrapper86_f7446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 79) = a (.wire 31 3) * a (.virt 5652) := by
  have c35463 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.1
  have c35464 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.1
  have c35465 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.1
  have e_559_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_19
  simp only [← c35463, ← c35464, ← c35465] at e_559_19
  have hr := e_559_19
  linear_combination hr

theorem publicBatchWrapper86_f7447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 3) = a (.wire 31 3) * a (.virt 5653) := by
  have c35466 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35467 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35468 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_0
  simp only [← c35466, ← c35467, ← c35468] at e_560_0
  have hr := e_560_0
  linear_combination hr

theorem publicBatchWrapper86_f7448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 7) = a (.wire 31 3) * a (.virt 5654) := by
  have c35469 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35470 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35471 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_1
  simp only [← c35469, ← c35470, ← c35471] at e_560_1
  have hr := e_560_1
  linear_combination hr

theorem publicBatchWrapper86_f7449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 11) = a (.wire 31 3) * a (.virt 5655) := by
  have c35472 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35473 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35474 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_2
  simp only [← c35472, ← c35473, ← c35474] at e_560_2
  have hr := e_560_2
  linear_combination hr

theorem publicBatchWrapper86_f7450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 15) = a (.wire 31 3) * a (.virt 5656) := by
  have c35475 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35476 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35477 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_3
  simp only [← c35475, ← c35476, ← c35477] at e_560_3
  have hr := e_560_3
  linear_combination hr

theorem publicBatchWrapper86_f7451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 19) = a (.wire 31 3) * a (.virt 5657) := by
  have c35478 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35479 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35480 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_4
  simp only [← c35478, ← c35479, ← c35480] at e_560_4
  have hr := e_560_4
  linear_combination hr

theorem publicBatchWrapper86_f7452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 23) = a (.wire 31 3) * a (.virt 5658) := by
  have c35481 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35482 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35483 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_5
  simp only [← c35481, ← c35482, ← c35483] at e_560_5
  have hr := e_560_5
  linear_combination hr

theorem publicBatchWrapper86_f7453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 27) = a (.wire 31 3) * a (.virt 5659) := by
  have c35484 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35485 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35486 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_6
  simp only [← c35484, ← c35485, ← c35486] at e_560_6
  have hr := e_560_6
  linear_combination hr

theorem publicBatchWrapper86_f7454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 31) = a (.wire 31 3) * a (.virt 5660) := by
  have c35487 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35488 := (publicBatchWrapper86_copies1109 a h).1
  have c35489 := (publicBatchWrapper86_copies1109 a h).2.1
  have e_560_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_7
  simp only [← c35487, ← c35488, ← c35489] at e_560_7
  have hr := e_560_7
  linear_combination hr

theorem publicBatchWrapper86_f7455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 35) = a (.wire 31 3) * a (.virt 5661) := by
  have c35490 := (publicBatchWrapper86_copies1109 a h).2.2.1
  have c35491 := (publicBatchWrapper86_copies1109 a h).2.2.2.1
  have c35492 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.1
  have e_560_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_8
  simp only [← c35490, ← c35491, ← c35492] at e_560_8
  have hr := e_560_8
  linear_combination hr

theorem publicBatchWrapper86_f7456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 39) = a (.wire 31 3) * a (.virt 5662) := by
  have c35493 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.1
  have c35494 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.1
  have c35495 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.1
  have e_560_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_9
  simp only [← c35493, ← c35494, ← c35495] at e_560_9
  have hr := e_560_9
  linear_combination hr

theorem publicBatchWrapper86_f7457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 43) = a (.wire 31 3) * a (.virt 5663) := by
  have c35496 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.1
  have c35497 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.1
  have c35498 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_560_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_10
  simp only [← c35496, ← c35497, ← c35498] at e_560_10
  have hr := e_560_10
  linear_combination hr

theorem publicBatchWrapper86_f7458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 47) = a (.wire 31 3) * a (.virt 5664) := by
  have c35499 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35500 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35501 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_11
  simp only [← c35499, ← c35500, ← c35501] at e_560_11
  have hr := e_560_11
  linear_combination hr

theorem publicBatchWrapper86_f7459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 51) = a (.wire 31 3) * a (.virt 5665) := by
  have c35502 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35503 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35504 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_12
  simp only [← c35502, ← c35503, ← c35504] at e_560_12
  have hr := e_560_12
  linear_combination hr

theorem publicBatchWrapper86_f7460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 55) = a (.wire 31 3) * a (.virt 5666) := by
  have c35505 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35506 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35507 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_13
  simp only [← c35505, ← c35506, ← c35507] at e_560_13
  have hr := e_560_13
  linear_combination hr

theorem publicBatchWrapper86_f7461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 59) = a (.wire 31 3) * a (.virt 5667) := by
  have c35508 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35509 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35510 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_14
  simp only [← c35508, ← c35509, ← c35510] at e_560_14
  have hr := e_560_14
  linear_combination hr

theorem publicBatchWrapper86_f7462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 63) = a (.wire 31 3) * a (.virt 5668) := by
  have c35511 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35512 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35513 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_15
  simp only [← c35511, ← c35512, ← c35513] at e_560_15
  have hr := e_560_15
  linear_combination hr

theorem publicBatchWrapper86_f7463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 67) = a (.wire 31 3) * a (.virt 5669) := by
  have c35514 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35515 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35516 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_16
  simp only [← c35514, ← c35515, ← c35516] at e_560_16
  have hr := e_560_16
  linear_combination hr

theorem publicBatchWrapper86_f7464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 71) = a (.wire 31 3) * a (.virt 5670) := by
  have c35517 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35518 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35519 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_560_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_17
  simp only [← c35517, ← c35518, ← c35519] at e_560_17
  have hr := e_560_17
  linear_combination hr

theorem publicBatchWrapper86_f7465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 75) = a (.wire 31 3) * a (.virt 5671) := by
  have c35520 := (publicBatchWrapper86_copies1110 a h).1
  have c35521 := (publicBatchWrapper86_copies1110 a h).2.1
  have c35522 := (publicBatchWrapper86_copies1110 a h).2.2.1
  have e_560_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_18
  simp only [← c35520, ← c35521, ← c35522] at e_560_18
  have hr := e_560_18
  linear_combination hr

theorem publicBatchWrapper86_f7466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 79) = a (.wire 31 3) * a (.virt 5672) := by
  have c35523 := (publicBatchWrapper86_copies1110 a h).2.2.2.1
  have c35524 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.1
  have c35525 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.1
  have e_560_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_19
  simp only [← c35523, ← c35524, ← c35525] at e_560_19
  have hr := e_560_19
  linear_combination hr

theorem publicBatchWrapper86_f7467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 3) = a (.wire 31 3) * a (.virt 5673) := by
  have c35526 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.1
  have c35527 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.1
  have c35528 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.1
  have e_561_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_0
  simp only [← c35526, ← c35527, ← c35528] at e_561_0
  have hr := e_561_0
  linear_combination hr

theorem publicBatchWrapper86_f7468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 7) = a (.wire 31 3) * a (.virt 5674) := by
  have c35529 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.1
  have c35530 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35531 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_1
  simp only [← c35529, ← c35530, ← c35531] at e_561_1
  have hr := e_561_1
  linear_combination hr

theorem publicBatchWrapper86_f7469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 11) = a (.wire 31 3) * a (.virt 5675) := by
  have c35532 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35533 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35534 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_2
  simp only [← c35532, ← c35533, ← c35534] at e_561_2
  have hr := e_561_2
  linear_combination hr

theorem publicBatchWrapper86_f7470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 15) = a (.wire 31 3) * a (.virt 5676) := by
  have c35535 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35536 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35537 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_3
  simp only [← c35535, ← c35536, ← c35537] at e_561_3
  have hr := e_561_3
  linear_combination hr

theorem publicBatchWrapper86_f7471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 19) = a (.wire 31 3) * a (.virt 5677) := by
  have c35538 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35539 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35540 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_4
  simp only [← c35538, ← c35539, ← c35540] at e_561_4
  have hr := e_561_4
  linear_combination hr

theorem publicBatchWrapper86_f7472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 23) = a (.wire 31 3) * a (.virt 5678) := by
  have c35541 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35542 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35543 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_5
  simp only [← c35541, ← c35542, ← c35543] at e_561_5
  have hr := e_561_5
  linear_combination hr

theorem publicBatchWrapper86_f7473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 27) = a (.wire 31 3) * a (.virt 5679) := by
  have c35544 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35545 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35546 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_6
  simp only [← c35544, ← c35545, ← c35546] at e_561_6
  have hr := e_561_6
  linear_combination hr

theorem publicBatchWrapper86_f7474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 31) = a (.wire 31 3) * a (.virt 5680) := by
  have c35547 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35548 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35549 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_7
  simp only [← c35547, ← c35548, ← c35549] at e_561_7
  have hr := e_561_7
  linear_combination hr

theorem publicBatchWrapper86_f7475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 35) = a (.wire 31 3) * a (.virt 5681) := by
  have c35550 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35551 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35552 := (publicBatchWrapper86_copies1111 a h).1
  have e_561_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_8
  simp only [← c35550, ← c35551, ← c35552] at e_561_8
  have hr := e_561_8
  linear_combination hr

theorem publicBatchWrapper86_f7476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 39) = a (.wire 31 3) * a (.virt 5682) := by
  have c35553 := (publicBatchWrapper86_copies1111 a h).2.1
  have c35554 := (publicBatchWrapper86_copies1111 a h).2.2.1
  have c35555 := (publicBatchWrapper86_copies1111 a h).2.2.2.1
  have e_561_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_9
  simp only [← c35553, ← c35554, ← c35555] at e_561_9
  have hr := e_561_9
  linear_combination hr

theorem publicBatchWrapper86_f7477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 43) = a (.wire 31 3) * a (.virt 5683) := by
  have c35556 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.1
  have c35557 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.1
  have c35558 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.1
  have e_561_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_10
  simp only [← c35556, ← c35557, ← c35558] at e_561_10
  have hr := e_561_10
  linear_combination hr

theorem publicBatchWrapper86_f7478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 47) = a (.wire 31 3) * a (.virt 5684) := by
  have c35559 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.1
  have c35560 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.1
  have c35561 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.1
  have e_561_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_11
  simp only [← c35559, ← c35560, ← c35561] at e_561_11
  have hr := e_561_11
  linear_combination hr

theorem publicBatchWrapper86_f7479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 51) = a (.wire 31 3) * a (.virt 5685) := by
  have c35562 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35563 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35564 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_12
  simp only [← c35562, ← c35563, ← c35564] at e_561_12
  have hr := e_561_12
  linear_combination hr

theorem publicBatchWrapper86_f7480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 55) = a (.wire 31 3) * a (.virt 5686) := by
  have c35565 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35566 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35567 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_13
  simp only [← c35565, ← c35566, ← c35567] at e_561_13
  have hr := e_561_13
  linear_combination hr

theorem publicBatchWrapper86_f7481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 59) = a (.wire 31 3) * a (.virt 5687) := by
  have c35568 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35569 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35570 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_14
  simp only [← c35568, ← c35569, ← c35570] at e_561_14
  have hr := e_561_14
  linear_combination hr

theorem publicBatchWrapper86_f7482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 63) = a (.wire 31 3) * a (.virt 5688) := by
  have c35571 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35572 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35573 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_15
  simp only [← c35571, ← c35572, ← c35573] at e_561_15
  have hr := e_561_15
  linear_combination hr

theorem publicBatchWrapper86_f7483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 67) = a (.wire 31 3) * a (.virt 5689) := by
  have c35574 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35575 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35576 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_16
  simp only [← c35574, ← c35575, ← c35576] at e_561_16
  have hr := e_561_16
  linear_combination hr

theorem publicBatchWrapper86_f7484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 71) = a (.wire 31 3) * a (.virt 5690) := by
  have c35577 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35578 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35579 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_17
  simp only [← c35577, ← c35578, ← c35579] at e_561_17
  have hr := e_561_17
  linear_combination hr

theorem publicBatchWrapper86_f7485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 75) = a (.wire 31 3) * a (.virt 5691) := by
  have c35580 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35581 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35582 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_18
  simp only [← c35580, ← c35581, ← c35582] at e_561_18
  have hr := e_561_18
  linear_combination hr

theorem publicBatchWrapper86_f7486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 79) = a (.wire 31 3) * a (.virt 5692) := by
  have c35583 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35584 := (publicBatchWrapper86_copies1112 a h).1
  have c35585 := (publicBatchWrapper86_copies1112 a h).2.1
  have e_561_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_19
  simp only [← c35583, ← c35584, ← c35585] at e_561_19
  have hr := e_561_19
  linear_combination hr

theorem publicBatchWrapper86_f7487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 3) = a (.wire 31 3) * a (.virt 5693) := by
  have c35586 := (publicBatchWrapper86_copies1112 a h).2.2.1
  have c35587 := (publicBatchWrapper86_copies1112 a h).2.2.2.1
  have c35588 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.1
  have e_562_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_0
  simp only [← c35586, ← c35587, ← c35588] at e_562_0
  have hr := e_562_0
  linear_combination hr

theorem publicBatchWrapper86_f7488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 7) = a (.wire 31 3) * a (.virt 5694) := by
  have c35589 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.1
  have c35590 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.1
  have c35591 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.1
  have e_562_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_1
  simp only [← c35589, ← c35590, ← c35591] at e_562_1
  have hr := e_562_1
  linear_combination hr

theorem publicBatchWrapper86_f7489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 11) = a (.wire 31 3) * a (.virt 5695) := by
  have c35592 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.1
  have c35593 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.1
  have c35594 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_562_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_2
  simp only [← c35592, ← c35593, ← c35594] at e_562_2
  have hr := e_562_2
  linear_combination hr

theorem publicBatchWrapper86_f7490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 15) = a (.wire 31 3) * a (.virt 5696) := by
  have c35595 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35596 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35597 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_3
  simp only [← c35595, ← c35596, ← c35597] at e_562_3
  have hr := e_562_3
  linear_combination hr

theorem publicBatchWrapper86_f7491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 19) = a (.wire 31 3) * a (.virt 5697) := by
  have c35598 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35599 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35600 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_4
  simp only [← c35598, ← c35599, ← c35600] at e_562_4
  have hr := e_562_4
  linear_combination hr

theorem publicBatchWrapper86_f7492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 23) = a (.wire 31 3) * a (.virt 5698) := by
  have c35601 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35602 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35603 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_5
  simp only [← c35601, ← c35602, ← c35603] at e_562_5
  have hr := e_562_5
  linear_combination hr

theorem publicBatchWrapper86_f7493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 27) = a (.wire 31 3) * a (.virt 5699) := by
  have c35604 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35605 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35606 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_6
  simp only [← c35604, ← c35605, ← c35606] at e_562_6
  have hr := e_562_6
  linear_combination hr

theorem publicBatchWrapper86_f7494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 31) = a (.wire 31 3) * a (.virt 5700) := by
  have c35607 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35608 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35609 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_7
  simp only [← c35607, ← c35608, ← c35609] at e_562_7
  have hr := e_562_7
  linear_combination hr

theorem publicBatchWrapper86_f7495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 35) = a (.wire 31 3) * a (.virt 5701) := by
  have c35610 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35611 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35612 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_8
  simp only [← c35610, ← c35611, ← c35612] at e_562_8
  have hr := e_562_8
  linear_combination hr

theorem publicBatchWrapper86_f7496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 39) = a (.wire 31 3) * a (.virt 5702) := by
  have c35613 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35614 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35615 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_562_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_9
  simp only [← c35613, ← c35614, ← c35615] at e_562_9
  have hr := e_562_9
  linear_combination hr

theorem publicBatchWrapper86_f7497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 43) = a (.wire 31 3) * a (.virt 5703) := by
  have c35616 := (publicBatchWrapper86_copies1113 a h).1
  have c35617 := (publicBatchWrapper86_copies1113 a h).2.1
  have c35618 := (publicBatchWrapper86_copies1113 a h).2.2.1
  have e_562_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_10
  simp only [← c35616, ← c35617, ← c35618] at e_562_10
  have hr := e_562_10
  linear_combination hr

theorem publicBatchWrapper86_f7498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 47) = a (.wire 31 3) * a (.virt 5704) := by
  have c35619 := (publicBatchWrapper86_copies1113 a h).2.2.2.1
  have c35620 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.1
  have c35621 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.1
  have e_562_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_11
  simp only [← c35619, ← c35620, ← c35621] at e_562_11
  have hr := e_562_11
  linear_combination hr

theorem publicBatchWrapper86_f7499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 51) = a (.wire 31 3) * a (.virt 5705) := by
  have c35622 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.1
  have c35623 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.1
  have c35624 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.1
  have e_562_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_12
  simp only [← c35622, ← c35623, ← c35624] at e_562_12
  have hr := e_562_12
  linear_combination hr

theorem publicBatchWrapper86_f7500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 55) = a (.wire 31 3) * a (.virt 5706) := by
  have c35625 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.1
  have c35626 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35627 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_13
  simp only [← c35625, ← c35626, ← c35627] at e_562_13
  have hr := e_562_13
  linear_combination hr

theorem publicBatchWrapper86_f7501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 59) = a (.wire 31 3) * a (.virt 5707) := by
  have c35628 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35629 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35630 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_14
  simp only [← c35628, ← c35629, ← c35630] at e_562_14
  have hr := e_562_14
  linear_combination hr

theorem publicBatchWrapper86_f7502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 63) = a (.wire 31 3) * a (.virt 5708) := by
  have c35631 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35632 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35633 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_15
  simp only [← c35631, ← c35632, ← c35633] at e_562_15
  have hr := e_562_15
  linear_combination hr

theorem publicBatchWrapper86_f7503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 67) = a (.wire 31 3) * a (.virt 5709) := by
  have c35634 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35635 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35636 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_16
  simp only [← c35634, ← c35635, ← c35636] at e_562_16
  have hr := e_562_16
  linear_combination hr

theorem publicBatchWrapper86_f7504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 71) = a (.wire 31 3) * a (.virt 5710) := by
  have c35637 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35638 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35639 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_17
  simp only [← c35637, ← c35638, ← c35639] at e_562_17
  have hr := e_562_17
  linear_combination hr

theorem publicBatchWrapper86_f7505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 75) = a (.wire 31 3) * a (.virt 5711) := by
  have c35640 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35641 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35642 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_18
  simp only [← c35640, ← c35641, ← c35642] at e_562_18
  have hr := e_562_18
  linear_combination hr

theorem publicBatchWrapper86_f7506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 79) = a (.wire 31 3) * a (.virt 5712) := by
  have c35643 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35644 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35645 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_19
  simp only [← c35643, ← c35644, ← c35645] at e_562_19
  have hr := e_562_19
  linear_combination hr

theorem publicBatchWrapper86_f7507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 3) = a (.wire 31 3) * a (.virt 5713) := by
  have c35646 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35647 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35648 := (publicBatchWrapper86_copies1114 a h).1
  have e_563_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_0
  simp only [← c35646, ← c35647, ← c35648] at e_563_0
  have hr := e_563_0
  linear_combination hr

theorem publicBatchWrapper86_f7508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 7) = a (.wire 31 3) * a (.virt 5714) := by
  have c35649 := (publicBatchWrapper86_copies1114 a h).2.1
  have c35650 := (publicBatchWrapper86_copies1114 a h).2.2.1
  have c35651 := (publicBatchWrapper86_copies1114 a h).2.2.2.1
  have e_563_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_1
  simp only [← c35649, ← c35650, ← c35651] at e_563_1
  have hr := e_563_1
  linear_combination hr

theorem publicBatchWrapper86_f7509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 11) = a (.wire 31 3) * a (.virt 5715) := by
  have c35652 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.1
  have c35653 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.1
  have c35654 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.1
  have e_563_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_2
  simp only [← c35652, ← c35653, ← c35654] at e_563_2
  have hr := e_563_2
  linear_combination hr

theorem publicBatchWrapper86_f7510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 15) = a (.wire 31 3) * a (.virt 5716) := by
  have c35655 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.1
  have c35656 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.1
  have c35657 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.1
  have e_563_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_3
  simp only [← c35655, ← c35656, ← c35657] at e_563_3
  have hr := e_563_3
  linear_combination hr

theorem publicBatchWrapper86_f7511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 19) = a (.wire 31 3) * a (.virt 5717) := by
  have c35658 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35659 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35660 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_4
  simp only [← c35658, ← c35659, ← c35660] at e_563_4
  have hr := e_563_4
  linear_combination hr

theorem publicBatchWrapper86_f7512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 23) = a (.wire 31 3) * a (.virt 5718) := by
  have c35661 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35662 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35663 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_5
  simp only [← c35661, ← c35662, ← c35663] at e_563_5
  have hr := e_563_5
  linear_combination hr

theorem publicBatchWrapper86_f7513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 27) = a (.wire 31 3) * a (.virt 5719) := by
  have c35664 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35665 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35666 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_6
  simp only [← c35664, ← c35665, ← c35666] at e_563_6
  have hr := e_563_6
  linear_combination hr

theorem publicBatchWrapper86_f7514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 31) = a (.wire 31 3) * a (.virt 5720) := by
  have c35667 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35668 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35669 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_7
  simp only [← c35667, ← c35668, ← c35669] at e_563_7
  have hr := e_563_7
  linear_combination hr

theorem publicBatchWrapper86_f7515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 35) = a (.wire 31 3) * a (.virt 5721) := by
  have c35670 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35671 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35672 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_8
  simp only [← c35670, ← c35671, ← c35672] at e_563_8
  have hr := e_563_8
  linear_combination hr

theorem publicBatchWrapper86_f7516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 39) = a (.wire 31 3) * a (.virt 5722) := by
  have c35673 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35674 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35675 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_9
  simp only [← c35673, ← c35674, ← c35675] at e_563_9
  have hr := e_563_9
  linear_combination hr

theorem publicBatchWrapper86_f7517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 43) = a (.wire 31 3) * a (.virt 5723) := by
  have c35676 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35677 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35678 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_10
  simp only [← c35676, ← c35677, ← c35678] at e_563_10
  have hr := e_563_10
  linear_combination hr

theorem publicBatchWrapper86_f7518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 47) = a (.wire 31 3) * a (.virt 5724) := by
  have c35679 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35680 := (publicBatchWrapper86_copies1115 a h).1
  have c35681 := (publicBatchWrapper86_copies1115 a h).2.1
  have e_563_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_11
  simp only [← c35679, ← c35680, ← c35681] at e_563_11
  have hr := e_563_11
  linear_combination hr

theorem publicBatchWrapper86_f7519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 51) = a (.wire 31 3) * a (.virt 5725) := by
  have c35682 := (publicBatchWrapper86_copies1115 a h).2.2.1
  have c35683 := (publicBatchWrapper86_copies1115 a h).2.2.2.1
  have c35684 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.1
  have e_563_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_12
  simp only [← c35682, ← c35683, ← c35684] at e_563_12
  have hr := e_563_12
  linear_combination hr

theorem publicBatchWrapper86_f7520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 55) = a (.wire 31 3) * a (.virt 5726) := by
  have c35685 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.1
  have c35686 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.1
  have c35687 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.1
  have e_563_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_13
  simp only [← c35685, ← c35686, ← c35687] at e_563_13
  have hr := e_563_13
  linear_combination hr

theorem publicBatchWrapper86_f7521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 59) = a (.wire 31 3) * a (.virt 5727) := by
  have c35688 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.1
  have c35689 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.1
  have c35690 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_563_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_14
  simp only [← c35688, ← c35689, ← c35690] at e_563_14
  have hr := e_563_14
  linear_combination hr

theorem publicBatchWrapper86_f7522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 63) = a (.wire 31 3) * a (.virt 5728) := by
  have c35691 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35692 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35693 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_15
  simp only [← c35691, ← c35692, ← c35693] at e_563_15
  have hr := e_563_15
  linear_combination hr

theorem publicBatchWrapper86_f7523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 67) = a (.wire 31 3) * a (.virt 5729) := by
  have c35694 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35695 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35696 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_16
  simp only [← c35694, ← c35695, ← c35696] at e_563_16
  have hr := e_563_16
  linear_combination hr

theorem publicBatchWrapper86_f7524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 71) = a (.wire 31 3) * a (.virt 5730) := by
  have c35697 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35698 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35699 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_17
  simp only [← c35697, ← c35698, ← c35699] at e_563_17
  have hr := e_563_17
  linear_combination hr

theorem publicBatchWrapper86_f7525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 75) = a (.wire 31 3) * a (.virt 5731) := by
  have c35700 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35701 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35702 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_18
  simp only [← c35700, ← c35701, ← c35702] at e_563_18
  have hr := e_563_18
  linear_combination hr

theorem publicBatchWrapper86_f7526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 79) = a (.wire 31 3) * a (.virt 5732) := by
  have c35703 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35704 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35705 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_19
  simp only [← c35703, ← c35704, ← c35705] at e_563_19
  have hr := e_563_19
  linear_combination hr

theorem publicBatchWrapper86_f7527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 3) = a (.wire 31 3) * a (.virt 5733) := by
  have c35706 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35707 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35708 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_0
  simp only [← c35706, ← c35707, ← c35708] at e_564_0
  have hr := e_564_0
  linear_combination hr

theorem publicBatchWrapper86_f7528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 7) = a (.wire 31 3) * a (.virt 5734) := by
  have c35709 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35710 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35711 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_564_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_1
  simp only [← c35709, ← c35710, ← c35711] at e_564_1
  have hr := e_564_1
  linear_combination hr

theorem publicBatchWrapper86_f7529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 11) = a (.wire 31 3) * a (.virt 5735) := by
  have c35712 := (publicBatchWrapper86_copies1116 a h).1
  have c35713 := (publicBatchWrapper86_copies1116 a h).2.1
  have c35714 := (publicBatchWrapper86_copies1116 a h).2.2.1
  have e_564_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_2
  simp only [← c35712, ← c35713, ← c35714] at e_564_2
  have hr := e_564_2
  linear_combination hr

theorem publicBatchWrapper86_f7530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 15) = a (.wire 31 3) * a (.virt 5736) := by
  have c35715 := (publicBatchWrapper86_copies1116 a h).2.2.2.1
  have c35716 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.1
  have c35717 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.1
  have e_564_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_3
  simp only [← c35715, ← c35716, ← c35717] at e_564_3
  have hr := e_564_3
  linear_combination hr

theorem publicBatchWrapper86_f7531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 19) = a (.wire 31 3) * a (.virt 5737) := by
  have c35718 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.1
  have c35719 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.1
  have c35720 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.1
  have e_564_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_4
  simp only [← c35718, ← c35719, ← c35720] at e_564_4
  have hr := e_564_4
  linear_combination hr

theorem publicBatchWrapper86_f7532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 23) = a (.wire 31 3) * a (.virt 5738) := by
  have c35721 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.1
  have c35722 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35723 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_5
  simp only [← c35721, ← c35722, ← c35723] at e_564_5
  have hr := e_564_5
  linear_combination hr

theorem publicBatchWrapper86_f7533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 27) = a (.wire 31 3) * a (.virt 5739) := by
  have c35724 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35725 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35726 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_6
  simp only [← c35724, ← c35725, ← c35726] at e_564_6
  have hr := e_564_6
  linear_combination hr

theorem publicBatchWrapper86_f7534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 31) = a (.wire 31 3) * a (.virt 5740) := by
  have c35727 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35728 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35729 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_7
  simp only [← c35727, ← c35728, ← c35729] at e_564_7
  have hr := e_564_7
  linear_combination hr

theorem publicBatchWrapper86_f7535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 35) = a (.wire 31 3) * a (.virt 5741) := by
  have c35730 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35731 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35732 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_8
  simp only [← c35730, ← c35731, ← c35732] at e_564_8
  have hr := e_564_8
  linear_combination hr

theorem publicBatchWrapper86_f7536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 39) = a (.wire 31 3) * a (.virt 5742) := by
  have c35733 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35734 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35735 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_9
  simp only [← c35733, ← c35734, ← c35735] at e_564_9
  have hr := e_564_9
  linear_combination hr

theorem publicBatchWrapper86_f7537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 43) = a (.wire 31 3) * a (.virt 5743) := by
  have c35736 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35737 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35738 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_10
  simp only [← c35736, ← c35737, ← c35738] at e_564_10
  have hr := e_564_10
  linear_combination hr

theorem publicBatchWrapper86_f7538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 47) = a (.wire 31 3) * a (.virt 5744) := by
  have c35739 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35740 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35741 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_11
  simp only [← c35739, ← c35740, ← c35741] at e_564_11
  have hr := e_564_11
  linear_combination hr

theorem publicBatchWrapper86_f7539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 51) = a (.wire 31 3) * a (.virt 5745) := by
  have c35742 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35743 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35744 := (publicBatchWrapper86_copies1117 a h).1
  have e_564_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_12
  simp only [← c35742, ← c35743, ← c35744] at e_564_12
  have hr := e_564_12
  linear_combination hr

theorem publicBatchWrapper86_f7540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 55) = a (.wire 31 3) * a (.virt 5746) := by
  have c35745 := (publicBatchWrapper86_copies1117 a h).2.1
  have c35746 := (publicBatchWrapper86_copies1117 a h).2.2.1
  have c35747 := (publicBatchWrapper86_copies1117 a h).2.2.2.1
  have e_564_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_13
  simp only [← c35745, ← c35746, ← c35747] at e_564_13
  have hr := e_564_13
  linear_combination hr

theorem publicBatchWrapper86_f7541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 59) = a (.wire 31 3) * a (.virt 5747) := by
  have c35748 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.1
  have c35749 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.1
  have c35750 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.1
  have e_564_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_14
  simp only [← c35748, ← c35749, ← c35750] at e_564_14
  have hr := e_564_14
  linear_combination hr

theorem publicBatchWrapper86_f7542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 63) = a (.wire 31 3) * a (.virt 5748) := by
  have c35751 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.1
  have c35752 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.1
  have c35753 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.1
  have e_564_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_15
  simp only [← c35751, ← c35752, ← c35753] at e_564_15
  have hr := e_564_15
  linear_combination hr

theorem publicBatchWrapper86_f7543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 67) = a (.wire 31 3) * a (.virt 5749) := by
  have c35754 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35755 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35756 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_16
  simp only [← c35754, ← c35755, ← c35756] at e_564_16
  have hr := e_564_16
  linear_combination hr

theorem publicBatchWrapper86_f7544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 71) = a (.wire 31 3) * a (.virt 5750) := by
  have c35757 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35758 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35759 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_17
  simp only [← c35757, ← c35758, ← c35759] at e_564_17
  have hr := e_564_17
  linear_combination hr

theorem publicBatchWrapper86_f7545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 75) = a (.wire 31 3) * a (.virt 5751) := by
  have c35760 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35761 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35762 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_18
  simp only [← c35760, ← c35761, ← c35762] at e_564_18
  have hr := e_564_18
  linear_combination hr

theorem publicBatchWrapper86_f7546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 79) = a (.wire 31 3) * a (.virt 5752) := by
  have c35763 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35764 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35765 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_19
  simp only [← c35763, ← c35764, ← c35765] at e_564_19
  have hr := e_564_19
  linear_combination hr

theorem publicBatchWrapper86_f7547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 3) = a (.wire 31 3) * a (.virt 5753) := by
  have c35766 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35767 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35768 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_0
  simp only [← c35766, ← c35767, ← c35768] at e_565_0
  have hr := e_565_0
  linear_combination hr

theorem publicBatchWrapper86_f7548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 7) = a (.wire 31 3) * a (.virt 5754) := by
  have c35769 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35770 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35771 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_1
  simp only [← c35769, ← c35770, ← c35771] at e_565_1
  have hr := e_565_1
  linear_combination hr

theorem publicBatchWrapper86_f7549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 11) = a (.wire 31 3) * a (.virt 5755) := by
  have c35772 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35773 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35774 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_2
  simp only [← c35772, ← c35773, ← c35774] at e_565_2
  have hr := e_565_2
  linear_combination hr

theorem publicBatchWrapper86_f7550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 15) = a (.wire 31 3) * a (.virt 5756) := by
  have c35775 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35776 := (publicBatchWrapper86_copies1118 a h).1
  have c35777 := (publicBatchWrapper86_copies1118 a h).2.1
  have e_565_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_3
  simp only [← c35775, ← c35776, ← c35777] at e_565_3
  have hr := e_565_3
  linear_combination hr

theorem publicBatchWrapper86_f7551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 19) = a (.wire 31 3) * a (.virt 5757) := by
  have c35778 := (publicBatchWrapper86_copies1118 a h).2.2.1
  have c35779 := (publicBatchWrapper86_copies1118 a h).2.2.2.1
  have c35780 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.1
  have e_565_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_4
  simp only [← c35778, ← c35779, ← c35780] at e_565_4
  have hr := e_565_4
  linear_combination hr

theorem publicBatchWrapper86_f7552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 23) = a (.wire 31 3) * a (.virt 5758) := by
  have c35781 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.1
  have c35782 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.1
  have c35783 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.1
  have e_565_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_5
  simp only [← c35781, ← c35782, ← c35783] at e_565_5
  have hr := e_565_5
  linear_combination hr

theorem publicBatchWrapper86_f7553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 27) = a (.wire 31 3) * a (.virt 5759) := by
  have c35784 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.1
  have c35785 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.1
  have c35786 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_565_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_6
  simp only [← c35784, ← c35785, ← c35786] at e_565_6
  have hr := e_565_6
  linear_combination hr

theorem publicBatchWrapper86_f7554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 31) = a (.wire 31 3) * a (.virt 5760) := by
  have c35787 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35788 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35789 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_7
  simp only [← c35787, ← c35788, ← c35789] at e_565_7
  have hr := e_565_7
  linear_combination hr

theorem publicBatchWrapper86_f7555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 35) = a (.wire 31 3) * a (.virt 5761) := by
  have c35790 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35791 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35792 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_8
  simp only [← c35790, ← c35791, ← c35792] at e_565_8
  have hr := e_565_8
  linear_combination hr

theorem publicBatchWrapper86_f7556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 39) = a (.wire 31 3) * a (.virt 5762) := by
  have c35793 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35794 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35795 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_9
  simp only [← c35793, ← c35794, ← c35795] at e_565_9
  have hr := e_565_9
  linear_combination hr

theorem publicBatchWrapper86_f7557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 43) = a (.wire 31 3) * a (.virt 5763) := by
  have c35796 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35797 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35798 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_10
  simp only [← c35796, ← c35797, ← c35798] at e_565_10
  have hr := e_565_10
  linear_combination hr

theorem publicBatchWrapper86_f7558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 47) = a (.wire 31 3) * a (.virt 5764) := by
  have c35799 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35800 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35801 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_11
  simp only [← c35799, ← c35800, ← c35801] at e_565_11
  have hr := e_565_11
  linear_combination hr

theorem publicBatchWrapper86_f7559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 51) = a (.wire 31 3) * a (.virt 5765) := by
  have c35802 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35803 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35804 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_12
  simp only [← c35802, ← c35803, ← c35804] at e_565_12
  have hr := e_565_12
  linear_combination hr

theorem publicBatchWrapper86_f7560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 55) = a (.wire 31 3) * a (.virt 5766) := by
  have c35805 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35806 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35807 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_565_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_13
  simp only [← c35805, ← c35806, ← c35807] at e_565_13
  have hr := e_565_13
  linear_combination hr

theorem publicBatchWrapper86_f7561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 59) = a (.wire 31 3) * a (.virt 5767) := by
  have c35808 := (publicBatchWrapper86_copies1119 a h).1
  have c35809 := (publicBatchWrapper86_copies1119 a h).2.1
  have c35810 := (publicBatchWrapper86_copies1119 a h).2.2.1
  have e_565_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_14
  simp only [← c35808, ← c35809, ← c35810] at e_565_14
  have hr := e_565_14
  linear_combination hr

theorem publicBatchWrapper86_f7562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 63) = a (.wire 31 3) * a (.virt 5768) := by
  have c35811 := (publicBatchWrapper86_copies1119 a h).2.2.2.1
  have c35812 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.1
  have c35813 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.1
  have e_565_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_15
  simp only [← c35811, ← c35812, ← c35813] at e_565_15
  have hr := e_565_15
  linear_combination hr

theorem publicBatchWrapper86_f7563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 67) = a (.wire 31 3) * a (.virt 5769) := by
  have c35814 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.1
  have c35815 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.1
  have c35816 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.1
  have e_565_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_16
  simp only [← c35814, ← c35815, ← c35816] at e_565_16
  have hr := e_565_16
  linear_combination hr

theorem publicBatchWrapper86_f7564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 71) = a (.wire 31 39) * a (.virt 5810) := by
  have c35817 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.1
  have c35818 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35819 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_17
  simp only [← c35817, ← c35818, ← c35819] at e_565_17
  have hr := e_565_17
  linear_combination hr

theorem publicBatchWrapper86_f7565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 75) = a (.wire 31 39) * a (.virt 5811) := by
  have c35820 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35821 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35822 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_18
  simp only [← c35820, ← c35821, ← c35822] at e_565_18
  have hr := e_565_18
  linear_combination hr

theorem publicBatchWrapper86_f7566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 79) = a (.wire 31 39) * a (.virt 5812) := by
  have c35823 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35824 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35825 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_19
  simp only [← c35823, ← c35824, ← c35825] at e_565_19
  have hr := e_565_19
  linear_combination hr

theorem publicBatchWrapper86_f7567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 3) = a (.wire 31 39) * a (.virt 5813) := by
  have c35826 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35827 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35828 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_0
  simp only [← c35826, ← c35827, ← c35828] at e_566_0
  have hr := e_566_0
  linear_combination hr

theorem publicBatchWrapper86_f7568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 7) = a (.wire 31 39) * a (.virt 5814) := by
  have c35829 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35830 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35831 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_1
  simp only [← c35829, ← c35830, ← c35831] at e_566_1
  have hr := e_566_1
  linear_combination hr

theorem publicBatchWrapper86_f7569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 11) = a (.wire 31 39) * a (.virt 5815) := by
  have c35832 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35833 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35834 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_2
  simp only [← c35832, ← c35833, ← c35834] at e_566_2
  have hr := e_566_2
  linear_combination hr

theorem publicBatchWrapper86_f7570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 15) = a (.wire 31 39) * a (.virt 5816) := by
  have c35835 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35836 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35837 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_3
  simp only [← c35835, ← c35836, ← c35837] at e_566_3
  have hr := e_566_3
  linear_combination hr

theorem publicBatchWrapper86_f7571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 19) = a (.wire 31 39) * a (.virt 5817) := by
  have c35838 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35839 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35840 := (publicBatchWrapper86_copies1120 a h).1
  have e_566_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_4
  simp only [← c35838, ← c35839, ← c35840] at e_566_4
  have hr := e_566_4
  linear_combination hr

theorem publicBatchWrapper86_f7572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 23) = a (.wire 31 39) * a (.virt 5818) := by
  have c35841 := (publicBatchWrapper86_copies1120 a h).2.1
  have c35842 := (publicBatchWrapper86_copies1120 a h).2.2.1
  have c35843 := (publicBatchWrapper86_copies1120 a h).2.2.2.1
  have e_566_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_5
  simp only [← c35841, ← c35842, ← c35843] at e_566_5
  have hr := e_566_5
  linear_combination hr

theorem publicBatchWrapper86_f7573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 27) = a (.wire 31 39) * a (.virt 5819) := by
  have c35844 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.1
  have c35845 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.1
  have c35846 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.1
  have e_566_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_6
  simp only [← c35844, ← c35845, ← c35846] at e_566_6
  have hr := e_566_6
  linear_combination hr

theorem publicBatchWrapper86_f7574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 31) = a (.wire 31 39) * a (.virt 5820) := by
  have c35847 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.1
  have c35848 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.1
  have c35849 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.1
  have e_566_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_7
  simp only [← c35847, ← c35848, ← c35849] at e_566_7
  have hr := e_566_7
  linear_combination hr

theorem publicBatchWrapper86_f7575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 35) = a (.wire 31 39) * a (.virt 5821) := by
  have c35850 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35851 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35852 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_8
  simp only [← c35850, ← c35851, ← c35852] at e_566_8
  have hr := e_566_8
  linear_combination hr

theorem publicBatchWrapper86_f7576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 39) = a (.wire 31 39) * a (.virt 5822) := by
  have c35853 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35854 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35855 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_9
  simp only [← c35853, ← c35854, ← c35855] at e_566_9
  have hr := e_566_9
  linear_combination hr

theorem publicBatchWrapper86_f7577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 43) = a (.wire 31 39) * a (.virt 5823) := by
  have c35856 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35857 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35858 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_10
  simp only [← c35856, ← c35857, ← c35858] at e_566_10
  have hr := e_566_10
  linear_combination hr

theorem publicBatchWrapper86_f7578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 47) = a (.wire 31 39) * a (.virt 5824) := by
  have c35859 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35860 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35861 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_11
  simp only [← c35859, ← c35860, ← c35861] at e_566_11
  have hr := e_566_11
  linear_combination hr

theorem publicBatchWrapper86_f7579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 51) = a (.wire 31 39) * a (.virt 5825) := by
  have c35862 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35863 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35864 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_12
  simp only [← c35862, ← c35863, ← c35864] at e_566_12
  have hr := e_566_12
  linear_combination hr

theorem publicBatchWrapper86_f7580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 55) = a (.wire 31 39) * a (.virt 5826) := by
  have c35865 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35866 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35867 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_13
  simp only [← c35865, ← c35866, ← c35867] at e_566_13
  have hr := e_566_13
  linear_combination hr

theorem publicBatchWrapper86_f7581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 59) = a (.wire 31 39) * a (.virt 5827) := by
  have c35868 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35869 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35870 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_14
  simp only [← c35868, ← c35869, ← c35870] at e_566_14
  have hr := e_566_14
  linear_combination hr

theorem publicBatchWrapper86_f7582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 63) = a (.wire 31 39) * a (.virt 5828) := by
  have c35871 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35872 := (publicBatchWrapper86_copies1121 a h).1
  have c35873 := (publicBatchWrapper86_copies1121 a h).2.1
  have e_566_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_15
  simp only [← c35871, ← c35872, ← c35873] at e_566_15
  have hr := e_566_15
  linear_combination hr

theorem publicBatchWrapper86_f7583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 67) = a (.wire 31 39) * a (.virt 5829) := by
  have c35874 := (publicBatchWrapper86_copies1121 a h).2.2.1
  have c35875 := (publicBatchWrapper86_copies1121 a h).2.2.2.1
  have c35876 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.1
  have e_566_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_16
  simp only [← c35874, ← c35875, ← c35876] at e_566_16
  have hr := e_566_16
  linear_combination hr

theorem publicBatchWrapper86_f7584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 71) = a (.wire 31 39) * a (.virt 5830) := by
  have c35877 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.1
  have c35878 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.1
  have c35879 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.1
  have e_566_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_17
  simp only [← c35877, ← c35878, ← c35879] at e_566_17
  have hr := e_566_17
  linear_combination hr

theorem publicBatchWrapper86_f7585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 75) = a (.wire 31 39) * a (.virt 5831) := by
  have c35880 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.1
  have c35881 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.1
  have c35882 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_566_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_18
  simp only [← c35880, ← c35881, ← c35882] at e_566_18
  have hr := e_566_18
  linear_combination hr

theorem publicBatchWrapper86_f7586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 79) = a (.wire 31 39) * a (.virt 5832) := by
  have c35883 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35884 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35885 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_19
  simp only [← c35883, ← c35884, ← c35885] at e_566_19
  have hr := e_566_19
  linear_combination hr

theorem publicBatchWrapper86_f7587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 3) = a (.wire 31 39) * a (.virt 5833) := by
  have c35886 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35887 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35888 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_0
  simp only [← c35886, ← c35887, ← c35888] at e_567_0
  have hr := e_567_0
  linear_combination hr

theorem publicBatchWrapper86_f7588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 7) = a (.wire 31 39) * a (.virt 5834) := by
  have c35889 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35890 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35891 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_1
  simp only [← c35889, ← c35890, ← c35891] at e_567_1
  have hr := e_567_1
  linear_combination hr

theorem publicBatchWrapper86_f7589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 11) = a (.wire 31 39) * a (.virt 5835) := by
  have c35892 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35893 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35894 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_2
  simp only [← c35892, ← c35893, ← c35894] at e_567_2
  have hr := e_567_2
  linear_combination hr

theorem publicBatchWrapper86_f7590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 15) = a (.wire 31 39) * a (.virt 5836) := by
  have c35895 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35896 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35897 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_3
  simp only [← c35895, ← c35896, ← c35897] at e_567_3
  have hr := e_567_3
  linear_combination hr

theorem publicBatchWrapper86_f7591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 19) = a (.wire 31 39) * a (.virt 5837) := by
  have c35898 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35899 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35900 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_4
  simp only [← c35898, ← c35899, ← c35900] at e_567_4
  have hr := e_567_4
  linear_combination hr

theorem publicBatchWrapper86_f7592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 23) = a (.wire 31 39) * a (.virt 5838) := by
  have c35901 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35902 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35903 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_567_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_5
  simp only [← c35901, ← c35902, ← c35903] at e_567_5
  have hr := e_567_5
  linear_combination hr

theorem publicBatchWrapper86_f7593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 27) = a (.wire 31 39) * a (.virt 5839) := by
  have c35904 := (publicBatchWrapper86_copies1122 a h).1
  have c35905 := (publicBatchWrapper86_copies1122 a h).2.1
  have c35906 := (publicBatchWrapper86_copies1122 a h).2.2.1
  have e_567_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_6
  simp only [← c35904, ← c35905, ← c35906] at e_567_6
  have hr := e_567_6
  linear_combination hr

theorem publicBatchWrapper86_f7594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 31) = a (.wire 31 39) * a (.virt 5840) := by
  have c35907 := (publicBatchWrapper86_copies1122 a h).2.2.2.1
  have c35908 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.1
  have c35909 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.1
  have e_567_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_7
  simp only [← c35907, ← c35908, ← c35909] at e_567_7
  have hr := e_567_7
  linear_combination hr

theorem publicBatchWrapper86_f7595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 35) = a (.wire 31 39) * a (.virt 5841) := by
  have c35910 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.1
  have c35911 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.1
  have c35912 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.1
  have e_567_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_8
  simp only [← c35910, ← c35911, ← c35912] at e_567_8
  have hr := e_567_8
  linear_combination hr

theorem publicBatchWrapper86_f7596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 39) = a (.wire 31 39) * a (.virt 5842) := by
  have c35913 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.1
  have c35914 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35915 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_9
  simp only [← c35913, ← c35914, ← c35915] at e_567_9
  have hr := e_567_9
  linear_combination hr

theorem publicBatchWrapper86_f7597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 43) = a (.wire 31 39) * a (.virt 5843) := by
  have c35916 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35917 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35918 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_10
  simp only [← c35916, ← c35917, ← c35918] at e_567_10
  have hr := e_567_10
  linear_combination hr

theorem publicBatchWrapper86_f7598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 47) = a (.wire 31 39) * a (.virt 5844) := by
  have c35919 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35920 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35921 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_11
  simp only [← c35919, ← c35920, ← c35921] at e_567_11
  have hr := e_567_11
  linear_combination hr

theorem publicBatchWrapper86_f7599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 51) = a (.wire 31 39) * a (.virt 5845) := by
  have c35922 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35923 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35924 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_12
  simp only [← c35922, ← c35923, ← c35924] at e_567_12
  have hr := e_567_12
  linear_combination hr

theorem publicBatchWrapper86_f7600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 55) = a (.wire 31 39) * a (.virt 5846) := by
  have c35925 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35926 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35927 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_13
  simp only [← c35925, ← c35926, ← c35927] at e_567_13
  have hr := e_567_13
  linear_combination hr

theorem publicBatchWrapper86_f7601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 59) = a (.wire 31 39) * a (.virt 5847) := by
  have c35928 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35929 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35930 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_14
  simp only [← c35928, ← c35929, ← c35930] at e_567_14
  have hr := e_567_14
  linear_combination hr

theorem publicBatchWrapper86_f7602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 63) = a (.wire 31 39) * a (.virt 5848) := by
  have c35931 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35932 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35933 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_15
  simp only [← c35931, ← c35932, ← c35933] at e_567_15
  have hr := e_567_15
  linear_combination hr

theorem publicBatchWrapper86_f7603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 67) = a (.wire 31 39) * a (.virt 5849) := by
  have c35934 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35935 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35936 := (publicBatchWrapper86_copies1123 a h).1
  have e_567_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_16
  simp only [← c35934, ← c35935, ← c35936] at e_567_16
  have hr := e_567_16
  linear_combination hr

theorem publicBatchWrapper86_f7604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 71) = a (.wire 31 39) * a (.virt 5850) := by
  have c35937 := (publicBatchWrapper86_copies1123 a h).2.1
  have c35938 := (publicBatchWrapper86_copies1123 a h).2.2.1
  have c35939 := (publicBatchWrapper86_copies1123 a h).2.2.2.1
  have e_567_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_17
  simp only [← c35937, ← c35938, ← c35939] at e_567_17
  have hr := e_567_17
  linear_combination hr

theorem publicBatchWrapper86_f7605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 75) = a (.wire 31 39) * a (.virt 5851) := by
  have c35940 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.1
  have c35941 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.1
  have c35942 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.1
  have e_567_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_18
  simp only [← c35940, ← c35941, ← c35942] at e_567_18
  have hr := e_567_18
  linear_combination hr

theorem publicBatchWrapper86_f7606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 79) = a (.wire 31 39) * a (.virt 5852) := by
  have c35943 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.1
  have c35944 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.1
  have c35945 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.1
  have e_567_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_19
  simp only [← c35943, ← c35944, ← c35945] at e_567_19
  have hr := e_567_19
  linear_combination hr

theorem publicBatchWrapper86_f7607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 3) = a (.wire 31 39) * a (.virt 5853) := by
  have c35946 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35947 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35948 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_0
  simp only [← c35946, ← c35947, ← c35948] at e_568_0
  have hr := e_568_0
  linear_combination hr

theorem publicBatchWrapper86_f7608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 7) = a (.wire 31 39) * a (.virt 5854) := by
  have c35949 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35950 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35951 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_1
  simp only [← c35949, ← c35950, ← c35951] at e_568_1
  have hr := e_568_1
  linear_combination hr

theorem publicBatchWrapper86_f7609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 11) = a (.wire 31 39) * a (.virt 5855) := by
  have c35952 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35953 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35954 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_2
  simp only [← c35952, ← c35953, ← c35954] at e_568_2
  have hr := e_568_2
  linear_combination hr

theorem publicBatchWrapper86_f7610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 15) = a (.wire 31 39) * a (.virt 5856) := by
  have c35955 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35956 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35957 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_3
  simp only [← c35955, ← c35956, ← c35957] at e_568_3
  have hr := e_568_3
  linear_combination hr

theorem publicBatchWrapper86_f7611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 19) = a (.wire 31 39) * a (.virt 5857) := by
  have c35958 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35959 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35960 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_4
  simp only [← c35958, ← c35959, ← c35960] at e_568_4
  have hr := e_568_4
  linear_combination hr

theorem publicBatchWrapper86_f7612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 23) = a (.wire 31 39) * a (.virt 5858) := by
  have c35961 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35962 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35963 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_5
  simp only [← c35961, ← c35962, ← c35963] at e_568_5
  have hr := e_568_5
  linear_combination hr

theorem publicBatchWrapper86_f7613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 27) = a (.wire 31 39) * a (.virt 5859) := by
  have c35964 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35965 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35966 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_6
  simp only [← c35964, ← c35965, ← c35966] at e_568_6
  have hr := e_568_6
  linear_combination hr

theorem publicBatchWrapper86_f7614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 31) = a (.wire 31 39) * a (.virt 5860) := by
  have c35967 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35968 := (publicBatchWrapper86_copies1124 a h).1
  have c35969 := (publicBatchWrapper86_copies1124 a h).2.1
  have e_568_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_7
  simp only [← c35967, ← c35968, ← c35969] at e_568_7
  have hr := e_568_7
  linear_combination hr

theorem publicBatchWrapper86_f7615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 35) = a (.wire 31 39) * a (.virt 5861) := by
  have c35970 := (publicBatchWrapper86_copies1124 a h).2.2.1
  have c35971 := (publicBatchWrapper86_copies1124 a h).2.2.2.1
  have c35972 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.1
  have e_568_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_8
  simp only [← c35970, ← c35971, ← c35972] at e_568_8
  have hr := e_568_8
  linear_combination hr

theorem publicBatchWrapper86_f7616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 39) = a (.wire 31 39) * a (.virt 5862) := by
  have c35973 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.1
  have c35974 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.1
  have c35975 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.1
  have e_568_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_9
  simp only [← c35973, ← c35974, ← c35975] at e_568_9
  have hr := e_568_9
  linear_combination hr

theorem publicBatchWrapper86_f7617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 43) = a (.wire 31 39) * a (.virt 5863) := by
  have c35976 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.1
  have c35977 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.1
  have c35978 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_568_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_10
  simp only [← c35976, ← c35977, ← c35978] at e_568_10
  have hr := e_568_10
  linear_combination hr

theorem publicBatchWrapper86_f7618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 47) = a (.wire 31 39) * a (.virt 5864) := by
  have c35979 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35980 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35981 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_11
  simp only [← c35979, ← c35980, ← c35981] at e_568_11
  have hr := e_568_11
  linear_combination hr

theorem publicBatchWrapper86_f7619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 51) = a (.wire 31 39) * a (.virt 5865) := by
  have c35982 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35983 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35984 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_12
  simp only [← c35982, ← c35983, ← c35984] at e_568_12
  have hr := e_568_12
  linear_combination hr

theorem publicBatchWrapper86_f7620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 55) = a (.wire 31 39) * a (.virt 5866) := by
  have c35985 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35986 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35987 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_13
  simp only [← c35985, ← c35986, ← c35987] at e_568_13
  have hr := e_568_13
  linear_combination hr

theorem publicBatchWrapper86_f7621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 59) = a (.wire 31 39) * a (.virt 5867) := by
  have c35988 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35989 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35990 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_14
  simp only [← c35988, ← c35989, ← c35990] at e_568_14
  have hr := e_568_14
  linear_combination hr

theorem publicBatchWrapper86_f7622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 63) = a (.wire 31 39) * a (.virt 5868) := by
  have c35991 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35992 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35993 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_15
  simp only [← c35991, ← c35992, ← c35993] at e_568_15
  have hr := e_568_15
  linear_combination hr

theorem publicBatchWrapper86_f7623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 67) = a (.wire 31 39) * a (.virt 5869) := by
  have c35994 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35995 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35996 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_16
  simp only [← c35994, ← c35995, ← c35996] at e_568_16
  have hr := e_568_16
  linear_combination hr

theorem publicBatchWrapper86_f7624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 71) = a (.wire 31 39) * a (.virt 5870) := by
  have c35997 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35998 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35999 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_568_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_17
  simp only [← c35997, ← c35998, ← c35999] at e_568_17
  have hr := e_568_17
  linear_combination hr

theorem publicBatchWrapper86_f7625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 75) = a (.wire 31 39) * a (.virt 5871) := by
  have c36000 := (publicBatchWrapper86_copies1125 a h).1
  have c36001 := (publicBatchWrapper86_copies1125 a h).2.1
  have c36002 := (publicBatchWrapper86_copies1125 a h).2.2.1
  have e_568_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_18
  simp only [← c36000, ← c36001, ← c36002] at e_568_18
  have hr := e_568_18
  linear_combination hr

theorem publicBatchWrapper86_f7626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 79) = a (.wire 31 39) * a (.virt 5872) := by
  have c36003 := (publicBatchWrapper86_copies1125 a h).2.2.2.1
  have c36004 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.1
  have c36005 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.1
  have e_568_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_19
  simp only [← c36003, ← c36004, ← c36005] at e_568_19
  have hr := e_568_19
  linear_combination hr

theorem publicBatchWrapper86_f7627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 3) = a (.wire 31 39) * a (.virt 5873) := by
  have c36006 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.1
  have c36007 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.1
  have c36008 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.1
  have e_569_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_0
  simp only [← c36006, ← c36007, ← c36008] at e_569_0
  have hr := e_569_0
  linear_combination hr

theorem publicBatchWrapper86_f7628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 7) = a (.wire 31 39) * a (.virt 5874) := by
  have c36009 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.1
  have c36010 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36011 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_1
  simp only [← c36009, ← c36010, ← c36011] at e_569_1
  have hr := e_569_1
  linear_combination hr

theorem publicBatchWrapper86_f7629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 11) = a (.wire 31 39) * a (.virt 5875) := by
  have c36012 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36013 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36014 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_2
  simp only [← c36012, ← c36013, ← c36014] at e_569_2
  have hr := e_569_2
  linear_combination hr

theorem publicBatchWrapper86_f7630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 15) = a (.wire 31 39) * a (.virt 5876) := by
  have c36015 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36016 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36017 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_3
  simp only [← c36015, ← c36016, ← c36017] at e_569_3
  have hr := e_569_3
  linear_combination hr

theorem publicBatchWrapper86_f7631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 19) = a (.wire 31 39) * a (.virt 5877) := by
  have c36018 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36019 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36020 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_4
  simp only [← c36018, ← c36019, ← c36020] at e_569_4
  have hr := e_569_4
  linear_combination hr

theorem publicBatchWrapper86_f7632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 23) = a (.wire 31 39) * a (.virt 5878) := by
  have c36021 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36022 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36023 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_5
  simp only [← c36021, ← c36022, ← c36023] at e_569_5
  have hr := e_569_5
  linear_combination hr

theorem publicBatchWrapper86_f7633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 27) = a (.wire 31 39) * a (.virt 5879) := by
  have c36024 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36025 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36026 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_6
  simp only [← c36024, ← c36025, ← c36026] at e_569_6
  have hr := e_569_6
  linear_combination hr

theorem publicBatchWrapper86_f7634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 31) = a (.wire 31 39) * a (.virt 5880) := by
  have c36027 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36028 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36029 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_7
  simp only [← c36027, ← c36028, ← c36029] at e_569_7
  have hr := e_569_7
  linear_combination hr

theorem publicBatchWrapper86_f7635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 35) = a (.wire 31 39) * a (.virt 5881) := by
  have c36030 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36031 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36032 := (publicBatchWrapper86_copies1126 a h).1
  have e_569_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_8
  simp only [← c36030, ← c36031, ← c36032] at e_569_8
  have hr := e_569_8
  linear_combination hr

theorem publicBatchWrapper86_f7636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 39) = a (.wire 31 39) * a (.virt 5882) := by
  have c36033 := (publicBatchWrapper86_copies1126 a h).2.1
  have c36034 := (publicBatchWrapper86_copies1126 a h).2.2.1
  have c36035 := (publicBatchWrapper86_copies1126 a h).2.2.2.1
  have e_569_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_9
  simp only [← c36033, ← c36034, ← c36035] at e_569_9
  have hr := e_569_9
  linear_combination hr

theorem publicBatchWrapper86_f7637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 43) = a (.wire 31 39) * a (.virt 5883) := by
  have c36036 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.1
  have c36037 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.1
  have c36038 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.1
  have e_569_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_10
  simp only [← c36036, ← c36037, ← c36038] at e_569_10
  have hr := e_569_10
  linear_combination hr

theorem publicBatchWrapper86_f7638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 47) = a (.wire 31 39) * a (.virt 5884) := by
  have c36039 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.1
  have c36040 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.1
  have c36041 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.1
  have e_569_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_11
  simp only [← c36039, ← c36040, ← c36041] at e_569_11
  have hr := e_569_11
  linear_combination hr

theorem publicBatchWrapper86_f7639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 51) = a (.wire 31 39) * a (.virt 5885) := by
  have c36042 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36043 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36044 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_12
  simp only [← c36042, ← c36043, ← c36044] at e_569_12
  have hr := e_569_12
  linear_combination hr

theorem publicBatchWrapper86_f7640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 55) = a (.wire 31 39) * a (.virt 5886) := by
  have c36045 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36046 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36047 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_13
  simp only [← c36045, ← c36046, ← c36047] at e_569_13
  have hr := e_569_13
  linear_combination hr

theorem publicBatchWrapper86_f7641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 59) = a (.wire 31 39) * a (.virt 5887) := by
  have c36048 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36049 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36050 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_14
  simp only [← c36048, ← c36049, ← c36050] at e_569_14
  have hr := e_569_14
  linear_combination hr

theorem publicBatchWrapper86_f7642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 63) = a (.wire 31 39) * a (.virt 5888) := by
  have c36051 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36052 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36053 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_15
  simp only [← c36051, ← c36052, ← c36053] at e_569_15
  have hr := e_569_15
  linear_combination hr

theorem publicBatchWrapper86_f7643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 67) = a (.wire 31 39) * a (.virt 5889) := by
  have c36054 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36055 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36056 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_16
  simp only [← c36054, ← c36055, ← c36056] at e_569_16
  have hr := e_569_16
  linear_combination hr

theorem publicBatchWrapper86_f7644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 71) = a (.wire 31 39) * a (.virt 5890) := by
  have c36057 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36058 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36059 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_17
  simp only [← c36057, ← c36058, ← c36059] at e_569_17
  have hr := e_569_17
  linear_combination hr

theorem publicBatchWrapper86_f7645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 75) = a (.wire 31 39) * a (.virt 5891) := by
  have c36060 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36061 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36062 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_18
  simp only [← c36060, ← c36061, ← c36062] at e_569_18
  have hr := e_569_18
  linear_combination hr

theorem publicBatchWrapper86_f7646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 79) = a (.wire 31 39) * a (.virt 5892) := by
  have c36063 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36064 := (publicBatchWrapper86_copies1127 a h).1
  have c36065 := (publicBatchWrapper86_copies1127 a h).2.1
  have e_569_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_19
  simp only [← c36063, ← c36064, ← c36065] at e_569_19
  have hr := e_569_19
  linear_combination hr

theorem publicBatchWrapper86_f7647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 3) = a (.wire 31 39) * a (.virt 5893) := by
  have c36066 := (publicBatchWrapper86_copies1127 a h).2.2.1
  have c36067 := (publicBatchWrapper86_copies1127 a h).2.2.2.1
  have c36068 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.1
  have e_570_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_0
  simp only [← c36066, ← c36067, ← c36068] at e_570_0
  have hr := e_570_0
  linear_combination hr

theorem publicBatchWrapper86_f7648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 7) = a (.wire 31 39) * a (.virt 5894) := by
  have c36069 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.1
  have c36070 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.1
  have c36071 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.1
  have e_570_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_1
  simp only [← c36069, ← c36070, ← c36071] at e_570_1
  have hr := e_570_1
  linear_combination hr

theorem publicBatchWrapper86_f7649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 11) = a (.wire 31 39) * a (.virt 5895) := by
  have c36072 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.1
  have c36073 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.1
  have c36074 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_570_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_2
  simp only [← c36072, ← c36073, ← c36074] at e_570_2
  have hr := e_570_2
  linear_combination hr

theorem publicBatchWrapper86_f7650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 15) = a (.wire 31 39) * a (.virt 5896) := by
  have c36075 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36076 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36077 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_3
  simp only [← c36075, ← c36076, ← c36077] at e_570_3
  have hr := e_570_3
  linear_combination hr

theorem publicBatchWrapper86_f7651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 19) = a (.wire 31 39) * a (.virt 5897) := by
  have c36078 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36079 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36080 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_4
  simp only [← c36078, ← c36079, ← c36080] at e_570_4
  have hr := e_570_4
  linear_combination hr

theorem publicBatchWrapper86_f7652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 23) = a (.wire 31 39) * a (.virt 5898) := by
  have c36081 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36082 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36083 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_5
  simp only [← c36081, ← c36082, ← c36083] at e_570_5
  have hr := e_570_5
  linear_combination hr

theorem publicBatchWrapper86_f7653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 27) = a (.wire 31 39) * a (.virt 5899) := by
  have c36084 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36085 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36086 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_6
  simp only [← c36084, ← c36085, ← c36086] at e_570_6
  have hr := e_570_6
  linear_combination hr

theorem publicBatchWrapper86_f7654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 31) = a (.wire 31 39) * a (.virt 5900) := by
  have c36087 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36088 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36089 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_7
  simp only [← c36087, ← c36088, ← c36089] at e_570_7
  have hr := e_570_7
  linear_combination hr

theorem publicBatchWrapper86_f7655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 35) = a (.wire 31 39) * a (.virt 5901) := by
  have c36090 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36091 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36092 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_8
  simp only [← c36090, ← c36091, ← c36092] at e_570_8
  have hr := e_570_8
  linear_combination hr

theorem publicBatchWrapper86_f7656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 39) = a (.wire 31 39) * a (.virt 5902) := by
  have c36093 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36094 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36095 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_570_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_9
  simp only [← c36093, ← c36094, ← c36095] at e_570_9
  have hr := e_570_9
  linear_combination hr

theorem publicBatchWrapper86_f7657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 43) = a (.wire 31 39) * a (.virt 5903) := by
  have c36096 := (publicBatchWrapper86_copies1128 a h).1
  have c36097 := (publicBatchWrapper86_copies1128 a h).2.1
  have c36098 := (publicBatchWrapper86_copies1128 a h).2.2.1
  have e_570_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_10
  simp only [← c36096, ← c36097, ← c36098] at e_570_10
  have hr := e_570_10
  linear_combination hr

theorem publicBatchWrapper86_f7658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 47) = a (.wire 31 39) * a (.virt 5904) := by
  have c36099 := (publicBatchWrapper86_copies1128 a h).2.2.2.1
  have c36100 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.1
  have c36101 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.1
  have e_570_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_11
  simp only [← c36099, ← c36100, ← c36101] at e_570_11
  have hr := e_570_11
  linear_combination hr

theorem publicBatchWrapper86_f7659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 51) = a (.wire 31 39) * a (.virt 5905) := by
  have c36102 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.1
  have c36103 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.1
  have c36104 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.1
  have e_570_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_12
  simp only [← c36102, ← c36103, ← c36104] at e_570_12
  have hr := e_570_12
  linear_combination hr

theorem publicBatchWrapper86_f7660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 55) = a (.wire 31 39) * a (.virt 5906) := by
  have c36105 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.1
  have c36106 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36107 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_13
  simp only [← c36105, ← c36106, ← c36107] at e_570_13
  have hr := e_570_13
  linear_combination hr

theorem publicBatchWrapper86_f7661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 59) = a (.wire 31 39) * a (.virt 5907) := by
  have c36108 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36109 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36110 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_14
  simp only [← c36108, ← c36109, ← c36110] at e_570_14
  have hr := e_570_14
  linear_combination hr

theorem publicBatchWrapper86_f7662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 63) = a (.wire 31 39) * a (.virt 5908) := by
  have c36111 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36112 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36113 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_15
  simp only [← c36111, ← c36112, ← c36113] at e_570_15
  have hr := e_570_15
  linear_combination hr

theorem publicBatchWrapper86_f7663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 67) = a (.wire 31 39) * a (.virt 5909) := by
  have c36114 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36115 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36116 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_16
  simp only [← c36114, ← c36115, ← c36116] at e_570_16
  have hr := e_570_16
  linear_combination hr

theorem publicBatchWrapper86_f7664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 71) = a (.wire 31 39) * a (.virt 5910) := by
  have c36117 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36118 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36119 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_17
  simp only [← c36117, ← c36118, ← c36119] at e_570_17
  have hr := e_570_17
  linear_combination hr

theorem publicBatchWrapper86_f7665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 75) = a (.wire 31 39) * a (.virt 5911) := by
  have c36120 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36121 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36122 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_18
  simp only [← c36120, ← c36121, ← c36122] at e_570_18
  have hr := e_570_18
  linear_combination hr

theorem publicBatchWrapper86_f7666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 79) = a (.wire 31 39) * a (.virt 5912) := by
  have c36123 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36124 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36125 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_19
  simp only [← c36123, ← c36124, ← c36125] at e_570_19
  have hr := e_570_19
  linear_combination hr

theorem publicBatchWrapper86_f7667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 3) = a (.wire 31 39) * a (.virt 5913) := by
  have c36126 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36127 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36128 := (publicBatchWrapper86_copies1129 a h).1
  have e_571_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_0
  simp only [← c36126, ← c36127, ← c36128] at e_571_0
  have hr := e_571_0
  linear_combination hr

theorem publicBatchWrapper86_f7668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 7) = a (.wire 31 39) * a (.virt 5914) := by
  have c36129 := (publicBatchWrapper86_copies1129 a h).2.1
  have c36130 := (publicBatchWrapper86_copies1129 a h).2.2.1
  have c36131 := (publicBatchWrapper86_copies1129 a h).2.2.2.1
  have e_571_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_1
  simp only [← c36129, ← c36130, ← c36131] at e_571_1
  have hr := e_571_1
  linear_combination hr

theorem publicBatchWrapper86_f7669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 11) = a (.wire 31 39) * a (.virt 5915) := by
  have c36132 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.1
  have c36133 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.1
  have c36134 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.1
  have e_571_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_2
  simp only [← c36132, ← c36133, ← c36134] at e_571_2
  have hr := e_571_2
  linear_combination hr

theorem publicBatchWrapper86_f7670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 15) = a (.wire 31 39) * a (.virt 5916) := by
  have c36135 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.1
  have c36136 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.1
  have c36137 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.1
  have e_571_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_3
  simp only [← c36135, ← c36136, ← c36137] at e_571_3
  have hr := e_571_3
  linear_combination hr

theorem publicBatchWrapper86_f7671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 19) = a (.wire 31 39) * a (.virt 5917) := by
  have c36138 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36139 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36140 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_4
  simp only [← c36138, ← c36139, ← c36140] at e_571_4
  have hr := e_571_4
  linear_combination hr

theorem publicBatchWrapper86_f7672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 23) = a (.wire 31 39) * a (.virt 5918) := by
  have c36141 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36142 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36143 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_5
  simp only [← c36141, ← c36142, ← c36143] at e_571_5
  have hr := e_571_5
  linear_combination hr

theorem publicBatchWrapper86_f7673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 27) = a (.wire 31 39) * a (.virt 5919) := by
  have c36144 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36145 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36146 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_6
  simp only [← c36144, ← c36145, ← c36146] at e_571_6
  have hr := e_571_6
  linear_combination hr

theorem publicBatchWrapper86_f7674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 31) = a (.wire 31 39) * a (.virt 5920) := by
  have c36147 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36148 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36149 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_7
  simp only [← c36147, ← c36148, ← c36149] at e_571_7
  have hr := e_571_7
  linear_combination hr

theorem publicBatchWrapper86_f7675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 35) = a (.wire 31 39) * a (.virt 5921) := by
  have c36150 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36151 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36152 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_8
  simp only [← c36150, ← c36151, ← c36152] at e_571_8
  have hr := e_571_8
  linear_combination hr

theorem publicBatchWrapper86_f7676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 39) = a (.wire 31 39) * a (.virt 5922) := by
  have c36153 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36154 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36155 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_9
  simp only [← c36153, ← c36154, ← c36155] at e_571_9
  have hr := e_571_9
  linear_combination hr

theorem publicBatchWrapper86_f7677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 43) = a (.wire 31 39) * a (.virt 5923) := by
  have c36156 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36157 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36158 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_10
  simp only [← c36156, ← c36157, ← c36158] at e_571_10
  have hr := e_571_10
  linear_combination hr

theorem publicBatchWrapper86_f7678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 47) = a (.wire 31 39) * a (.virt 5924) := by
  have c36159 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36160 := (publicBatchWrapper86_copies1130 a h).1
  have c36161 := (publicBatchWrapper86_copies1130 a h).2.1
  have e_571_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_11
  simp only [← c36159, ← c36160, ← c36161] at e_571_11
  have hr := e_571_11
  linear_combination hr

theorem publicBatchWrapper86_f7679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 51) = a (.wire 31 39) * a (.virt 5925) := by
  have c36162 := (publicBatchWrapper86_copies1130 a h).2.2.1
  have c36163 := (publicBatchWrapper86_copies1130 a h).2.2.2.1
  have c36164 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.1
  have e_571_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_12
  simp only [← c36162, ← c36163, ← c36164] at e_571_12
  have hr := e_571_12
  linear_combination hr

theorem publicBatchWrapper86_f7680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 55) = a (.wire 31 39) * a (.virt 5926) := by
  have c36165 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.1
  have c36166 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.1
  have c36167 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.1
  have e_571_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_13
  simp only [← c36165, ← c36166, ← c36167] at e_571_13
  have hr := e_571_13
  linear_combination hr

theorem publicBatchWrapper86_f7681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 59) = a (.wire 31 39) * a (.virt 5927) := by
  have c36168 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.1
  have c36169 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.1
  have c36170 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_571_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_14
  simp only [← c36168, ← c36169, ← c36170] at e_571_14
  have hr := e_571_14
  linear_combination hr

theorem publicBatchWrapper86_f7682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 63) = a (.wire 31 39) * a (.virt 5928) := by
  have c36171 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36172 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36173 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_15
  simp only [← c36171, ← c36172, ← c36173] at e_571_15
  have hr := e_571_15
  linear_combination hr

theorem publicBatchWrapper86_f7683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 67) = a (.wire 31 39) * a (.virt 5929) := by
  have c36174 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36175 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36176 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_16
  simp only [← c36174, ← c36175, ← c36176] at e_571_16
  have hr := e_571_16
  linear_combination hr

theorem publicBatchWrapper86_f7684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 71) = a (.wire 31 39) * a (.virt 5930) := by
  have c36177 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36178 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36179 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_17
  simp only [← c36177, ← c36178, ← c36179] at e_571_17
  have hr := e_571_17
  linear_combination hr

theorem publicBatchWrapper86_f7685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 75) = a (.wire 31 39) * a (.virt 5931) := by
  have c36180 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36181 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36182 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_18
  simp only [← c36180, ← c36181, ← c36182] at e_571_18
  have hr := e_571_18
  linear_combination hr

theorem publicBatchWrapper86_f7686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 79) = a (.wire 31 39) * a (.virt 5932) := by
  have c36183 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36184 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36185 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_19
  simp only [← c36183, ← c36184, ← c36185] at e_571_19
  have hr := e_571_19
  linear_combination hr

theorem publicBatchWrapper86_f7687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 3) = a (.wire 31 39) * a (.virt 5933) := by
  have c36186 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36187 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36188 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_0
  simp only [← c36186, ← c36187, ← c36188] at e_572_0
  have hr := e_572_0
  linear_combination hr

theorem publicBatchWrapper86_f7688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 7) = a (.wire 31 39) * a (.virt 5934) := by
  have c36189 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36190 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36191 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_572_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_1
  simp only [← c36189, ← c36190, ← c36191] at e_572_1
  have hr := e_572_1
  linear_combination hr

theorem publicBatchWrapper86_f7689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 11) = a (.wire 31 39) * a (.virt 5935) := by
  have c36192 := (publicBatchWrapper86_copies1131 a h).1
  have c36193 := (publicBatchWrapper86_copies1131 a h).2.1
  have c36194 := (publicBatchWrapper86_copies1131 a h).2.2.1
  have e_572_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_2
  simp only [← c36192, ← c36193, ← c36194] at e_572_2
  have hr := e_572_2
  linear_combination hr

theorem publicBatchWrapper86_f7690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 15) = a (.wire 31 39) * a (.virt 5936) := by
  have c36195 := (publicBatchWrapper86_copies1131 a h).2.2.2.1
  have c36196 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.1
  have c36197 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.1
  have e_572_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_3
  simp only [← c36195, ← c36196, ← c36197] at e_572_3
  have hr := e_572_3
  linear_combination hr

theorem publicBatchWrapper86_f7691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 19) = a (.wire 31 39) * a (.virt 5937) := by
  have c36198 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.1
  have c36199 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.1
  have c36200 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.1
  have e_572_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_4
  simp only [← c36198, ← c36199, ← c36200] at e_572_4
  have hr := e_572_4
  linear_combination hr

theorem publicBatchWrapper86_f7692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 23) = a (.wire 31 39) * a (.virt 5938) := by
  have c36201 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.1
  have c36202 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36203 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_5
  simp only [← c36201, ← c36202, ← c36203] at e_572_5
  have hr := e_572_5
  linear_combination hr

theorem publicBatchWrapper86_f7693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 27) = a (.wire 31 39) * a (.virt 5939) := by
  have c36204 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36205 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36206 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_6
  simp only [← c36204, ← c36205, ← c36206] at e_572_6
  have hr := e_572_6
  linear_combination hr

theorem publicBatchWrapper86_f7694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 31) = a (.wire 31 39) * a (.virt 5940) := by
  have c36207 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36208 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36209 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_7
  simp only [← c36207, ← c36208, ← c36209] at e_572_7
  have hr := e_572_7
  linear_combination hr

theorem publicBatchWrapper86_f7695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 35) = a (.wire 31 39) * a (.virt 5941) := by
  have c36210 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36211 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36212 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_8
  simp only [← c36210, ← c36211, ← c36212] at e_572_8
  have hr := e_572_8
  linear_combination hr

theorem publicBatchWrapper86_f7696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 39) = a (.wire 31 39) * a (.virt 5942) := by
  have c36213 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36214 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36215 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_9
  simp only [← c36213, ← c36214, ← c36215] at e_572_9
  have hr := e_572_9
  linear_combination hr

theorem publicBatchWrapper86_f7697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 43) = a (.wire 31 39) * a (.virt 5943) := by
  have c36216 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36217 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36218 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_10
  simp only [← c36216, ← c36217, ← c36218] at e_572_10
  have hr := e_572_10
  linear_combination hr

theorem publicBatchWrapper86_f7698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 47) = a (.wire 31 39) * a (.virt 5944) := by
  have c36219 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36220 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36221 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_11
  simp only [← c36219, ← c36220, ← c36221] at e_572_11
  have hr := e_572_11
  linear_combination hr

theorem publicBatchWrapper86_f7699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 51) = a (.wire 31 39) * a (.virt 5945) := by
  have c36222 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36223 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36224 := (publicBatchWrapper86_copies1132 a h).1
  have e_572_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_12
  simp only [← c36222, ← c36223, ← c36224] at e_572_12
  have hr := e_572_12
  linear_combination hr

theorem publicBatchWrapper86_f7700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 55) = a (.wire 31 39) * a (.virt 5946) := by
  have c36225 := (publicBatchWrapper86_copies1132 a h).2.1
  have c36226 := (publicBatchWrapper86_copies1132 a h).2.2.1
  have c36227 := (publicBatchWrapper86_copies1132 a h).2.2.2.1
  have e_572_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_13
  simp only [← c36225, ← c36226, ← c36227] at e_572_13
  have hr := e_572_13
  linear_combination hr

theorem publicBatchWrapper86_f7701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 59) = a (.wire 31 39) * a (.virt 5947) := by
  have c36228 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.1
  have c36229 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.1
  have c36230 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.1
  have e_572_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_14
  simp only [← c36228, ← c36229, ← c36230] at e_572_14
  have hr := e_572_14
  linear_combination hr

theorem publicBatchWrapper86_f7702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 63) = a (.wire 31 39) * a (.virt 5948) := by
  have c36231 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.1
  have c36232 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.1
  have c36233 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.1
  have e_572_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_15
  simp only [← c36231, ← c36232, ← c36233] at e_572_15
  have hr := e_572_15
  linear_combination hr

theorem publicBatchWrapper86_f7703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 67) = a (.wire 31 39) * a (.virt 5949) := by
  have c36234 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36235 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36236 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_16
  simp only [← c36234, ← c36235, ← c36236] at e_572_16
  have hr := e_572_16
  linear_combination hr

theorem publicBatchWrapper86_f7704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 71) = a (.wire 31 39) * a (.virt 5950) := by
  have c36237 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36238 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36239 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_17
  simp only [← c36237, ← c36238, ← c36239] at e_572_17
  have hr := e_572_17
  linear_combination hr

theorem publicBatchWrapper86_f7705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 75) = a (.wire 31 39) * a (.virt 5951) := by
  have c36240 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36241 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36242 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_18
  simp only [← c36240, ← c36241, ← c36242] at e_572_18
  have hr := e_572_18
  linear_combination hr

theorem publicBatchWrapper86_f7706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 79) = a (.wire 31 39) * a (.virt 5952) := by
  have c36243 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36244 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36245 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_19
  simp only [← c36243, ← c36244, ← c36245] at e_572_19
  have hr := e_572_19
  linear_combination hr

theorem publicBatchWrapper86_f7707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 3) = a (.wire 31 39) * a (.virt 5953) := by
  have c36246 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36247 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36248 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_0
  simp only [← c36246, ← c36247, ← c36248] at e_573_0
  have hr := e_573_0
  linear_combination hr

theorem publicBatchWrapper86_f7708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 7) = a (.wire 31 39) * a (.virt 5954) := by
  have c36249 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36250 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36251 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_1
  simp only [← c36249, ← c36250, ← c36251] at e_573_1
  have hr := e_573_1
  linear_combination hr

theorem publicBatchWrapper86_f7709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 11) = a (.wire 31 39) * a (.virt 5955) := by
  have c36252 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36253 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36254 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_2
  simp only [← c36252, ← c36253, ← c36254] at e_573_2
  have hr := e_573_2
  linear_combination hr

theorem publicBatchWrapper86_f7710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 15) = a (.wire 31 39) * a (.virt 5956) := by
  have c36255 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36256 := (publicBatchWrapper86_copies1133 a h).1
  have c36257 := (publicBatchWrapper86_copies1133 a h).2.1
  have e_573_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_3
  simp only [← c36255, ← c36256, ← c36257] at e_573_3
  have hr := e_573_3
  linear_combination hr

theorem publicBatchWrapper86_f7711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 19) = a (.wire 31 39) * a (.virt 5957) := by
  have c36258 := (publicBatchWrapper86_copies1133 a h).2.2.1
  have c36259 := (publicBatchWrapper86_copies1133 a h).2.2.2.1
  have c36260 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.1
  have e_573_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_4
  simp only [← c36258, ← c36259, ← c36260] at e_573_4
  have hr := e_573_4
  linear_combination hr

theorem publicBatchWrapper86_f7712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 23) = a (.wire 31 39) * a (.virt 5958) := by
  have c36261 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.1
  have c36262 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.1
  have c36263 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.1
  have e_573_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_5
  simp only [← c36261, ← c36262, ← c36263] at e_573_5
  have hr := e_573_5
  linear_combination hr

theorem publicBatchWrapper86_f7713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 27) = a (.wire 31 39) * a (.virt 5959) := by
  have c36264 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.1
  have c36265 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.1
  have c36266 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_573_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_6
  simp only [← c36264, ← c36265, ← c36266] at e_573_6
  have hr := e_573_6
  linear_combination hr

theorem publicBatchWrapper86_f7714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 31) = a (.wire 31 39) * a (.virt 5960) := by
  have c36267 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36268 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36269 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_7
  simp only [← c36267, ← c36268, ← c36269] at e_573_7
  have hr := e_573_7
  linear_combination hr

theorem publicBatchWrapper86_f7715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 35) = a (.wire 31 39) * a (.virt 5961) := by
  have c36270 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36271 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36272 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_8
  simp only [← c36270, ← c36271, ← c36272] at e_573_8
  have hr := e_573_8
  linear_combination hr

theorem publicBatchWrapper86_f7716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 39) = a (.wire 31 39) * a (.virt 5962) := by
  have c36273 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36274 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36275 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_9
  simp only [← c36273, ← c36274, ← c36275] at e_573_9
  have hr := e_573_9
  linear_combination hr

theorem publicBatchWrapper86_f7717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 43) = a (.wire 31 39) * a (.virt 5963) := by
  have c36276 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36277 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36278 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_10
  simp only [← c36276, ← c36277, ← c36278] at e_573_10
  have hr := e_573_10
  linear_combination hr

theorem publicBatchWrapper86_f7718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 47) = a (.wire 31 39) * a (.virt 5964) := by
  have c36279 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36280 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36281 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_11
  simp only [← c36279, ← c36280, ← c36281] at e_573_11
  have hr := e_573_11
  linear_combination hr

theorem publicBatchWrapper86_f7719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 51) = a (.wire 31 39) * a (.virt 5965) := by
  have c36282 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36283 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36284 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_12
  simp only [← c36282, ← c36283, ← c36284] at e_573_12
  have hr := e_573_12
  linear_combination hr

theorem publicBatchWrapper86_f7720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 55) = a (.wire 31 39) * a (.virt 5966) := by
  have c36285 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36286 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36287 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_573_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_13
  simp only [← c36285, ← c36286, ← c36287] at e_573_13
  have hr := e_573_13
  linear_combination hr

theorem publicBatchWrapper86_f7721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 59) = a (.wire 31 39) * a (.virt 5967) := by
  have c36288 := (publicBatchWrapper86_copies1134 a h).1
  have c36289 := (publicBatchWrapper86_copies1134 a h).2.1
  have c36290 := (publicBatchWrapper86_copies1134 a h).2.2.1
  have e_573_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_14
  simp only [← c36288, ← c36289, ← c36290] at e_573_14
  have hr := e_573_14
  linear_combination hr

theorem publicBatchWrapper86_f7722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 63) = a (.wire 31 39) * a (.virt 5968) := by
  have c36291 := (publicBatchWrapper86_copies1134 a h).2.2.2.1
  have c36292 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.1
  have c36293 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.1
  have e_573_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_15
  simp only [← c36291, ← c36292, ← c36293] at e_573_15
  have hr := e_573_15
  linear_combination hr

theorem publicBatchWrapper86_f7723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 67) = a (.wire 31 39) * a (.virt 5969) := by
  have c36294 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.1
  have c36295 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.1
  have c36296 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.1
  have e_573_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_16
  simp only [← c36294, ← c36295, ← c36296] at e_573_16
  have hr := e_573_16
  linear_combination hr

theorem publicBatchWrapper86_f7724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 71) = a (.wire 31 75) * a (.virt 6010) := by
  have c36297 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.1
  have c36298 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36299 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_17
  simp only [← c36297, ← c36298, ← c36299] at e_573_17
  have hr := e_573_17
  linear_combination hr

theorem publicBatchWrapper86_f7725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 75) = a (.wire 31 75) * a (.virt 6011) := by
  have c36300 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36301 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36302 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_18
  simp only [← c36300, ← c36301, ← c36302] at e_573_18
  have hr := e_573_18
  linear_combination hr

theorem publicBatchWrapper86_f7726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 79) = a (.wire 31 75) * a (.virt 6012) := by
  have c36303 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36304 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36305 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_19
  simp only [← c36303, ← c36304, ← c36305] at e_573_19
  have hr := e_573_19
  linear_combination hr

theorem publicBatchWrapper86_f7727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 3) = a (.wire 31 75) * a (.virt 6013) := by
  have c36306 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36307 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36308 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_0
  simp only [← c36306, ← c36307, ← c36308] at e_574_0
  have hr := e_574_0
  linear_combination hr

theorem publicBatchWrapper86_f7728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 7) = a (.wire 31 75) * a (.virt 6014) := by
  have c36309 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36310 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36311 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_1
  simp only [← c36309, ← c36310, ← c36311] at e_574_1
  have hr := e_574_1
  linear_combination hr

theorem publicBatchWrapper86_f7729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 11) = a (.wire 31 75) * a (.virt 6015) := by
  have c36312 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36313 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36314 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_2
  simp only [← c36312, ← c36313, ← c36314] at e_574_2
  have hr := e_574_2
  linear_combination hr

theorem publicBatchWrapper86_f7730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 15) = a (.wire 31 75) * a (.virt 6016) := by
  have c36315 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36316 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36317 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_3
  simp only [← c36315, ← c36316, ← c36317] at e_574_3
  have hr := e_574_3
  linear_combination hr

theorem publicBatchWrapper86_f7731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 19) = a (.wire 31 75) * a (.virt 6017) := by
  have c36318 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36319 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36320 := (publicBatchWrapper86_copies1135 a h).1
  have e_574_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_4
  simp only [← c36318, ← c36319, ← c36320] at e_574_4
  have hr := e_574_4
  linear_combination hr

theorem publicBatchWrapper86_f7732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 23) = a (.wire 31 75) * a (.virt 6018) := by
  have c36321 := (publicBatchWrapper86_copies1135 a h).2.1
  have c36322 := (publicBatchWrapper86_copies1135 a h).2.2.1
  have c36323 := (publicBatchWrapper86_copies1135 a h).2.2.2.1
  have e_574_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_5
  simp only [← c36321, ← c36322, ← c36323] at e_574_5
  have hr := e_574_5
  linear_combination hr

theorem publicBatchWrapper86_f7733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 27) = a (.wire 31 75) * a (.virt 6019) := by
  have c36324 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.1
  have c36325 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.1
  have c36326 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.1
  have e_574_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_6
  simp only [← c36324, ← c36325, ← c36326] at e_574_6
  have hr := e_574_6
  linear_combination hr

theorem publicBatchWrapper86_f7734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 31) = a (.wire 31 75) * a (.virt 6020) := by
  have c36327 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.1
  have c36328 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.1
  have c36329 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.1
  have e_574_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_7
  simp only [← c36327, ← c36328, ← c36329] at e_574_7
  have hr := e_574_7
  linear_combination hr

theorem publicBatchWrapper86_f7735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 35) = a (.wire 31 75) * a (.virt 6021) := by
  have c36330 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36331 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36332 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_8
  simp only [← c36330, ← c36331, ← c36332] at e_574_8
  have hr := e_574_8
  linear_combination hr

theorem publicBatchWrapper86_f7736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 39) = a (.wire 31 75) * a (.virt 6022) := by
  have c36333 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36334 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36335 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_9
  simp only [← c36333, ← c36334, ← c36335] at e_574_9
  have hr := e_574_9
  linear_combination hr

theorem publicBatchWrapper86_f7737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 43) = a (.wire 31 75) * a (.virt 6023) := by
  have c36336 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36337 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36338 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_10
  simp only [← c36336, ← c36337, ← c36338] at e_574_10
  have hr := e_574_10
  linear_combination hr

theorem publicBatchWrapper86_f7738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 47) = a (.wire 31 75) * a (.virt 6024) := by
  have c36339 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36340 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36341 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_11
  simp only [← c36339, ← c36340, ← c36341] at e_574_11
  have hr := e_574_11
  linear_combination hr

theorem publicBatchWrapper86_f7739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 51) = a (.wire 31 75) * a (.virt 6025) := by
  have c36342 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36343 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36344 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_12
  simp only [← c36342, ← c36343, ← c36344] at e_574_12
  have hr := e_574_12
  linear_combination hr

theorem publicBatchWrapper86_f7740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 55) = a (.wire 31 75) * a (.virt 6026) := by
  have c36345 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36346 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36347 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_13
  simp only [← c36345, ← c36346, ← c36347] at e_574_13
  have hr := e_574_13
  linear_combination hr

theorem publicBatchWrapper86_f7741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 59) = a (.wire 31 75) * a (.virt 6027) := by
  have c36348 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36349 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36350 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_14
  simp only [← c36348, ← c36349, ← c36350] at e_574_14
  have hr := e_574_14
  linear_combination hr

theorem publicBatchWrapper86_f7742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 63) = a (.wire 31 75) * a (.virt 6028) := by
  have c36351 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36352 := (publicBatchWrapper86_copies1136 a h).1
  have c36353 := (publicBatchWrapper86_copies1136 a h).2.1
  have e_574_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_15
  simp only [← c36351, ← c36352, ← c36353] at e_574_15
  have hr := e_574_15
  linear_combination hr

theorem publicBatchWrapper86_f7743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 67) = a (.wire 31 75) * a (.virt 6029) := by
  have c36354 := (publicBatchWrapper86_copies1136 a h).2.2.1
  have c36355 := (publicBatchWrapper86_copies1136 a h).2.2.2.1
  have c36356 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.1
  have e_574_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_16
  simp only [← c36354, ← c36355, ← c36356] at e_574_16
  have hr := e_574_16
  linear_combination hr

theorem publicBatchWrapper86_f7744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 71) = a (.wire 31 75) * a (.virt 6030) := by
  have c36357 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.1
  have c36358 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.1
  have c36359 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.1
  have e_574_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_17
  simp only [← c36357, ← c36358, ← c36359] at e_574_17
  have hr := e_574_17
  linear_combination hr

theorem publicBatchWrapper86_f7745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 75) = a (.wire 31 75) * a (.virt 6031) := by
  have c36360 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.1
  have c36361 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.1
  have c36362 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_574_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_18
  simp only [← c36360, ← c36361, ← c36362] at e_574_18
  have hr := e_574_18
  linear_combination hr

theorem publicBatchWrapper86_f7746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 79) = a (.wire 31 75) * a (.virt 6032) := by
  have c36363 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36364 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36365 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_19
  simp only [← c36363, ← c36364, ← c36365] at e_574_19
  have hr := e_574_19
  linear_combination hr

theorem publicBatchWrapper86_f7747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 3) = a (.wire 31 75) * a (.virt 6033) := by
  have c36366 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36367 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36368 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_0
  simp only [← c36366, ← c36367, ← c36368] at e_575_0
  have hr := e_575_0
  linear_combination hr

theorem publicBatchWrapper86_f7748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 7) = a (.wire 31 75) * a (.virt 6034) := by
  have c36369 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36370 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36371 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_1
  simp only [← c36369, ← c36370, ← c36371] at e_575_1
  have hr := e_575_1
  linear_combination hr

theorem publicBatchWrapper86_f7749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 11) = a (.wire 31 75) * a (.virt 6035) := by
  have c36372 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36373 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36374 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_2
  simp only [← c36372, ← c36373, ← c36374] at e_575_2
  have hr := e_575_2
  linear_combination hr

theorem publicBatchWrapper86_f7750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 15) = a (.wire 31 75) * a (.virt 6036) := by
  have c36375 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36376 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36377 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_3
  simp only [← c36375, ← c36376, ← c36377] at e_575_3
  have hr := e_575_3
  linear_combination hr

theorem publicBatchWrapper86_f7751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 19) = a (.wire 31 75) * a (.virt 6037) := by
  have c36378 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36379 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36380 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_4
  simp only [← c36378, ← c36379, ← c36380] at e_575_4
  have hr := e_575_4
  linear_combination hr

theorem publicBatchWrapper86_f7752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 23) = a (.wire 31 75) * a (.virt 6038) := by
  have c36381 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36382 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36383 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_575_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_5
  simp only [← c36381, ← c36382, ← c36383] at e_575_5
  have hr := e_575_5
  linear_combination hr

theorem publicBatchWrapper86_f7753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 27) = a (.wire 31 75) * a (.virt 6039) := by
  have c36384 := (publicBatchWrapper86_copies1137 a h).1
  have c36385 := (publicBatchWrapper86_copies1137 a h).2.1
  have c36386 := (publicBatchWrapper86_copies1137 a h).2.2.1
  have e_575_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_6
  simp only [← c36384, ← c36385, ← c36386] at e_575_6
  have hr := e_575_6
  linear_combination hr

theorem publicBatchWrapper86_f7754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 31) = a (.wire 31 75) * a (.virt 6040) := by
  have c36387 := (publicBatchWrapper86_copies1137 a h).2.2.2.1
  have c36388 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.1
  have c36389 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.1
  have e_575_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_7
  simp only [← c36387, ← c36388, ← c36389] at e_575_7
  have hr := e_575_7
  linear_combination hr

theorem publicBatchWrapper86_f7755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 35) = a (.wire 31 75) * a (.virt 6041) := by
  have c36390 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.1
  have c36391 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.1
  have c36392 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.1
  have e_575_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_8
  simp only [← c36390, ← c36391, ← c36392] at e_575_8
  have hr := e_575_8
  linear_combination hr

theorem publicBatchWrapper86_f7756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 39) = a (.wire 31 75) * a (.virt 6042) := by
  have c36393 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.1
  have c36394 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36395 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_9
  simp only [← c36393, ← c36394, ← c36395] at e_575_9
  have hr := e_575_9
  linear_combination hr

theorem publicBatchWrapper86_f7757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 43) = a (.wire 31 75) * a (.virt 6043) := by
  have c36396 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36397 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36398 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_10
  simp only [← c36396, ← c36397, ← c36398] at e_575_10
  have hr := e_575_10
  linear_combination hr

theorem publicBatchWrapper86_f7758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 47) = a (.wire 31 75) * a (.virt 6044) := by
  have c36399 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36400 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36401 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_11
  simp only [← c36399, ← c36400, ← c36401] at e_575_11
  have hr := e_575_11
  linear_combination hr

theorem publicBatchWrapper86_f7759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 51) = a (.wire 31 75) * a (.virt 6045) := by
  have c36402 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36403 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36404 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_12
  simp only [← c36402, ← c36403, ← c36404] at e_575_12
  have hr := e_575_12
  linear_combination hr

theorem publicBatchWrapper86_f7760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 55) = a (.wire 31 75) * a (.virt 6046) := by
  have c36405 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36406 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36407 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_13
  simp only [← c36405, ← c36406, ← c36407] at e_575_13
  have hr := e_575_13
  linear_combination hr

theorem publicBatchWrapper86_f7761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 59) = a (.wire 31 75) * a (.virt 6047) := by
  have c36408 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36409 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36410 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_14
  simp only [← c36408, ← c36409, ← c36410] at e_575_14
  have hr := e_575_14
  linear_combination hr

theorem publicBatchWrapper86_f7762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 63) = a (.wire 31 75) * a (.virt 6048) := by
  have c36411 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36412 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36413 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_15
  simp only [← c36411, ← c36412, ← c36413] at e_575_15
  have hr := e_575_15
  linear_combination hr

theorem publicBatchWrapper86_f7763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 67) = a (.wire 31 75) * a (.virt 6049) := by
  have c36414 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36415 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36416 := (publicBatchWrapper86_copies1138 a h).1
  have e_575_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_16
  simp only [← c36414, ← c36415, ← c36416] at e_575_16
  have hr := e_575_16
  linear_combination hr

theorem publicBatchWrapper86_f7764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 71) = a (.wire 31 75) * a (.virt 6050) := by
  have c36417 := (publicBatchWrapper86_copies1138 a h).2.1
  have c36418 := (publicBatchWrapper86_copies1138 a h).2.2.1
  have c36419 := (publicBatchWrapper86_copies1138 a h).2.2.2.1
  have e_575_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_17
  simp only [← c36417, ← c36418, ← c36419] at e_575_17
  have hr := e_575_17
  linear_combination hr

theorem publicBatchWrapper86_f7765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 75) = a (.wire 31 75) * a (.virt 6051) := by
  have c36420 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.1
  have c36421 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.1
  have c36422 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.1
  have e_575_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_18
  simp only [← c36420, ← c36421, ← c36422] at e_575_18
  have hr := e_575_18
  linear_combination hr

theorem publicBatchWrapper86_f7766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 79) = a (.wire 31 75) * a (.virt 6052) := by
  have c36423 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.1
  have c36424 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.1
  have c36425 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.1
  have e_575_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_19
  simp only [← c36423, ← c36424, ← c36425] at e_575_19
  have hr := e_575_19
  linear_combination hr

theorem publicBatchWrapper86_f7767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 3) = a (.wire 31 75) * a (.virt 6053) := by
  have c36426 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36427 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36428 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_0
  simp only [← c36426, ← c36427, ← c36428] at e_576_0
  have hr := e_576_0
  linear_combination hr

theorem publicBatchWrapper86_f7768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 7) = a (.wire 31 75) * a (.virt 6054) := by
  have c36429 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36430 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36431 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_1
  simp only [← c36429, ← c36430, ← c36431] at e_576_1
  have hr := e_576_1
  linear_combination hr

theorem publicBatchWrapper86_f7769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 11) = a (.wire 31 75) * a (.virt 6055) := by
  have c36432 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36433 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36434 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_2
  simp only [← c36432, ← c36433, ← c36434] at e_576_2
  have hr := e_576_2
  linear_combination hr

theorem publicBatchWrapper86_f7770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 15) = a (.wire 31 75) * a (.virt 6056) := by
  have c36435 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36436 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36437 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_3
  simp only [← c36435, ← c36436, ← c36437] at e_576_3
  have hr := e_576_3
  linear_combination hr

theorem publicBatchWrapper86_f7771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 19) = a (.wire 31 75) * a (.virt 6057) := by
  have c36438 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36439 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36440 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_4
  simp only [← c36438, ← c36439, ← c36440] at e_576_4
  have hr := e_576_4
  linear_combination hr

theorem publicBatchWrapper86_f7772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 23) = a (.wire 31 75) * a (.virt 6058) := by
  have c36441 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36442 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36443 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_5
  simp only [← c36441, ← c36442, ← c36443] at e_576_5
  have hr := e_576_5
  linear_combination hr

theorem publicBatchWrapper86_f7773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 27) = a (.wire 31 75) * a (.virt 6059) := by
  have c36444 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36445 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36446 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_6
  simp only [← c36444, ← c36445, ← c36446] at e_576_6
  have hr := e_576_6
  linear_combination hr

theorem publicBatchWrapper86_f7774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 31) = a (.wire 31 75) * a (.virt 6060) := by
  have c36447 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36448 := (publicBatchWrapper86_copies1139 a h).1
  have c36449 := (publicBatchWrapper86_copies1139 a h).2.1
  have e_576_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_7
  simp only [← c36447, ← c36448, ← c36449] at e_576_7
  have hr := e_576_7
  linear_combination hr

theorem publicBatchWrapper86_f7775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 35) = a (.wire 31 75) * a (.virt 6061) := by
  have c36450 := (publicBatchWrapper86_copies1139 a h).2.2.1
  have c36451 := (publicBatchWrapper86_copies1139 a h).2.2.2.1
  have c36452 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.1
  have e_576_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_8
  simp only [← c36450, ← c36451, ← c36452] at e_576_8
  have hr := e_576_8
  linear_combination hr

theorem publicBatchWrapper86_f7776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 39) = a (.wire 31 75) * a (.virt 6062) := by
  have c36453 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.1
  have c36454 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.1
  have c36455 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.1
  have e_576_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_9
  simp only [← c36453, ← c36454, ← c36455] at e_576_9
  have hr := e_576_9
  linear_combination hr

theorem publicBatchWrapper86_f7777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 43) = a (.wire 31 75) * a (.virt 6063) := by
  have c36456 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.1
  have c36457 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.1
  have c36458 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_576_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_10
  simp only [← c36456, ← c36457, ← c36458] at e_576_10
  have hr := e_576_10
  linear_combination hr

theorem publicBatchWrapper86_f7778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 47) = a (.wire 31 75) * a (.virt 6064) := by
  have c36459 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36460 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36461 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_11
  simp only [← c36459, ← c36460, ← c36461] at e_576_11
  have hr := e_576_11
  linear_combination hr

theorem publicBatchWrapper86_f7779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 51) = a (.wire 31 75) * a (.virt 6065) := by
  have c36462 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36463 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36464 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_12
  simp only [← c36462, ← c36463, ← c36464] at e_576_12
  have hr := e_576_12
  linear_combination hr

theorem publicBatchWrapper86_f7780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 55) = a (.wire 31 75) * a (.virt 6066) := by
  have c36465 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36466 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36467 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_13
  simp only [← c36465, ← c36466, ← c36467] at e_576_13
  have hr := e_576_13
  linear_combination hr

theorem publicBatchWrapper86_f7781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 59) = a (.wire 31 75) * a (.virt 6067) := by
  have c36468 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36469 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36470 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_14
  simp only [← c36468, ← c36469, ← c36470] at e_576_14
  have hr := e_576_14
  linear_combination hr

theorem publicBatchWrapper86_f7782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 63) = a (.wire 31 75) * a (.virt 6068) := by
  have c36471 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36472 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36473 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_15
  simp only [← c36471, ← c36472, ← c36473] at e_576_15
  have hr := e_576_15
  linear_combination hr

theorem publicBatchWrapper86_f7783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 67) = a (.wire 31 75) * a (.virt 6069) := by
  have c36474 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36475 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36476 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_16
  simp only [← c36474, ← c36475, ← c36476] at e_576_16
  have hr := e_576_16
  linear_combination hr

theorem publicBatchWrapper86_f7784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 71) = a (.wire 31 75) * a (.virt 6070) := by
  have c36477 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36478 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36479 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_576_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_17
  simp only [← c36477, ← c36478, ← c36479] at e_576_17
  have hr := e_576_17
  linear_combination hr

theorem publicBatchWrapper86_f7785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 75) = a (.wire 31 75) * a (.virt 6071) := by
  have c36480 := (publicBatchWrapper86_copies1140 a h).1
  have c36481 := (publicBatchWrapper86_copies1140 a h).2.1
  have c36482 := (publicBatchWrapper86_copies1140 a h).2.2.1
  have e_576_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_18
  simp only [← c36480, ← c36481, ← c36482] at e_576_18
  have hr := e_576_18
  linear_combination hr

theorem publicBatchWrapper86_f7786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 79) = a (.wire 31 75) * a (.virt 6072) := by
  have c36483 := (publicBatchWrapper86_copies1140 a h).2.2.2.1
  have c36484 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.1
  have c36485 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.1
  have e_576_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_19
  simp only [← c36483, ← c36484, ← c36485] at e_576_19
  have hr := e_576_19
  linear_combination hr

theorem publicBatchWrapper86_f7787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 3) = a (.wire 31 75) * a (.virt 6073) := by
  have c36486 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.1
  have c36487 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.1
  have c36488 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.1
  have e_577_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_0
  simp only [← c36486, ← c36487, ← c36488] at e_577_0
  have hr := e_577_0
  linear_combination hr

theorem publicBatchWrapper86_f7788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 7) = a (.wire 31 75) * a (.virt 6074) := by
  have c36489 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.1
  have c36490 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36491 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_1
  simp only [← c36489, ← c36490, ← c36491] at e_577_1
  have hr := e_577_1
  linear_combination hr

theorem publicBatchWrapper86_f7789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 11) = a (.wire 31 75) * a (.virt 6075) := by
  have c36492 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36493 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36494 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_2
  simp only [← c36492, ← c36493, ← c36494] at e_577_2
  have hr := e_577_2
  linear_combination hr

theorem publicBatchWrapper86_f7790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 15) = a (.wire 31 75) * a (.virt 6076) := by
  have c36495 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36496 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36497 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_3
  simp only [← c36495, ← c36496, ← c36497] at e_577_3
  have hr := e_577_3
  linear_combination hr

theorem publicBatchWrapper86_f7791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 19) = a (.wire 31 75) * a (.virt 6077) := by
  have c36498 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36499 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36500 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_4
  simp only [← c36498, ← c36499, ← c36500] at e_577_4
  have hr := e_577_4
  linear_combination hr

theorem publicBatchWrapper86_f7792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 23) = a (.wire 31 75) * a (.virt 6078) := by
  have c36501 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36502 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36503 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_5
  simp only [← c36501, ← c36502, ← c36503] at e_577_5
  have hr := e_577_5
  linear_combination hr

theorem publicBatchWrapper86_f7793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 27) = a (.wire 31 75) * a (.virt 6079) := by
  have c36504 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36505 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36506 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_6
  simp only [← c36504, ← c36505, ← c36506] at e_577_6
  have hr := e_577_6
  linear_combination hr

theorem publicBatchWrapper86_f7794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 31) = a (.wire 31 75) * a (.virt 6080) := by
  have c36507 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36508 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36509 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_7
  simp only [← c36507, ← c36508, ← c36509] at e_577_7
  have hr := e_577_7
  linear_combination hr

theorem publicBatchWrapper86_f7795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 35) = a (.wire 31 75) * a (.virt 6081) := by
  have c36510 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36511 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36512 := (publicBatchWrapper86_copies1141 a h).1
  have e_577_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_8
  simp only [← c36510, ← c36511, ← c36512] at e_577_8
  have hr := e_577_8
  linear_combination hr

theorem publicBatchWrapper86_f7796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 39) = a (.wire 31 75) * a (.virt 6082) := by
  have c36513 := (publicBatchWrapper86_copies1141 a h).2.1
  have c36514 := (publicBatchWrapper86_copies1141 a h).2.2.1
  have c36515 := (publicBatchWrapper86_copies1141 a h).2.2.2.1
  have e_577_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_9
  simp only [← c36513, ← c36514, ← c36515] at e_577_9
  have hr := e_577_9
  linear_combination hr

theorem publicBatchWrapper86_f7797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 43) = a (.wire 31 75) * a (.virt 6083) := by
  have c36516 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.1
  have c36517 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.1
  have c36518 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.1
  have e_577_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_10
  simp only [← c36516, ← c36517, ← c36518] at e_577_10
  have hr := e_577_10
  linear_combination hr

theorem publicBatchWrapper86_f7798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 47) = a (.wire 31 75) * a (.virt 6084) := by
  have c36519 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.1
  have c36520 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.1
  have c36521 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.1
  have e_577_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_11
  simp only [← c36519, ← c36520, ← c36521] at e_577_11
  have hr := e_577_11
  linear_combination hr

theorem publicBatchWrapper86_f7799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 51) = a (.wire 31 75) * a (.virt 6085) := by
  have c36522 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36523 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36524 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_12
  simp only [← c36522, ← c36523, ← c36524] at e_577_12
  have hr := e_577_12
  linear_combination hr

theorem publicBatchWrapper86_f7800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 55) = a (.wire 31 75) * a (.virt 6086) := by
  have c36525 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36526 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36527 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_13
  simp only [← c36525, ← c36526, ← c36527] at e_577_13
  have hr := e_577_13
  linear_combination hr

theorem publicBatchWrapper86_f7801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 59) = a (.wire 31 75) * a (.virt 6087) := by
  have c36528 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36529 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36530 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_14
  simp only [← c36528, ← c36529, ← c36530] at e_577_14
  have hr := e_577_14
  linear_combination hr

theorem publicBatchWrapper86_f7802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 63) = a (.wire 31 75) * a (.virt 6088) := by
  have c36531 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36532 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36533 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_15
  simp only [← c36531, ← c36532, ← c36533] at e_577_15
  have hr := e_577_15
  linear_combination hr

theorem publicBatchWrapper86_f7803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 67) = a (.wire 31 75) * a (.virt 6089) := by
  have c36534 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36535 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36536 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_16
  simp only [← c36534, ← c36535, ← c36536] at e_577_16
  have hr := e_577_16
  linear_combination hr

theorem publicBatchWrapper86_f7804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 71) = a (.wire 31 75) * a (.virt 6090) := by
  have c36537 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36538 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36539 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_17
  simp only [← c36537, ← c36538, ← c36539] at e_577_17
  have hr := e_577_17
  linear_combination hr

theorem publicBatchWrapper86_f7805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 75) = a (.wire 31 75) * a (.virt 6091) := by
  have c36540 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36541 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36542 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_18
  simp only [← c36540, ← c36541, ← c36542] at e_577_18
  have hr := e_577_18
  linear_combination hr

theorem publicBatchWrapper86_f7806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 79) = a (.wire 31 75) * a (.virt 6092) := by
  have c36543 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36544 := (publicBatchWrapper86_copies1142 a h).1
  have c36545 := (publicBatchWrapper86_copies1142 a h).2.1
  have e_577_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_19
  simp only [← c36543, ← c36544, ← c36545] at e_577_19
  have hr := e_577_19
  linear_combination hr

theorem publicBatchWrapper86_f7807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 3) = a (.wire 31 75) * a (.virt 6093) := by
  have c36546 := (publicBatchWrapper86_copies1142 a h).2.2.1
  have c36547 := (publicBatchWrapper86_copies1142 a h).2.2.2.1
  have c36548 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.1
  have e_578_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_0
  simp only [← c36546, ← c36547, ← c36548] at e_578_0
  have hr := e_578_0
  linear_combination hr

theorem publicBatchWrapper86_f7808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 7) = a (.wire 31 75) * a (.virt 6094) := by
  have c36549 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.1
  have c36550 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.1
  have c36551 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.1
  have e_578_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_1
  simp only [← c36549, ← c36550, ← c36551] at e_578_1
  have hr := e_578_1
  linear_combination hr

theorem publicBatchWrapper86_f7809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 11) = a (.wire 31 75) * a (.virt 6095) := by
  have c36552 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.1
  have c36553 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.1
  have c36554 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_578_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_2
  simp only [← c36552, ← c36553, ← c36554] at e_578_2
  have hr := e_578_2
  linear_combination hr

theorem publicBatchWrapper86_f7810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 15) = a (.wire 31 75) * a (.virt 6096) := by
  have c36555 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36556 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36557 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_3
  simp only [← c36555, ← c36556, ← c36557] at e_578_3
  have hr := e_578_3
  linear_combination hr

theorem publicBatchWrapper86_f7811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 19) = a (.wire 31 75) * a (.virt 6097) := by
  have c36558 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36559 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36560 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_4
  simp only [← c36558, ← c36559, ← c36560] at e_578_4
  have hr := e_578_4
  linear_combination hr

theorem publicBatchWrapper86_f7812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 23) = a (.wire 31 75) * a (.virt 6098) := by
  have c36561 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36562 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36563 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_5
  simp only [← c36561, ← c36562, ← c36563] at e_578_5
  have hr := e_578_5
  linear_combination hr

theorem publicBatchWrapper86_f7813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 27) = a (.wire 31 75) * a (.virt 6099) := by
  have c36564 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36565 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36566 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_6
  simp only [← c36564, ← c36565, ← c36566] at e_578_6
  have hr := e_578_6
  linear_combination hr

theorem publicBatchWrapper86_f7814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 31) = a (.wire 31 75) * a (.virt 6100) := by
  have c36567 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36568 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36569 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_7
  simp only [← c36567, ← c36568, ← c36569] at e_578_7
  have hr := e_578_7
  linear_combination hr

theorem publicBatchWrapper86_f7815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 35) = a (.wire 31 75) * a (.virt 6101) := by
  have c36570 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36571 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36572 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_8
  simp only [← c36570, ← c36571, ← c36572] at e_578_8
  have hr := e_578_8
  linear_combination hr

theorem publicBatchWrapper86_f7816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 39) = a (.wire 31 75) * a (.virt 6102) := by
  have c36573 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36574 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36575 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_578_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_9
  simp only [← c36573, ← c36574, ← c36575] at e_578_9
  have hr := e_578_9
  linear_combination hr

theorem publicBatchWrapper86_f7817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 43) = a (.wire 31 75) * a (.virt 6103) := by
  have c36576 := (publicBatchWrapper86_copies1143 a h).1
  have c36577 := (publicBatchWrapper86_copies1143 a h).2.1
  have c36578 := (publicBatchWrapper86_copies1143 a h).2.2.1
  have e_578_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_10
  simp only [← c36576, ← c36577, ← c36578] at e_578_10
  have hr := e_578_10
  linear_combination hr

theorem publicBatchWrapper86_f7818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 47) = a (.wire 31 75) * a (.virt 6104) := by
  have c36579 := (publicBatchWrapper86_copies1143 a h).2.2.2.1
  have c36580 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.1
  have c36581 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.1
  have e_578_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_11
  simp only [← c36579, ← c36580, ← c36581] at e_578_11
  have hr := e_578_11
  linear_combination hr

theorem publicBatchWrapper86_f7819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 51) = a (.wire 31 75) * a (.virt 6105) := by
  have c36582 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.1
  have c36583 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.1
  have c36584 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.1
  have e_578_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_12
  simp only [← c36582, ← c36583, ← c36584] at e_578_12
  have hr := e_578_12
  linear_combination hr

theorem publicBatchWrapper86_f7820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 55) = a (.wire 31 75) * a (.virt 6106) := by
  have c36585 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.1
  have c36586 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36587 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_13
  simp only [← c36585, ← c36586, ← c36587] at e_578_13
  have hr := e_578_13
  linear_combination hr

theorem publicBatchWrapper86_f7821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 59) = a (.wire 31 75) * a (.virt 6107) := by
  have c36588 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36589 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36590 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_14
  simp only [← c36588, ← c36589, ← c36590] at e_578_14
  have hr := e_578_14
  linear_combination hr

theorem publicBatchWrapper86_f7822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 63) = a (.wire 31 75) * a (.virt 6108) := by
  have c36591 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36592 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36593 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_15
  simp only [← c36591, ← c36592, ← c36593] at e_578_15
  have hr := e_578_15
  linear_combination hr

theorem publicBatchWrapper86_f7823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 67) = a (.wire 31 75) * a (.virt 6109) := by
  have c36594 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36595 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36596 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_16
  simp only [← c36594, ← c36595, ← c36596] at e_578_16
  have hr := e_578_16
  linear_combination hr

theorem publicBatchWrapper86_f7824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 71) = a (.wire 31 75) * a (.virt 6110) := by
  have c36597 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36598 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36599 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_17
  simp only [← c36597, ← c36598, ← c36599] at e_578_17
  have hr := e_578_17
  linear_combination hr

theorem publicBatchWrapper86_f7825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 75) = a (.wire 31 75) * a (.virt 6111) := by
  have c36600 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36601 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36602 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_18
  simp only [← c36600, ← c36601, ← c36602] at e_578_18
  have hr := e_578_18
  linear_combination hr

end Plonky2Spec.Generated
