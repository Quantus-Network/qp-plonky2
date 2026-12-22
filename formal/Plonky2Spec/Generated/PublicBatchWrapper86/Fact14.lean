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

theorem publicBatchWrapper86_f12826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 79) = a (.wire 62 71) * a (.virt 12352) := by
  have c51603 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51604 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51605 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_19
  simp only [← c51603, ← c51604, ← c51605] at e_828_19
  have hr := e_828_19
  linear_combination hr

theorem publicBatchWrapper86_f12827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 3) = a (.wire 62 71) * a (.virt 12353) := by
  have c51606 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51607 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51608 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_0
  simp only [← c51606, ← c51607, ← c51608] at e_829_0
  have hr := e_829_0
  linear_combination hr

theorem publicBatchWrapper86_f12828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 7) = a (.wire 62 71) * a (.virt 12354) := by
  have c51609 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51610 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51611 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_1
  simp only [← c51609, ← c51610, ← c51611] at e_829_1
  have hr := e_829_1
  linear_combination hr

theorem publicBatchWrapper86_f12829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 11) = a (.wire 62 71) * a (.virt 12355) := by
  have c51612 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51613 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51614 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_2
  simp only [← c51612, ← c51613, ← c51614] at e_829_2
  have hr := e_829_2
  linear_combination hr

theorem publicBatchWrapper86_f12830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 15) = a (.wire 62 71) * a (.virt 12356) := by
  have c51615 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51616 := (publicBatchWrapper86_copies1613 a h).1
  have c51617 := (publicBatchWrapper86_copies1613 a h).2.1
  have e_829_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_3
  simp only [← c51615, ← c51616, ← c51617] at e_829_3
  have hr := e_829_3
  linear_combination hr

theorem publicBatchWrapper86_f12831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 19) = a (.wire 62 71) * a (.virt 12357) := by
  have c51618 := (publicBatchWrapper86_copies1613 a h).2.2.1
  have c51619 := (publicBatchWrapper86_copies1613 a h).2.2.2.1
  have c51620 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.1
  have e_829_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_4
  simp only [← c51618, ← c51619, ← c51620] at e_829_4
  have hr := e_829_4
  linear_combination hr

theorem publicBatchWrapper86_f12832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 23) = a (.wire 62 71) * a (.virt 12358) := by
  have c51621 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.1
  have c51622 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.1
  have c51623 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.1
  have e_829_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_5
  simp only [← c51621, ← c51622, ← c51623] at e_829_5
  have hr := e_829_5
  linear_combination hr

theorem publicBatchWrapper86_f12833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 27) = a (.wire 62 71) * a (.virt 12359) := by
  have c51624 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.1
  have c51625 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.1
  have c51626 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_829_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_6
  simp only [← c51624, ← c51625, ← c51626] at e_829_6
  have hr := e_829_6
  linear_combination hr

theorem publicBatchWrapper86_f12834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 31) = a (.wire 62 71) * a (.virt 12360) := by
  have c51627 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51628 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51629 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_7
  simp only [← c51627, ← c51628, ← c51629] at e_829_7
  have hr := e_829_7
  linear_combination hr

theorem publicBatchWrapper86_f12835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 35) = a (.wire 62 71) * a (.virt 12361) := by
  have c51630 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51631 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51632 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_8
  simp only [← c51630, ← c51631, ← c51632] at e_829_8
  have hr := e_829_8
  linear_combination hr

theorem publicBatchWrapper86_f12836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 39) = a (.wire 62 71) * a (.virt 12362) := by
  have c51633 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51634 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51635 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_9
  simp only [← c51633, ← c51634, ← c51635] at e_829_9
  have hr := e_829_9
  linear_combination hr

theorem publicBatchWrapper86_f12837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 43) = a (.wire 62 71) * a (.virt 12363) := by
  have c51636 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51637 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51638 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_10
  simp only [← c51636, ← c51637, ← c51638] at e_829_10
  have hr := e_829_10
  linear_combination hr

theorem publicBatchWrapper86_f12838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 47) = a (.wire 62 71) * a (.virt 12364) := by
  have c51639 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51640 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51641 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_11
  simp only [← c51639, ← c51640, ← c51641] at e_829_11
  have hr := e_829_11
  linear_combination hr

theorem publicBatchWrapper86_f12839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 51) = a (.wire 62 71) * a (.virt 12365) := by
  have c51642 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51643 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51644 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_12
  simp only [← c51642, ← c51643, ← c51644] at e_829_12
  have hr := e_829_12
  linear_combination hr

theorem publicBatchWrapper86_f12840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 55) = a (.wire 62 71) * a (.virt 12366) := by
  have c51645 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51646 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51647 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_829_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_13
  simp only [← c51645, ← c51646, ← c51647] at e_829_13
  have hr := e_829_13
  linear_combination hr

theorem publicBatchWrapper86_f12841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 59) = a (.wire 62 71) * a (.virt 12367) := by
  have c51648 := (publicBatchWrapper86_copies1614 a h).1
  have c51649 := (publicBatchWrapper86_copies1614 a h).2.1
  have c51650 := (publicBatchWrapper86_copies1614 a h).2.2.1
  have e_829_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_14
  simp only [← c51648, ← c51649, ← c51650] at e_829_14
  have hr := e_829_14
  linear_combination hr

theorem publicBatchWrapper86_f12842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 63) = a (.wire 62 71) * a (.virt 12368) := by
  have c51651 := (publicBatchWrapper86_copies1614 a h).2.2.2.1
  have c51652 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.1
  have c51653 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.1
  have e_829_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_15
  simp only [← c51651, ← c51652, ← c51653] at e_829_15
  have hr := e_829_15
  linear_combination hr

theorem publicBatchWrapper86_f12843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 67) = a (.wire 62 71) * a (.virt 12369) := by
  have c51654 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.1
  have c51655 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.1
  have c51656 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.1
  have e_829_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_16
  simp only [← c51654, ← c51655, ← c51656] at e_829_16
  have hr := e_829_16
  linear_combination hr

theorem publicBatchWrapper86_f12844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 71) = a (.wire 64 27) * a (.virt 12410) := by
  have c51657 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.1
  have c51658 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51659 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_17
  simp only [← c51657, ← c51658, ← c51659] at e_829_17
  have hr := e_829_17
  linear_combination hr

theorem publicBatchWrapper86_f12845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 75) = a (.wire 64 27) * a (.virt 12411) := by
  have c51660 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51661 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51662 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_18
  simp only [← c51660, ← c51661, ← c51662] at e_829_18
  have hr := e_829_18
  linear_combination hr

theorem publicBatchWrapper86_f12846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 79) = a (.wire 64 27) * a (.virt 12412) := by
  have c51663 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51664 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51665 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_19
  simp only [← c51663, ← c51664, ← c51665] at e_829_19
  have hr := e_829_19
  linear_combination hr

theorem publicBatchWrapper86_f12847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 3) = a (.wire 64 27) * a (.virt 12413) := by
  have c51666 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51667 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51668 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_0
  simp only [← c51666, ← c51667, ← c51668] at e_830_0
  have hr := e_830_0
  linear_combination hr

theorem publicBatchWrapper86_f12848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 7) = a (.wire 64 27) * a (.virt 12414) := by
  have c51669 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51670 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51671 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_1
  simp only [← c51669, ← c51670, ← c51671] at e_830_1
  have hr := e_830_1
  linear_combination hr

theorem publicBatchWrapper86_f12849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 11) = a (.wire 64 27) * a (.virt 12415) := by
  have c51672 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51673 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51674 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_2
  simp only [← c51672, ← c51673, ← c51674] at e_830_2
  have hr := e_830_2
  linear_combination hr

theorem publicBatchWrapper86_f12850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 15) = a (.wire 64 27) * a (.virt 12416) := by
  have c51675 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51676 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51677 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_3
  simp only [← c51675, ← c51676, ← c51677] at e_830_3
  have hr := e_830_3
  linear_combination hr

theorem publicBatchWrapper86_f12851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 19) = a (.wire 64 27) * a (.virt 12417) := by
  have c51678 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51679 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51680 := (publicBatchWrapper86_copies1615 a h).1
  have e_830_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_4
  simp only [← c51678, ← c51679, ← c51680] at e_830_4
  have hr := e_830_4
  linear_combination hr

theorem publicBatchWrapper86_f12852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 23) = a (.wire 64 27) * a (.virt 12418) := by
  have c51681 := (publicBatchWrapper86_copies1615 a h).2.1
  have c51682 := (publicBatchWrapper86_copies1615 a h).2.2.1
  have c51683 := (publicBatchWrapper86_copies1615 a h).2.2.2.1
  have e_830_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_5
  simp only [← c51681, ← c51682, ← c51683] at e_830_5
  have hr := e_830_5
  linear_combination hr

theorem publicBatchWrapper86_f12853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 27) = a (.wire 64 27) * a (.virt 12419) := by
  have c51684 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.1
  have c51685 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.1
  have c51686 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.1
  have e_830_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_6
  simp only [← c51684, ← c51685, ← c51686] at e_830_6
  have hr := e_830_6
  linear_combination hr

theorem publicBatchWrapper86_f12854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 31) = a (.wire 64 27) * a (.virt 12420) := by
  have c51687 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.1
  have c51688 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.1
  have c51689 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.1
  have e_830_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_7
  simp only [← c51687, ← c51688, ← c51689] at e_830_7
  have hr := e_830_7
  linear_combination hr

theorem publicBatchWrapper86_f12855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 35) = a (.wire 64 27) * a (.virt 12421) := by
  have c51690 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51691 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51692 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_8
  simp only [← c51690, ← c51691, ← c51692] at e_830_8
  have hr := e_830_8
  linear_combination hr

theorem publicBatchWrapper86_f12856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 39) = a (.wire 64 27) * a (.virt 12422) := by
  have c51693 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51694 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51695 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_9
  simp only [← c51693, ← c51694, ← c51695] at e_830_9
  have hr := e_830_9
  linear_combination hr

theorem publicBatchWrapper86_f12857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 43) = a (.wire 64 27) * a (.virt 12423) := by
  have c51696 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51697 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51698 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_10
  simp only [← c51696, ← c51697, ← c51698] at e_830_10
  have hr := e_830_10
  linear_combination hr

theorem publicBatchWrapper86_f12858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 47) = a (.wire 64 27) * a (.virt 12424) := by
  have c51699 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51700 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51701 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_11
  simp only [← c51699, ← c51700, ← c51701] at e_830_11
  have hr := e_830_11
  linear_combination hr

theorem publicBatchWrapper86_f12859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 51) = a (.wire 64 27) * a (.virt 12425) := by
  have c51702 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51703 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51704 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_12
  simp only [← c51702, ← c51703, ← c51704] at e_830_12
  have hr := e_830_12
  linear_combination hr

theorem publicBatchWrapper86_f12860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 55) = a (.wire 64 27) * a (.virt 12426) := by
  have c51705 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51706 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51707 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_13
  simp only [← c51705, ← c51706, ← c51707] at e_830_13
  have hr := e_830_13
  linear_combination hr

theorem publicBatchWrapper86_f12861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 59) = a (.wire 64 27) * a (.virt 12427) := by
  have c51708 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51709 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51710 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_14
  simp only [← c51708, ← c51709, ← c51710] at e_830_14
  have hr := e_830_14
  linear_combination hr

theorem publicBatchWrapper86_f12862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 63) = a (.wire 64 27) * a (.virt 12428) := by
  have c51711 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51712 := (publicBatchWrapper86_copies1616 a h).1
  have c51713 := (publicBatchWrapper86_copies1616 a h).2.1
  have e_830_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_15
  simp only [← c51711, ← c51712, ← c51713] at e_830_15
  have hr := e_830_15
  linear_combination hr

theorem publicBatchWrapper86_f12863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 67) = a (.wire 64 27) * a (.virt 12429) := by
  have c51714 := (publicBatchWrapper86_copies1616 a h).2.2.1
  have c51715 := (publicBatchWrapper86_copies1616 a h).2.2.2.1
  have c51716 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.1
  have e_830_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_16
  simp only [← c51714, ← c51715, ← c51716] at e_830_16
  have hr := e_830_16
  linear_combination hr

theorem publicBatchWrapper86_f12864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 71) = a (.wire 64 27) * a (.virt 12430) := by
  have c51717 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.1
  have c51718 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.1
  have c51719 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.1
  have e_830_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_17
  simp only [← c51717, ← c51718, ← c51719] at e_830_17
  have hr := e_830_17
  linear_combination hr

theorem publicBatchWrapper86_f12865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 75) = a (.wire 64 27) * a (.virt 12431) := by
  have c51720 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.1
  have c51721 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.1
  have c51722 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_830_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_18
  simp only [← c51720, ← c51721, ← c51722] at e_830_18
  have hr := e_830_18
  linear_combination hr

theorem publicBatchWrapper86_f12866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 79) = a (.wire 64 27) * a (.virt 12432) := by
  have c51723 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51724 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51725 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_19
  simp only [← c51723, ← c51724, ← c51725] at e_830_19
  have hr := e_830_19
  linear_combination hr

theorem publicBatchWrapper86_f12867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 3) = a (.wire 64 27) * a (.virt 12433) := by
  have c51726 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51727 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51728 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_0
  simp only [← c51726, ← c51727, ← c51728] at e_831_0
  have hr := e_831_0
  linear_combination hr

theorem publicBatchWrapper86_f12868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 7) = a (.wire 64 27) * a (.virt 12434) := by
  have c51729 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51730 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51731 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_1
  simp only [← c51729, ← c51730, ← c51731] at e_831_1
  have hr := e_831_1
  linear_combination hr

theorem publicBatchWrapper86_f12869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 11) = a (.wire 64 27) * a (.virt 12435) := by
  have c51732 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51733 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51734 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_2
  simp only [← c51732, ← c51733, ← c51734] at e_831_2
  have hr := e_831_2
  linear_combination hr

theorem publicBatchWrapper86_f12870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 15) = a (.wire 64 27) * a (.virt 12436) := by
  have c51735 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51736 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51737 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_3
  simp only [← c51735, ← c51736, ← c51737] at e_831_3
  have hr := e_831_3
  linear_combination hr

theorem publicBatchWrapper86_f12871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 19) = a (.wire 64 27) * a (.virt 12437) := by
  have c51738 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51739 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51740 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_4
  simp only [← c51738, ← c51739, ← c51740] at e_831_4
  have hr := e_831_4
  linear_combination hr

theorem publicBatchWrapper86_f12872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 23) = a (.wire 64 27) * a (.virt 12438) := by
  have c51741 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51742 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51743 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_831_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_5
  simp only [← c51741, ← c51742, ← c51743] at e_831_5
  have hr := e_831_5
  linear_combination hr

theorem publicBatchWrapper86_f12873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 27) = a (.wire 64 27) * a (.virt 12439) := by
  have c51744 := (publicBatchWrapper86_copies1617 a h).1
  have c51745 := (publicBatchWrapper86_copies1617 a h).2.1
  have c51746 := (publicBatchWrapper86_copies1617 a h).2.2.1
  have e_831_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_6
  simp only [← c51744, ← c51745, ← c51746] at e_831_6
  have hr := e_831_6
  linear_combination hr

theorem publicBatchWrapper86_f12874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 31) = a (.wire 64 27) * a (.virt 12440) := by
  have c51747 := (publicBatchWrapper86_copies1617 a h).2.2.2.1
  have c51748 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.1
  have c51749 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.1
  have e_831_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_7
  simp only [← c51747, ← c51748, ← c51749] at e_831_7
  have hr := e_831_7
  linear_combination hr

theorem publicBatchWrapper86_f12875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 35) = a (.wire 64 27) * a (.virt 12441) := by
  have c51750 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.1
  have c51751 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.1
  have c51752 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.1
  have e_831_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_8
  simp only [← c51750, ← c51751, ← c51752] at e_831_8
  have hr := e_831_8
  linear_combination hr

theorem publicBatchWrapper86_f12876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 39) = a (.wire 64 27) * a (.virt 12442) := by
  have c51753 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.1
  have c51754 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51755 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_9
  simp only [← c51753, ← c51754, ← c51755] at e_831_9
  have hr := e_831_9
  linear_combination hr

theorem publicBatchWrapper86_f12877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 43) = a (.wire 64 27) * a (.virt 12443) := by
  have c51756 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51757 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51758 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_10
  simp only [← c51756, ← c51757, ← c51758] at e_831_10
  have hr := e_831_10
  linear_combination hr

theorem publicBatchWrapper86_f12878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 47) = a (.wire 64 27) * a (.virt 12444) := by
  have c51759 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51760 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51761 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_11
  simp only [← c51759, ← c51760, ← c51761] at e_831_11
  have hr := e_831_11
  linear_combination hr

theorem publicBatchWrapper86_f12879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 51) = a (.wire 64 27) * a (.virt 12445) := by
  have c51762 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51763 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51764 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_12
  simp only [← c51762, ← c51763, ← c51764] at e_831_12
  have hr := e_831_12
  linear_combination hr

theorem publicBatchWrapper86_f12880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 55) = a (.wire 64 27) * a (.virt 12446) := by
  have c51765 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51766 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51767 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_13
  simp only [← c51765, ← c51766, ← c51767] at e_831_13
  have hr := e_831_13
  linear_combination hr

theorem publicBatchWrapper86_f12881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 59) = a (.wire 64 27) * a (.virt 12447) := by
  have c51768 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51769 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51770 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_14
  simp only [← c51768, ← c51769, ← c51770] at e_831_14
  have hr := e_831_14
  linear_combination hr

theorem publicBatchWrapper86_f12882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 63) = a (.wire 64 27) * a (.virt 12448) := by
  have c51771 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51772 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51773 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_15
  simp only [← c51771, ← c51772, ← c51773] at e_831_15
  have hr := e_831_15
  linear_combination hr

theorem publicBatchWrapper86_f12883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 67) = a (.wire 64 27) * a (.virt 12449) := by
  have c51774 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51775 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51776 := (publicBatchWrapper86_copies1618 a h).1
  have e_831_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_16
  simp only [← c51774, ← c51775, ← c51776] at e_831_16
  have hr := e_831_16
  linear_combination hr

theorem publicBatchWrapper86_f12884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 71) = a (.wire 64 27) * a (.virt 12450) := by
  have c51777 := (publicBatchWrapper86_copies1618 a h).2.1
  have c51778 := (publicBatchWrapper86_copies1618 a h).2.2.1
  have c51779 := (publicBatchWrapper86_copies1618 a h).2.2.2.1
  have e_831_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_17
  simp only [← c51777, ← c51778, ← c51779] at e_831_17
  have hr := e_831_17
  linear_combination hr

theorem publicBatchWrapper86_f12885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 75) = a (.wire 64 27) * a (.virt 12451) := by
  have c51780 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.1
  have c51781 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.1
  have c51782 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.1
  have e_831_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_18
  simp only [← c51780, ← c51781, ← c51782] at e_831_18
  have hr := e_831_18
  linear_combination hr

theorem publicBatchWrapper86_f12886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 79) = a (.wire 64 27) * a (.virt 12452) := by
  have c51783 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.1
  have c51784 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.1
  have c51785 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.1
  have e_831_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_19
  simp only [← c51783, ← c51784, ← c51785] at e_831_19
  have hr := e_831_19
  linear_combination hr

theorem publicBatchWrapper86_f12887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 3) = a (.wire 64 27) * a (.virt 12453) := by
  have c51786 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51787 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51788 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_0
  simp only [← c51786, ← c51787, ← c51788] at e_832_0
  have hr := e_832_0
  linear_combination hr

theorem publicBatchWrapper86_f12888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 7) = a (.wire 64 27) * a (.virt 12454) := by
  have c51789 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51790 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51791 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_1
  simp only [← c51789, ← c51790, ← c51791] at e_832_1
  have hr := e_832_1
  linear_combination hr

theorem publicBatchWrapper86_f12889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 11) = a (.wire 64 27) * a (.virt 12455) := by
  have c51792 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51793 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51794 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_2
  simp only [← c51792, ← c51793, ← c51794] at e_832_2
  have hr := e_832_2
  linear_combination hr

theorem publicBatchWrapper86_f12890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 15) = a (.wire 64 27) * a (.virt 12456) := by
  have c51795 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51796 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51797 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_3
  simp only [← c51795, ← c51796, ← c51797] at e_832_3
  have hr := e_832_3
  linear_combination hr

theorem publicBatchWrapper86_f12891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 19) = a (.wire 64 27) * a (.virt 12457) := by
  have c51798 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51799 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51800 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_4
  simp only [← c51798, ← c51799, ← c51800] at e_832_4
  have hr := e_832_4
  linear_combination hr

theorem publicBatchWrapper86_f12892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 23) = a (.wire 64 27) * a (.virt 12458) := by
  have c51801 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51802 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51803 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_5
  simp only [← c51801, ← c51802, ← c51803] at e_832_5
  have hr := e_832_5
  linear_combination hr

theorem publicBatchWrapper86_f12893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 27) = a (.wire 64 27) * a (.virt 12459) := by
  have c51804 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51805 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51806 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_6
  simp only [← c51804, ← c51805, ← c51806] at e_832_6
  have hr := e_832_6
  linear_combination hr

theorem publicBatchWrapper86_f12894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 31) = a (.wire 64 27) * a (.virt 12460) := by
  have c51807 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51808 := (publicBatchWrapper86_copies1619 a h).1
  have c51809 := (publicBatchWrapper86_copies1619 a h).2.1
  have e_832_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_7
  simp only [← c51807, ← c51808, ← c51809] at e_832_7
  have hr := e_832_7
  linear_combination hr

theorem publicBatchWrapper86_f12895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 35) = a (.wire 64 27) * a (.virt 12461) := by
  have c51810 := (publicBatchWrapper86_copies1619 a h).2.2.1
  have c51811 := (publicBatchWrapper86_copies1619 a h).2.2.2.1
  have c51812 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.1
  have e_832_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_8
  simp only [← c51810, ← c51811, ← c51812] at e_832_8
  have hr := e_832_8
  linear_combination hr

theorem publicBatchWrapper86_f12896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 39) = a (.wire 64 27) * a (.virt 12462) := by
  have c51813 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.1
  have c51814 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.1
  have c51815 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.1
  have e_832_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_9
  simp only [← c51813, ← c51814, ← c51815] at e_832_9
  have hr := e_832_9
  linear_combination hr

theorem publicBatchWrapper86_f12897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 43) = a (.wire 64 27) * a (.virt 12463) := by
  have c51816 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.1
  have c51817 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.1
  have c51818 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_832_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_10
  simp only [← c51816, ← c51817, ← c51818] at e_832_10
  have hr := e_832_10
  linear_combination hr

theorem publicBatchWrapper86_f12898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 47) = a (.wire 64 27) * a (.virt 12464) := by
  have c51819 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51820 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51821 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_11
  simp only [← c51819, ← c51820, ← c51821] at e_832_11
  have hr := e_832_11
  linear_combination hr

theorem publicBatchWrapper86_f12899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 51) = a (.wire 64 27) * a (.virt 12465) := by
  have c51822 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51823 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51824 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_12
  simp only [← c51822, ← c51823, ← c51824] at e_832_12
  have hr := e_832_12
  linear_combination hr

theorem publicBatchWrapper86_f12900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 55) = a (.wire 64 27) * a (.virt 12466) := by
  have c51825 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51826 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51827 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_13
  simp only [← c51825, ← c51826, ← c51827] at e_832_13
  have hr := e_832_13
  linear_combination hr

theorem publicBatchWrapper86_f12901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 59) = a (.wire 64 27) * a (.virt 12467) := by
  have c51828 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51829 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51830 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_14
  simp only [← c51828, ← c51829, ← c51830] at e_832_14
  have hr := e_832_14
  linear_combination hr

theorem publicBatchWrapper86_f12902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 63) = a (.wire 64 27) * a (.virt 12468) := by
  have c51831 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51832 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51833 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_15
  simp only [← c51831, ← c51832, ← c51833] at e_832_15
  have hr := e_832_15
  linear_combination hr

theorem publicBatchWrapper86_f12903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 67) = a (.wire 64 27) * a (.virt 12469) := by
  have c51834 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51835 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51836 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_16
  simp only [← c51834, ← c51835, ← c51836] at e_832_16
  have hr := e_832_16
  linear_combination hr

theorem publicBatchWrapper86_f12904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 71) = a (.wire 64 27) * a (.virt 12470) := by
  have c51837 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51838 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51839 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_832_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_17
  simp only [← c51837, ← c51838, ← c51839] at e_832_17
  have hr := e_832_17
  linear_combination hr

theorem publicBatchWrapper86_f12905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 75) = a (.wire 64 27) * a (.virt 12471) := by
  have c51840 := (publicBatchWrapper86_copies1620 a h).1
  have c51841 := (publicBatchWrapper86_copies1620 a h).2.1
  have c51842 := (publicBatchWrapper86_copies1620 a h).2.2.1
  have e_832_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_18
  simp only [← c51840, ← c51841, ← c51842] at e_832_18
  have hr := e_832_18
  linear_combination hr

theorem publicBatchWrapper86_f12906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 79) = a (.wire 64 27) * a (.virt 12472) := by
  have c51843 := (publicBatchWrapper86_copies1620 a h).2.2.2.1
  have c51844 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.1
  have c51845 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.1
  have e_832_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_19
  simp only [← c51843, ← c51844, ← c51845] at e_832_19
  have hr := e_832_19
  linear_combination hr

theorem publicBatchWrapper86_f12907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 3) = a (.wire 64 27) * a (.virt 12473) := by
  have c51846 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.1
  have c51847 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.1
  have c51848 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.1
  have e_833_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_0
  simp only [← c51846, ← c51847, ← c51848] at e_833_0
  have hr := e_833_0
  linear_combination hr

theorem publicBatchWrapper86_f12908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 7) = a (.wire 64 27) * a (.virt 12474) := by
  have c51849 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.1
  have c51850 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51851 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_1
  simp only [← c51849, ← c51850, ← c51851] at e_833_1
  have hr := e_833_1
  linear_combination hr

theorem publicBatchWrapper86_f12909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 11) = a (.wire 64 27) * a (.virt 12475) := by
  have c51852 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51853 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51854 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_2
  simp only [← c51852, ← c51853, ← c51854] at e_833_2
  have hr := e_833_2
  linear_combination hr

theorem publicBatchWrapper86_f12910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 15) = a (.wire 64 27) * a (.virt 12476) := by
  have c51855 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51856 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51857 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_3
  simp only [← c51855, ← c51856, ← c51857] at e_833_3
  have hr := e_833_3
  linear_combination hr

theorem publicBatchWrapper86_f12911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 19) = a (.wire 64 27) * a (.virt 12477) := by
  have c51858 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51859 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51860 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_4
  simp only [← c51858, ← c51859, ← c51860] at e_833_4
  have hr := e_833_4
  linear_combination hr

theorem publicBatchWrapper86_f12912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 23) = a (.wire 64 27) * a (.virt 12478) := by
  have c51861 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51862 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51863 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_5
  simp only [← c51861, ← c51862, ← c51863] at e_833_5
  have hr := e_833_5
  linear_combination hr

theorem publicBatchWrapper86_f12913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 27) = a (.wire 64 27) * a (.virt 12479) := by
  have c51864 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51865 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51866 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_6
  simp only [← c51864, ← c51865, ← c51866] at e_833_6
  have hr := e_833_6
  linear_combination hr

theorem publicBatchWrapper86_f12914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 31) = a (.wire 64 27) * a (.virt 12480) := by
  have c51867 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51868 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51869 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_7
  simp only [← c51867, ← c51868, ← c51869] at e_833_7
  have hr := e_833_7
  linear_combination hr

theorem publicBatchWrapper86_f12915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 35) = a (.wire 64 27) * a (.virt 12481) := by
  have c51870 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51871 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51872 := (publicBatchWrapper86_copies1621 a h).1
  have e_833_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_8
  simp only [← c51870, ← c51871, ← c51872] at e_833_8
  have hr := e_833_8
  linear_combination hr

theorem publicBatchWrapper86_f12916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 39) = a (.wire 64 27) * a (.virt 12482) := by
  have c51873 := (publicBatchWrapper86_copies1621 a h).2.1
  have c51874 := (publicBatchWrapper86_copies1621 a h).2.2.1
  have c51875 := (publicBatchWrapper86_copies1621 a h).2.2.2.1
  have e_833_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_9
  simp only [← c51873, ← c51874, ← c51875] at e_833_9
  have hr := e_833_9
  linear_combination hr

theorem publicBatchWrapper86_f12917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 43) = a (.wire 64 27) * a (.virt 12483) := by
  have c51876 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.1
  have c51877 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.1
  have c51878 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.1
  have e_833_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_10
  simp only [← c51876, ← c51877, ← c51878] at e_833_10
  have hr := e_833_10
  linear_combination hr

theorem publicBatchWrapper86_f12918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 47) = a (.wire 64 27) * a (.virt 12484) := by
  have c51879 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.1
  have c51880 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.1
  have c51881 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.1
  have e_833_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_11
  simp only [← c51879, ← c51880, ← c51881] at e_833_11
  have hr := e_833_11
  linear_combination hr

theorem publicBatchWrapper86_f12919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 51) = a (.wire 64 27) * a (.virt 12485) := by
  have c51882 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51883 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51884 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_12
  simp only [← c51882, ← c51883, ← c51884] at e_833_12
  have hr := e_833_12
  linear_combination hr

theorem publicBatchWrapper86_f12920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 55) = a (.wire 64 27) * a (.virt 12486) := by
  have c51885 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51886 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51887 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_13
  simp only [← c51885, ← c51886, ← c51887] at e_833_13
  have hr := e_833_13
  linear_combination hr

theorem publicBatchWrapper86_f12921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 59) = a (.wire 64 27) * a (.virt 12487) := by
  have c51888 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51889 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51890 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_14
  simp only [← c51888, ← c51889, ← c51890] at e_833_14
  have hr := e_833_14
  linear_combination hr

theorem publicBatchWrapper86_f12922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 63) = a (.wire 64 27) * a (.virt 12488) := by
  have c51891 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51892 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51893 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_15
  simp only [← c51891, ← c51892, ← c51893] at e_833_15
  have hr := e_833_15
  linear_combination hr

theorem publicBatchWrapper86_f12923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 67) = a (.wire 64 27) * a (.virt 12489) := by
  have c51894 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51895 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51896 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_16
  simp only [← c51894, ← c51895, ← c51896] at e_833_16
  have hr := e_833_16
  linear_combination hr

theorem publicBatchWrapper86_f12924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 71) = a (.wire 64 27) * a (.virt 12490) := by
  have c51897 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51898 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51899 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_17
  simp only [← c51897, ← c51898, ← c51899] at e_833_17
  have hr := e_833_17
  linear_combination hr

theorem publicBatchWrapper86_f12925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 75) = a (.wire 64 27) * a (.virt 12491) := by
  have c51900 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51901 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51902 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_18
  simp only [← c51900, ← c51901, ← c51902] at e_833_18
  have hr := e_833_18
  linear_combination hr

theorem publicBatchWrapper86_f12926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 79) = a (.wire 64 27) * a (.virt 12492) := by
  have c51903 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51904 := (publicBatchWrapper86_copies1622 a h).1
  have c51905 := (publicBatchWrapper86_copies1622 a h).2.1
  have e_833_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_19
  simp only [← c51903, ← c51904, ← c51905] at e_833_19
  have hr := e_833_19
  linear_combination hr

theorem publicBatchWrapper86_f12927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 3) = a (.wire 64 27) * a (.virt 12493) := by
  have c51906 := (publicBatchWrapper86_copies1622 a h).2.2.1
  have c51907 := (publicBatchWrapper86_copies1622 a h).2.2.2.1
  have c51908 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.1
  have e_834_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_0
  simp only [← c51906, ← c51907, ← c51908] at e_834_0
  have hr := e_834_0
  linear_combination hr

theorem publicBatchWrapper86_f12928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 7) = a (.wire 64 27) * a (.virt 12494) := by
  have c51909 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.1
  have c51910 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.1
  have c51911 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.1
  have e_834_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_1
  simp only [← c51909, ← c51910, ← c51911] at e_834_1
  have hr := e_834_1
  linear_combination hr

theorem publicBatchWrapper86_f12929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 11) = a (.wire 64 27) * a (.virt 12495) := by
  have c51912 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.1
  have c51913 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.1
  have c51914 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_834_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_2
  simp only [← c51912, ← c51913, ← c51914] at e_834_2
  have hr := e_834_2
  linear_combination hr

theorem publicBatchWrapper86_f12930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 15) = a (.wire 64 27) * a (.virt 12496) := by
  have c51915 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51916 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51917 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_3
  simp only [← c51915, ← c51916, ← c51917] at e_834_3
  have hr := e_834_3
  linear_combination hr

theorem publicBatchWrapper86_f12931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 19) = a (.wire 64 27) * a (.virt 12497) := by
  have c51918 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51919 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51920 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_4
  simp only [← c51918, ← c51919, ← c51920] at e_834_4
  have hr := e_834_4
  linear_combination hr

theorem publicBatchWrapper86_f12932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 23) = a (.wire 64 27) * a (.virt 12498) := by
  have c51921 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51922 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51923 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_5
  simp only [← c51921, ← c51922, ← c51923] at e_834_5
  have hr := e_834_5
  linear_combination hr

theorem publicBatchWrapper86_f12933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 27) = a (.wire 64 27) * a (.virt 12499) := by
  have c51924 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51925 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51926 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_6
  simp only [← c51924, ← c51925, ← c51926] at e_834_6
  have hr := e_834_6
  linear_combination hr

theorem publicBatchWrapper86_f12934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 31) = a (.wire 64 27) * a (.virt 12500) := by
  have c51927 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51928 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51929 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_7
  simp only [← c51927, ← c51928, ← c51929] at e_834_7
  have hr := e_834_7
  linear_combination hr

theorem publicBatchWrapper86_f12935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 35) = a (.wire 64 27) * a (.virt 12501) := by
  have c51930 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51931 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51932 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_8
  simp only [← c51930, ← c51931, ← c51932] at e_834_8
  have hr := e_834_8
  linear_combination hr

theorem publicBatchWrapper86_f12936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 39) = a (.wire 64 27) * a (.virt 12502) := by
  have c51933 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51934 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51935 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_834_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_9
  simp only [← c51933, ← c51934, ← c51935] at e_834_9
  have hr := e_834_9
  linear_combination hr

theorem publicBatchWrapper86_f12937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 43) = a (.wire 64 27) * a (.virt 12503) := by
  have c51936 := (publicBatchWrapper86_copies1623 a h).1
  have c51937 := (publicBatchWrapper86_copies1623 a h).2.1
  have c51938 := (publicBatchWrapper86_copies1623 a h).2.2.1
  have e_834_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_10
  simp only [← c51936, ← c51937, ← c51938] at e_834_10
  have hr := e_834_10
  linear_combination hr

theorem publicBatchWrapper86_f12938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 47) = a (.wire 64 27) * a (.virt 12504) := by
  have c51939 := (publicBatchWrapper86_copies1623 a h).2.2.2.1
  have c51940 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.1
  have c51941 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.1
  have e_834_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_11
  simp only [← c51939, ← c51940, ← c51941] at e_834_11
  have hr := e_834_11
  linear_combination hr

theorem publicBatchWrapper86_f12939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 51) = a (.wire 64 27) * a (.virt 12505) := by
  have c51942 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.1
  have c51943 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.1
  have c51944 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.1
  have e_834_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_12
  simp only [← c51942, ← c51943, ← c51944] at e_834_12
  have hr := e_834_12
  linear_combination hr

theorem publicBatchWrapper86_f12940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 55) = a (.wire 64 27) * a (.virt 12506) := by
  have c51945 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.1
  have c51946 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51947 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_13
  simp only [← c51945, ← c51946, ← c51947] at e_834_13
  have hr := e_834_13
  linear_combination hr

theorem publicBatchWrapper86_f12941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 59) = a (.wire 64 27) * a (.virt 12507) := by
  have c51948 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51949 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51950 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_14
  simp only [← c51948, ← c51949, ← c51950] at e_834_14
  have hr := e_834_14
  linear_combination hr

theorem publicBatchWrapper86_f12942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 63) = a (.wire 64 27) * a (.virt 12508) := by
  have c51951 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51952 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51953 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_15
  simp only [← c51951, ← c51952, ← c51953] at e_834_15
  have hr := e_834_15
  linear_combination hr

theorem publicBatchWrapper86_f12943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 67) = a (.wire 64 27) * a (.virt 12509) := by
  have c51954 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51955 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51956 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_16
  simp only [← c51954, ← c51955, ← c51956] at e_834_16
  have hr := e_834_16
  linear_combination hr

theorem publicBatchWrapper86_f12944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 71) = a (.wire 64 27) * a (.virt 12510) := by
  have c51957 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51958 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51959 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_17
  simp only [← c51957, ← c51958, ← c51959] at e_834_17
  have hr := e_834_17
  linear_combination hr

theorem publicBatchWrapper86_f12945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 75) = a (.wire 64 27) * a (.virt 12511) := by
  have c51960 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51961 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51962 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_18
  simp only [← c51960, ← c51961, ← c51962] at e_834_18
  have hr := e_834_18
  linear_combination hr

theorem publicBatchWrapper86_f12946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 79) = a (.wire 64 27) * a (.virt 12512) := by
  have c51963 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51964 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51965 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_19
  simp only [← c51963, ← c51964, ← c51965] at e_834_19
  have hr := e_834_19
  linear_combination hr

theorem publicBatchWrapper86_f12947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 3) = a (.wire 64 27) * a (.virt 12513) := by
  have c51966 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51967 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51968 := (publicBatchWrapper86_copies1624 a h).1
  have e_835_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_0
  simp only [← c51966, ← c51967, ← c51968] at e_835_0
  have hr := e_835_0
  linear_combination hr

theorem publicBatchWrapper86_f12948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 7) = a (.wire 64 27) * a (.virt 12514) := by
  have c51969 := (publicBatchWrapper86_copies1624 a h).2.1
  have c51970 := (publicBatchWrapper86_copies1624 a h).2.2.1
  have c51971 := (publicBatchWrapper86_copies1624 a h).2.2.2.1
  have e_835_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_1
  simp only [← c51969, ← c51970, ← c51971] at e_835_1
  have hr := e_835_1
  linear_combination hr

theorem publicBatchWrapper86_f12949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 11) = a (.wire 64 27) * a (.virt 12515) := by
  have c51972 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.1
  have c51973 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.1
  have c51974 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.1
  have e_835_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_2
  simp only [← c51972, ← c51973, ← c51974] at e_835_2
  have hr := e_835_2
  linear_combination hr

theorem publicBatchWrapper86_f12950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 15) = a (.wire 64 27) * a (.virt 12516) := by
  have c51975 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.1
  have c51976 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.1
  have c51977 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.1
  have e_835_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_3
  simp only [← c51975, ← c51976, ← c51977] at e_835_3
  have hr := e_835_3
  linear_combination hr

theorem publicBatchWrapper86_f12951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 19) = a (.wire 64 27) * a (.virt 12517) := by
  have c51978 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51979 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51980 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_4
  simp only [← c51978, ← c51979, ← c51980] at e_835_4
  have hr := e_835_4
  linear_combination hr

theorem publicBatchWrapper86_f12952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 23) = a (.wire 64 27) * a (.virt 12518) := by
  have c51981 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51982 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51983 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_5
  simp only [← c51981, ← c51982, ← c51983] at e_835_5
  have hr := e_835_5
  linear_combination hr

theorem publicBatchWrapper86_f12953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 27) = a (.wire 64 27) * a (.virt 12519) := by
  have c51984 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51985 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51986 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_6
  simp only [← c51984, ← c51985, ← c51986] at e_835_6
  have hr := e_835_6
  linear_combination hr

theorem publicBatchWrapper86_f12954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 31) = a (.wire 64 27) * a (.virt 12520) := by
  have c51987 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51988 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51989 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_7
  simp only [← c51987, ← c51988, ← c51989] at e_835_7
  have hr := e_835_7
  linear_combination hr

theorem publicBatchWrapper86_f12955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 35) = a (.wire 64 27) * a (.virt 12521) := by
  have c51990 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51991 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51992 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_8
  simp only [← c51990, ← c51991, ← c51992] at e_835_8
  have hr := e_835_8
  linear_combination hr

theorem publicBatchWrapper86_f12956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 39) = a (.wire 64 27) * a (.virt 12522) := by
  have c51993 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51994 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51995 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_9
  simp only [← c51993, ← c51994, ← c51995] at e_835_9
  have hr := e_835_9
  linear_combination hr

theorem publicBatchWrapper86_f12957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 43) = a (.wire 64 27) * a (.virt 12523) := by
  have c51996 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51997 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51998 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_10
  simp only [← c51996, ← c51997, ← c51998] at e_835_10
  have hr := e_835_10
  linear_combination hr

theorem publicBatchWrapper86_f12958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 47) = a (.wire 64 27) * a (.virt 12524) := by
  have c51999 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52000 := (publicBatchWrapper86_copies1625 a h).1
  have c52001 := (publicBatchWrapper86_copies1625 a h).2.1
  have e_835_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_11
  simp only [← c51999, ← c52000, ← c52001] at e_835_11
  have hr := e_835_11
  linear_combination hr

theorem publicBatchWrapper86_f12959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 51) = a (.wire 64 27) * a (.virt 12525) := by
  have c52002 := (publicBatchWrapper86_copies1625 a h).2.2.1
  have c52003 := (publicBatchWrapper86_copies1625 a h).2.2.2.1
  have c52004 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.1
  have e_835_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_12
  simp only [← c52002, ← c52003, ← c52004] at e_835_12
  have hr := e_835_12
  linear_combination hr

theorem publicBatchWrapper86_f12960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 55) = a (.wire 64 27) * a (.virt 12526) := by
  have c52005 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.1
  have c52006 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.1
  have c52007 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.1
  have e_835_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_13
  simp only [← c52005, ← c52006, ← c52007] at e_835_13
  have hr := e_835_13
  linear_combination hr

theorem publicBatchWrapper86_f12961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 59) = a (.wire 64 27) * a (.virt 12527) := by
  have c52008 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.1
  have c52009 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.1
  have c52010 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_835_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_14
  simp only [← c52008, ← c52009, ← c52010] at e_835_14
  have hr := e_835_14
  linear_combination hr

theorem publicBatchWrapper86_f12962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 63) = a (.wire 64 27) * a (.virt 12528) := by
  have c52011 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52012 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52013 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_15
  simp only [← c52011, ← c52012, ← c52013] at e_835_15
  have hr := e_835_15
  linear_combination hr

theorem publicBatchWrapper86_f12963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 67) = a (.wire 64 27) * a (.virt 12529) := by
  have c52014 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52015 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52016 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_16
  simp only [← c52014, ← c52015, ← c52016] at e_835_16
  have hr := e_835_16
  linear_combination hr

theorem publicBatchWrapper86_f12964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 71) = a (.wire 64 27) * a (.virt 12530) := by
  have c52017 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52018 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52019 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_17
  simp only [← c52017, ← c52018, ← c52019] at e_835_17
  have hr := e_835_17
  linear_combination hr

theorem publicBatchWrapper86_f12965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 75) = a (.wire 64 27) * a (.virt 12531) := by
  have c52020 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52021 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52022 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_18
  simp only [← c52020, ← c52021, ← c52022] at e_835_18
  have hr := e_835_18
  linear_combination hr

theorem publicBatchWrapper86_f12966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 79) = a (.wire 64 27) * a (.virt 12532) := by
  have c52023 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52024 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52025 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_19
  simp only [← c52023, ← c52024, ← c52025] at e_835_19
  have hr := e_835_19
  linear_combination hr

theorem publicBatchWrapper86_f12967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 3) = a (.wire 64 27) * a (.virt 12533) := by
  have c52026 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52027 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52028 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_0
  simp only [← c52026, ← c52027, ← c52028] at e_836_0
  have hr := e_836_0
  linear_combination hr

theorem publicBatchWrapper86_f12968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 7) = a (.wire 64 27) * a (.virt 12534) := by
  have c52029 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52030 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52031 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_836_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_1
  simp only [← c52029, ← c52030, ← c52031] at e_836_1
  have hr := e_836_1
  linear_combination hr

theorem publicBatchWrapper86_f12969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 11) = a (.wire 64 27) * a (.virt 12535) := by
  have c52032 := (publicBatchWrapper86_copies1626 a h).1
  have c52033 := (publicBatchWrapper86_copies1626 a h).2.1
  have c52034 := (publicBatchWrapper86_copies1626 a h).2.2.1
  have e_836_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_2
  simp only [← c52032, ← c52033, ← c52034] at e_836_2
  have hr := e_836_2
  linear_combination hr

theorem publicBatchWrapper86_f12970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 15) = a (.wire 64 27) * a (.virt 12536) := by
  have c52035 := (publicBatchWrapper86_copies1626 a h).2.2.2.1
  have c52036 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.1
  have c52037 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.1
  have e_836_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_3
  simp only [← c52035, ← c52036, ← c52037] at e_836_3
  have hr := e_836_3
  linear_combination hr

theorem publicBatchWrapper86_f12971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 19) = a (.wire 64 27) * a (.virt 12537) := by
  have c52038 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.1
  have c52039 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.1
  have c52040 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.1
  have e_836_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_4
  simp only [← c52038, ← c52039, ← c52040] at e_836_4
  have hr := e_836_4
  linear_combination hr

theorem publicBatchWrapper86_f12972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 23) = a (.wire 64 27) * a (.virt 12538) := by
  have c52041 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.1
  have c52042 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52043 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_5
  simp only [← c52041, ← c52042, ← c52043] at e_836_5
  have hr := e_836_5
  linear_combination hr

theorem publicBatchWrapper86_f12973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 27) = a (.wire 64 27) * a (.virt 12539) := by
  have c52044 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52045 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52046 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_6
  simp only [← c52044, ← c52045, ← c52046] at e_836_6
  have hr := e_836_6
  linear_combination hr

theorem publicBatchWrapper86_f12974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 31) = a (.wire 64 27) * a (.virt 12540) := by
  have c52047 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52048 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52049 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_7
  simp only [← c52047, ← c52048, ← c52049] at e_836_7
  have hr := e_836_7
  linear_combination hr

theorem publicBatchWrapper86_f12975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 35) = a (.wire 64 27) * a (.virt 12541) := by
  have c52050 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52051 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52052 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_8
  simp only [← c52050, ← c52051, ← c52052] at e_836_8
  have hr := e_836_8
  linear_combination hr

theorem publicBatchWrapper86_f12976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 39) = a (.wire 64 27) * a (.virt 12542) := by
  have c52053 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52054 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52055 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_9
  simp only [← c52053, ← c52054, ← c52055] at e_836_9
  have hr := e_836_9
  linear_combination hr

theorem publicBatchWrapper86_f12977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 43) = a (.wire 64 27) * a (.virt 12543) := by
  have c52056 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52057 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52058 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_10
  simp only [← c52056, ← c52057, ← c52058] at e_836_10
  have hr := e_836_10
  linear_combination hr

theorem publicBatchWrapper86_f12978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 47) = a (.wire 64 27) * a (.virt 12544) := by
  have c52059 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52060 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52061 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_11
  simp only [← c52059, ← c52060, ← c52061] at e_836_11
  have hr := e_836_11
  linear_combination hr

theorem publicBatchWrapper86_f12979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 51) = a (.wire 64 27) * a (.virt 12545) := by
  have c52062 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52063 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52064 := (publicBatchWrapper86_copies1627 a h).1
  have e_836_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_12
  simp only [← c52062, ← c52063, ← c52064] at e_836_12
  have hr := e_836_12
  linear_combination hr

theorem publicBatchWrapper86_f12980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 55) = a (.wire 64 27) * a (.virt 12546) := by
  have c52065 := (publicBatchWrapper86_copies1627 a h).2.1
  have c52066 := (publicBatchWrapper86_copies1627 a h).2.2.1
  have c52067 := (publicBatchWrapper86_copies1627 a h).2.2.2.1
  have e_836_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_13
  simp only [← c52065, ← c52066, ← c52067] at e_836_13
  have hr := e_836_13
  linear_combination hr

theorem publicBatchWrapper86_f12981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 59) = a (.wire 64 27) * a (.virt 12547) := by
  have c52068 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.1
  have c52069 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.1
  have c52070 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.1
  have e_836_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_14
  simp only [← c52068, ← c52069, ← c52070] at e_836_14
  have hr := e_836_14
  linear_combination hr

theorem publicBatchWrapper86_f12982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 63) = a (.wire 64 27) * a (.virt 12548) := by
  have c52071 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.1
  have c52072 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.1
  have c52073 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.1
  have e_836_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_15
  simp only [← c52071, ← c52072, ← c52073] at e_836_15
  have hr := e_836_15
  linear_combination hr

theorem publicBatchWrapper86_f12983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 67) = a (.wire 64 27) * a (.virt 12549) := by
  have c52074 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52075 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52076 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_16
  simp only [← c52074, ← c52075, ← c52076] at e_836_16
  have hr := e_836_16
  linear_combination hr

theorem publicBatchWrapper86_f12984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 71) = a (.wire 64 27) * a (.virt 12550) := by
  have c52077 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52078 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52079 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_17
  simp only [← c52077, ← c52078, ← c52079] at e_836_17
  have hr := e_836_17
  linear_combination hr

theorem publicBatchWrapper86_f12985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 75) = a (.wire 64 27) * a (.virt 12551) := by
  have c52080 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52081 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52082 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_18
  simp only [← c52080, ← c52081, ← c52082] at e_836_18
  have hr := e_836_18
  linear_combination hr

theorem publicBatchWrapper86_f12986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 79) = a (.wire 64 27) * a (.virt 12552) := by
  have c52083 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52084 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52085 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_19
  simp only [← c52083, ← c52084, ← c52085] at e_836_19
  have hr := e_836_19
  linear_combination hr

theorem publicBatchWrapper86_f12987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 3) = a (.wire 64 27) * a (.virt 12553) := by
  have c52086 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52087 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52088 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_0
  simp only [← c52086, ← c52087, ← c52088] at e_837_0
  have hr := e_837_0
  linear_combination hr

theorem publicBatchWrapper86_f12988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 7) = a (.wire 64 27) * a (.virt 12554) := by
  have c52089 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52090 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52091 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_1
  simp only [← c52089, ← c52090, ← c52091] at e_837_1
  have hr := e_837_1
  linear_combination hr

theorem publicBatchWrapper86_f12989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 11) = a (.wire 64 27) * a (.virt 12555) := by
  have c52092 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52093 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52094 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_2
  simp only [← c52092, ← c52093, ← c52094] at e_837_2
  have hr := e_837_2
  linear_combination hr

theorem publicBatchWrapper86_f12990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 15) = a (.wire 64 27) * a (.virt 12556) := by
  have c52095 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52096 := (publicBatchWrapper86_copies1628 a h).1
  have c52097 := (publicBatchWrapper86_copies1628 a h).2.1
  have e_837_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_3
  simp only [← c52095, ← c52096, ← c52097] at e_837_3
  have hr := e_837_3
  linear_combination hr

theorem publicBatchWrapper86_f12991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 19) = a (.wire 64 27) * a (.virt 12557) := by
  have c52098 := (publicBatchWrapper86_copies1628 a h).2.2.1
  have c52099 := (publicBatchWrapper86_copies1628 a h).2.2.2.1
  have c52100 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.1
  have e_837_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_4
  simp only [← c52098, ← c52099, ← c52100] at e_837_4
  have hr := e_837_4
  linear_combination hr

theorem publicBatchWrapper86_f12992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 23) = a (.wire 64 27) * a (.virt 12558) := by
  have c52101 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.1
  have c52102 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.1
  have c52103 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.1
  have e_837_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_5
  simp only [← c52101, ← c52102, ← c52103] at e_837_5
  have hr := e_837_5
  linear_combination hr

theorem publicBatchWrapper86_f12993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 27) = a (.wire 64 27) * a (.virt 12559) := by
  have c52104 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.1
  have c52105 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.1
  have c52106 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_837_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_6
  simp only [← c52104, ← c52105, ← c52106] at e_837_6
  have hr := e_837_6
  linear_combination hr

theorem publicBatchWrapper86_f12994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 31) = a (.wire 64 27) * a (.virt 12560) := by
  have c52107 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52108 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52109 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_7
  simp only [← c52107, ← c52108, ← c52109] at e_837_7
  have hr := e_837_7
  linear_combination hr

theorem publicBatchWrapper86_f12995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 35) = a (.wire 64 27) * a (.virt 12561) := by
  have c52110 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52111 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52112 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_8
  simp only [← c52110, ← c52111, ← c52112] at e_837_8
  have hr := e_837_8
  linear_combination hr

theorem publicBatchWrapper86_f12996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 39) = a (.wire 64 27) * a (.virt 12562) := by
  have c52113 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52114 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52115 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_9
  simp only [← c52113, ← c52114, ← c52115] at e_837_9
  have hr := e_837_9
  linear_combination hr

theorem publicBatchWrapper86_f12997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 43) = a (.wire 64 27) * a (.virt 12563) := by
  have c52116 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52117 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52118 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_10
  simp only [← c52116, ← c52117, ← c52118] at e_837_10
  have hr := e_837_10
  linear_combination hr

theorem publicBatchWrapper86_f12998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 47) = a (.wire 64 27) * a (.virt 12564) := by
  have c52119 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52120 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52121 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_11
  simp only [← c52119, ← c52120, ← c52121] at e_837_11
  have hr := e_837_11
  linear_combination hr

theorem publicBatchWrapper86_f12999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 51) = a (.wire 64 27) * a (.virt 12565) := by
  have c52122 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52123 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52124 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_12
  simp only [← c52122, ← c52123, ← c52124] at e_837_12
  have hr := e_837_12
  linear_combination hr

theorem publicBatchWrapper86_f13000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 55) = a (.wire 64 27) * a (.virt 12566) := by
  have c52125 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52126 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52127 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_837_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_13
  simp only [← c52125, ← c52126, ← c52127] at e_837_13
  have hr := e_837_13
  linear_combination hr

theorem publicBatchWrapper86_f13001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 59) = a (.wire 64 27) * a (.virt 12567) := by
  have c52128 := (publicBatchWrapper86_copies1629 a h).1
  have c52129 := (publicBatchWrapper86_copies1629 a h).2.1
  have c52130 := (publicBatchWrapper86_copies1629 a h).2.2.1
  have e_837_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_14
  simp only [← c52128, ← c52129, ← c52130] at e_837_14
  have hr := e_837_14
  linear_combination hr

theorem publicBatchWrapper86_f13002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 63) = a (.wire 64 27) * a (.virt 12568) := by
  have c52131 := (publicBatchWrapper86_copies1629 a h).2.2.2.1
  have c52132 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.1
  have c52133 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.1
  have e_837_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_15
  simp only [← c52131, ← c52132, ← c52133] at e_837_15
  have hr := e_837_15
  linear_combination hr

theorem publicBatchWrapper86_f13003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 67) = a (.wire 64 27) * a (.virt 12569) := by
  have c52134 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.1
  have c52135 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.1
  have c52136 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.1
  have e_837_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_16
  simp only [← c52134, ← c52135, ← c52136] at e_837_16
  have hr := e_837_16
  linear_combination hr

theorem publicBatchWrapper86_f13004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 71) = a (.wire 64 63) * a (.virt 12610) := by
  have c52137 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.1
  have c52138 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52139 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_17
  simp only [← c52137, ← c52138, ← c52139] at e_837_17
  have hr := e_837_17
  linear_combination hr

theorem publicBatchWrapper86_f13005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 75) = a (.wire 64 63) * a (.virt 12611) := by
  have c52140 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52141 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52142 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_18
  simp only [← c52140, ← c52141, ← c52142] at e_837_18
  have hr := e_837_18
  linear_combination hr

theorem publicBatchWrapper86_f13006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 79) = a (.wire 64 63) * a (.virt 12612) := by
  have c52143 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52144 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52145 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_19
  simp only [← c52143, ← c52144, ← c52145] at e_837_19
  have hr := e_837_19
  linear_combination hr

theorem publicBatchWrapper86_f13007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 3) = a (.wire 64 63) * a (.virt 12613) := by
  have c52146 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52147 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52148 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_0
  simp only [← c52146, ← c52147, ← c52148] at e_838_0
  have hr := e_838_0
  linear_combination hr

theorem publicBatchWrapper86_f13008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 7) = a (.wire 64 63) * a (.virt 12614) := by
  have c52149 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52150 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52151 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_1
  simp only [← c52149, ← c52150, ← c52151] at e_838_1
  have hr := e_838_1
  linear_combination hr

theorem publicBatchWrapper86_f13009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 11) = a (.wire 64 63) * a (.virt 12615) := by
  have c52152 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52153 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52154 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_2
  simp only [← c52152, ← c52153, ← c52154] at e_838_2
  have hr := e_838_2
  linear_combination hr

theorem publicBatchWrapper86_f13010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 15) = a (.wire 64 63) * a (.virt 12616) := by
  have c52155 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52156 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52157 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_3
  simp only [← c52155, ← c52156, ← c52157] at e_838_3
  have hr := e_838_3
  linear_combination hr

theorem publicBatchWrapper86_f13011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 19) = a (.wire 64 63) * a (.virt 12617) := by
  have c52158 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52159 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52160 := (publicBatchWrapper86_copies1630 a h).1
  have e_838_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_4
  simp only [← c52158, ← c52159, ← c52160] at e_838_4
  have hr := e_838_4
  linear_combination hr

theorem publicBatchWrapper86_f13012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 23) = a (.wire 64 63) * a (.virt 12618) := by
  have c52161 := (publicBatchWrapper86_copies1630 a h).2.1
  have c52162 := (publicBatchWrapper86_copies1630 a h).2.2.1
  have c52163 := (publicBatchWrapper86_copies1630 a h).2.2.2.1
  have e_838_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_5
  simp only [← c52161, ← c52162, ← c52163] at e_838_5
  have hr := e_838_5
  linear_combination hr

theorem publicBatchWrapper86_f13013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 27) = a (.wire 64 63) * a (.virt 12619) := by
  have c52164 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.1
  have c52165 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.1
  have c52166 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.1
  have e_838_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_6
  simp only [← c52164, ← c52165, ← c52166] at e_838_6
  have hr := e_838_6
  linear_combination hr

theorem publicBatchWrapper86_f13014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 31) = a (.wire 64 63) * a (.virt 12620) := by
  have c52167 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.1
  have c52168 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.1
  have c52169 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.1
  have e_838_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_7
  simp only [← c52167, ← c52168, ← c52169] at e_838_7
  have hr := e_838_7
  linear_combination hr

theorem publicBatchWrapper86_f13015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 35) = a (.wire 64 63) * a (.virt 12621) := by
  have c52170 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52171 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52172 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_8
  simp only [← c52170, ← c52171, ← c52172] at e_838_8
  have hr := e_838_8
  linear_combination hr

theorem publicBatchWrapper86_f13016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 39) = a (.wire 64 63) * a (.virt 12622) := by
  have c52173 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52174 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52175 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_9
  simp only [← c52173, ← c52174, ← c52175] at e_838_9
  have hr := e_838_9
  linear_combination hr

theorem publicBatchWrapper86_f13017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 43) = a (.wire 64 63) * a (.virt 12623) := by
  have c52176 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52177 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52178 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_10
  simp only [← c52176, ← c52177, ← c52178] at e_838_10
  have hr := e_838_10
  linear_combination hr

theorem publicBatchWrapper86_f13018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 47) = a (.wire 64 63) * a (.virt 12624) := by
  have c52179 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52180 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52181 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_11
  simp only [← c52179, ← c52180, ← c52181] at e_838_11
  have hr := e_838_11
  linear_combination hr

theorem publicBatchWrapper86_f13019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 51) = a (.wire 64 63) * a (.virt 12625) := by
  have c52182 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52183 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52184 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_12
  simp only [← c52182, ← c52183, ← c52184] at e_838_12
  have hr := e_838_12
  linear_combination hr

theorem publicBatchWrapper86_f13020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 55) = a (.wire 64 63) * a (.virt 12626) := by
  have c52185 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52186 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52187 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_13
  simp only [← c52185, ← c52186, ← c52187] at e_838_13
  have hr := e_838_13
  linear_combination hr

theorem publicBatchWrapper86_f13021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 59) = a (.wire 64 63) * a (.virt 12627) := by
  have c52188 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52189 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52190 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_14
  simp only [← c52188, ← c52189, ← c52190] at e_838_14
  have hr := e_838_14
  linear_combination hr

theorem publicBatchWrapper86_f13022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 63) = a (.wire 64 63) * a (.virt 12628) := by
  have c52191 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52192 := (publicBatchWrapper86_copies1631 a h).1
  have c52193 := (publicBatchWrapper86_copies1631 a h).2.1
  have e_838_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_15
  simp only [← c52191, ← c52192, ← c52193] at e_838_15
  have hr := e_838_15
  linear_combination hr

theorem publicBatchWrapper86_f13023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 67) = a (.wire 64 63) * a (.virt 12629) := by
  have c52194 := (publicBatchWrapper86_copies1631 a h).2.2.1
  have c52195 := (publicBatchWrapper86_copies1631 a h).2.2.2.1
  have c52196 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.1
  have e_838_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_16
  simp only [← c52194, ← c52195, ← c52196] at e_838_16
  have hr := e_838_16
  linear_combination hr

theorem publicBatchWrapper86_f13024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 71) = a (.wire 64 63) * a (.virt 12630) := by
  have c52197 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.1
  have c52198 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.1
  have c52199 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.1
  have e_838_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_17
  simp only [← c52197, ← c52198, ← c52199] at e_838_17
  have hr := e_838_17
  linear_combination hr

theorem publicBatchWrapper86_f13025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 75) = a (.wire 64 63) * a (.virt 12631) := by
  have c52200 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.1
  have c52201 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.1
  have c52202 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_838_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_18
  simp only [← c52200, ← c52201, ← c52202] at e_838_18
  have hr := e_838_18
  linear_combination hr

theorem publicBatchWrapper86_f13026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 79) = a (.wire 64 63) * a (.virt 12632) := by
  have c52203 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52204 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52205 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_19
  simp only [← c52203, ← c52204, ← c52205] at e_838_19
  have hr := e_838_19
  linear_combination hr

theorem publicBatchWrapper86_f13027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 3) = a (.wire 64 63) * a (.virt 12633) := by
  have c52206 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52207 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52208 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_0
  simp only [← c52206, ← c52207, ← c52208] at e_839_0
  have hr := e_839_0
  linear_combination hr

theorem publicBatchWrapper86_f13028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 7) = a (.wire 64 63) * a (.virt 12634) := by
  have c52209 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52210 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52211 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_1
  simp only [← c52209, ← c52210, ← c52211] at e_839_1
  have hr := e_839_1
  linear_combination hr

theorem publicBatchWrapper86_f13029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 11) = a (.wire 64 63) * a (.virt 12635) := by
  have c52212 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52213 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52214 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_2
  simp only [← c52212, ← c52213, ← c52214] at e_839_2
  have hr := e_839_2
  linear_combination hr

theorem publicBatchWrapper86_f13030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 15) = a (.wire 64 63) * a (.virt 12636) := by
  have c52215 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52216 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52217 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_3
  simp only [← c52215, ← c52216, ← c52217] at e_839_3
  have hr := e_839_3
  linear_combination hr

theorem publicBatchWrapper86_f13031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 19) = a (.wire 64 63) * a (.virt 12637) := by
  have c52218 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52219 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52220 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_4
  simp only [← c52218, ← c52219, ← c52220] at e_839_4
  have hr := e_839_4
  linear_combination hr

theorem publicBatchWrapper86_f13032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 23) = a (.wire 64 63) * a (.virt 12638) := by
  have c52221 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52222 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52223 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_839_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_5
  simp only [← c52221, ← c52222, ← c52223] at e_839_5
  have hr := e_839_5
  linear_combination hr

theorem publicBatchWrapper86_f13033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 27) = a (.wire 64 63) * a (.virt 12639) := by
  have c52224 := (publicBatchWrapper86_copies1632 a h).1
  have c52225 := (publicBatchWrapper86_copies1632 a h).2.1
  have c52226 := (publicBatchWrapper86_copies1632 a h).2.2.1
  have e_839_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_6
  simp only [← c52224, ← c52225, ← c52226] at e_839_6
  have hr := e_839_6
  linear_combination hr

theorem publicBatchWrapper86_f13034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 31) = a (.wire 64 63) * a (.virt 12640) := by
  have c52227 := (publicBatchWrapper86_copies1632 a h).2.2.2.1
  have c52228 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.1
  have c52229 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.1
  have e_839_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_7
  simp only [← c52227, ← c52228, ← c52229] at e_839_7
  have hr := e_839_7
  linear_combination hr

theorem publicBatchWrapper86_f13035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 35) = a (.wire 64 63) * a (.virt 12641) := by
  have c52230 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.1
  have c52231 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.1
  have c52232 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.1
  have e_839_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_8
  simp only [← c52230, ← c52231, ← c52232] at e_839_8
  have hr := e_839_8
  linear_combination hr

theorem publicBatchWrapper86_f13036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 39) = a (.wire 64 63) * a (.virt 12642) := by
  have c52233 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.1
  have c52234 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52235 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_9
  simp only [← c52233, ← c52234, ← c52235] at e_839_9
  have hr := e_839_9
  linear_combination hr

theorem publicBatchWrapper86_f13037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 43) = a (.wire 64 63) * a (.virt 12643) := by
  have c52236 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52237 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52238 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_10
  simp only [← c52236, ← c52237, ← c52238] at e_839_10
  have hr := e_839_10
  linear_combination hr

theorem publicBatchWrapper86_f13038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 47) = a (.wire 64 63) * a (.virt 12644) := by
  have c52239 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52240 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52241 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_11
  simp only [← c52239, ← c52240, ← c52241] at e_839_11
  have hr := e_839_11
  linear_combination hr

theorem publicBatchWrapper86_f13039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 51) = a (.wire 64 63) * a (.virt 12645) := by
  have c52242 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52243 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52244 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_12
  simp only [← c52242, ← c52243, ← c52244] at e_839_12
  have hr := e_839_12
  linear_combination hr

theorem publicBatchWrapper86_f13040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 55) = a (.wire 64 63) * a (.virt 12646) := by
  have c52245 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52246 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52247 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_13
  simp only [← c52245, ← c52246, ← c52247] at e_839_13
  have hr := e_839_13
  linear_combination hr

theorem publicBatchWrapper86_f13041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 59) = a (.wire 64 63) * a (.virt 12647) := by
  have c52248 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52249 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52250 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_14
  simp only [← c52248, ← c52249, ← c52250] at e_839_14
  have hr := e_839_14
  linear_combination hr

theorem publicBatchWrapper86_f13042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 63) = a (.wire 64 63) * a (.virt 12648) := by
  have c52251 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52252 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52253 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_15
  simp only [← c52251, ← c52252, ← c52253] at e_839_15
  have hr := e_839_15
  linear_combination hr

theorem publicBatchWrapper86_f13043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 67) = a (.wire 64 63) * a (.virt 12649) := by
  have c52254 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52255 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52256 := (publicBatchWrapper86_copies1633 a h).1
  have e_839_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_16
  simp only [← c52254, ← c52255, ← c52256] at e_839_16
  have hr := e_839_16
  linear_combination hr

theorem publicBatchWrapper86_f13044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 71) = a (.wire 64 63) * a (.virt 12650) := by
  have c52257 := (publicBatchWrapper86_copies1633 a h).2.1
  have c52258 := (publicBatchWrapper86_copies1633 a h).2.2.1
  have c52259 := (publicBatchWrapper86_copies1633 a h).2.2.2.1
  have e_839_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_17
  simp only [← c52257, ← c52258, ← c52259] at e_839_17
  have hr := e_839_17
  linear_combination hr

theorem publicBatchWrapper86_f13045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 75) = a (.wire 64 63) * a (.virt 12651) := by
  have c52260 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.1
  have c52261 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.1
  have c52262 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.1
  have e_839_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_18
  simp only [← c52260, ← c52261, ← c52262] at e_839_18
  have hr := e_839_18
  linear_combination hr

theorem publicBatchWrapper86_f13046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 79) = a (.wire 64 63) * a (.virt 12652) := by
  have c52263 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.1
  have c52264 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.1
  have c52265 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.1
  have e_839_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_19
  simp only [← c52263, ← c52264, ← c52265] at e_839_19
  have hr := e_839_19
  linear_combination hr

theorem publicBatchWrapper86_f13047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 3) = a (.wire 64 63) * a (.virt 12653) := by
  have c52266 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52267 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52268 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_0
  simp only [← c52266, ← c52267, ← c52268] at e_840_0
  have hr := e_840_0
  linear_combination hr

theorem publicBatchWrapper86_f13048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 7) = a (.wire 64 63) * a (.virt 12654) := by
  have c52269 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52270 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52271 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_1
  simp only [← c52269, ← c52270, ← c52271] at e_840_1
  have hr := e_840_1
  linear_combination hr

theorem publicBatchWrapper86_f13049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 11) = a (.wire 64 63) * a (.virt 12655) := by
  have c52272 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52273 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52274 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_2
  simp only [← c52272, ← c52273, ← c52274] at e_840_2
  have hr := e_840_2
  linear_combination hr

theorem publicBatchWrapper86_f13050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 15) = a (.wire 64 63) * a (.virt 12656) := by
  have c52275 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52276 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52277 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_3
  simp only [← c52275, ← c52276, ← c52277] at e_840_3
  have hr := e_840_3
  linear_combination hr

theorem publicBatchWrapper86_f13051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 19) = a (.wire 64 63) * a (.virt 12657) := by
  have c52278 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52279 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52280 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_4
  simp only [← c52278, ← c52279, ← c52280] at e_840_4
  have hr := e_840_4
  linear_combination hr

theorem publicBatchWrapper86_f13052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 23) = a (.wire 64 63) * a (.virt 12658) := by
  have c52281 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52282 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52283 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_5
  simp only [← c52281, ← c52282, ← c52283] at e_840_5
  have hr := e_840_5
  linear_combination hr

theorem publicBatchWrapper86_f13053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 27) = a (.wire 64 63) * a (.virt 12659) := by
  have c52284 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52285 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52286 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_6
  simp only [← c52284, ← c52285, ← c52286] at e_840_6
  have hr := e_840_6
  linear_combination hr

theorem publicBatchWrapper86_f13054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 31) = a (.wire 64 63) * a (.virt 12660) := by
  have c52287 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52288 := (publicBatchWrapper86_copies1634 a h).1
  have c52289 := (publicBatchWrapper86_copies1634 a h).2.1
  have e_840_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_7
  simp only [← c52287, ← c52288, ← c52289] at e_840_7
  have hr := e_840_7
  linear_combination hr

theorem publicBatchWrapper86_f13055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 35) = a (.wire 64 63) * a (.virt 12661) := by
  have c52290 := (publicBatchWrapper86_copies1634 a h).2.2.1
  have c52291 := (publicBatchWrapper86_copies1634 a h).2.2.2.1
  have c52292 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.1
  have e_840_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_8
  simp only [← c52290, ← c52291, ← c52292] at e_840_8
  have hr := e_840_8
  linear_combination hr

theorem publicBatchWrapper86_f13056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 39) = a (.wire 64 63) * a (.virt 12662) := by
  have c52293 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.1
  have c52294 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.1
  have c52295 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.1
  have e_840_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_9
  simp only [← c52293, ← c52294, ← c52295] at e_840_9
  have hr := e_840_9
  linear_combination hr

theorem publicBatchWrapper86_f13057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 43) = a (.wire 64 63) * a (.virt 12663) := by
  have c52296 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.1
  have c52297 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.1
  have c52298 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_840_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_10
  simp only [← c52296, ← c52297, ← c52298] at e_840_10
  have hr := e_840_10
  linear_combination hr

theorem publicBatchWrapper86_f13058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 47) = a (.wire 64 63) * a (.virt 12664) := by
  have c52299 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52300 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52301 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_11
  simp only [← c52299, ← c52300, ← c52301] at e_840_11
  have hr := e_840_11
  linear_combination hr

theorem publicBatchWrapper86_f13059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 51) = a (.wire 64 63) * a (.virt 12665) := by
  have c52302 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52303 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52304 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_12
  simp only [← c52302, ← c52303, ← c52304] at e_840_12
  have hr := e_840_12
  linear_combination hr

theorem publicBatchWrapper86_f13060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 55) = a (.wire 64 63) * a (.virt 12666) := by
  have c52305 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52306 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52307 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_13
  simp only [← c52305, ← c52306, ← c52307] at e_840_13
  have hr := e_840_13
  linear_combination hr

theorem publicBatchWrapper86_f13061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 59) = a (.wire 64 63) * a (.virt 12667) := by
  have c52308 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52309 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52310 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_14
  simp only [← c52308, ← c52309, ← c52310] at e_840_14
  have hr := e_840_14
  linear_combination hr

theorem publicBatchWrapper86_f13062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 63) = a (.wire 64 63) * a (.virt 12668) := by
  have c52311 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52312 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52313 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_15
  simp only [← c52311, ← c52312, ← c52313] at e_840_15
  have hr := e_840_15
  linear_combination hr

theorem publicBatchWrapper86_f13063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 67) = a (.wire 64 63) * a (.virt 12669) := by
  have c52314 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52315 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52316 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_16
  simp only [← c52314, ← c52315, ← c52316] at e_840_16
  have hr := e_840_16
  linear_combination hr

theorem publicBatchWrapper86_f13064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 71) = a (.wire 64 63) * a (.virt 12670) := by
  have c52317 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52318 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52319 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_840_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_17
  simp only [← c52317, ← c52318, ← c52319] at e_840_17
  have hr := e_840_17
  linear_combination hr

theorem publicBatchWrapper86_f13065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 75) = a (.wire 64 63) * a (.virt 12671) := by
  have c52320 := (publicBatchWrapper86_copies1635 a h).1
  have c52321 := (publicBatchWrapper86_copies1635 a h).2.1
  have c52322 := (publicBatchWrapper86_copies1635 a h).2.2.1
  have e_840_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_18
  simp only [← c52320, ← c52321, ← c52322] at e_840_18
  have hr := e_840_18
  linear_combination hr

theorem publicBatchWrapper86_f13066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 79) = a (.wire 64 63) * a (.virt 12672) := by
  have c52323 := (publicBatchWrapper86_copies1635 a h).2.2.2.1
  have c52324 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.1
  have c52325 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.1
  have e_840_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_19
  simp only [← c52323, ← c52324, ← c52325] at e_840_19
  have hr := e_840_19
  linear_combination hr

theorem publicBatchWrapper86_f13067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 3) = a (.wire 64 63) * a (.virt 12673) := by
  have c52326 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.1
  have c52327 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.1
  have c52328 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.1
  have e_841_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_0
  simp only [← c52326, ← c52327, ← c52328] at e_841_0
  have hr := e_841_0
  linear_combination hr

theorem publicBatchWrapper86_f13068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 7) = a (.wire 64 63) * a (.virt 12674) := by
  have c52329 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.1
  have c52330 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52331 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_1
  simp only [← c52329, ← c52330, ← c52331] at e_841_1
  have hr := e_841_1
  linear_combination hr

theorem publicBatchWrapper86_f13069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 11) = a (.wire 64 63) * a (.virt 12675) := by
  have c52332 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52333 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52334 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_2
  simp only [← c52332, ← c52333, ← c52334] at e_841_2
  have hr := e_841_2
  linear_combination hr

theorem publicBatchWrapper86_f13070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 15) = a (.wire 64 63) * a (.virt 12676) := by
  have c52335 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52336 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52337 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_3
  simp only [← c52335, ← c52336, ← c52337] at e_841_3
  have hr := e_841_3
  linear_combination hr

theorem publicBatchWrapper86_f13071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 19) = a (.wire 64 63) * a (.virt 12677) := by
  have c52338 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52339 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52340 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_4
  simp only [← c52338, ← c52339, ← c52340] at e_841_4
  have hr := e_841_4
  linear_combination hr

theorem publicBatchWrapper86_f13072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 23) = a (.wire 64 63) * a (.virt 12678) := by
  have c52341 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52342 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52343 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_5
  simp only [← c52341, ← c52342, ← c52343] at e_841_5
  have hr := e_841_5
  linear_combination hr

theorem publicBatchWrapper86_f13073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 27) = a (.wire 64 63) * a (.virt 12679) := by
  have c52344 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52345 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52346 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_6
  simp only [← c52344, ← c52345, ← c52346] at e_841_6
  have hr := e_841_6
  linear_combination hr

theorem publicBatchWrapper86_f13074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 31) = a (.wire 64 63) * a (.virt 12680) := by
  have c52347 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52348 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52349 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_7
  simp only [← c52347, ← c52348, ← c52349] at e_841_7
  have hr := e_841_7
  linear_combination hr

theorem publicBatchWrapper86_f13075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 35) = a (.wire 64 63) * a (.virt 12681) := by
  have c52350 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52351 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52352 := (publicBatchWrapper86_copies1636 a h).1
  have e_841_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_8
  simp only [← c52350, ← c52351, ← c52352] at e_841_8
  have hr := e_841_8
  linear_combination hr

theorem publicBatchWrapper86_f13076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 39) = a (.wire 64 63) * a (.virt 12682) := by
  have c52353 := (publicBatchWrapper86_copies1636 a h).2.1
  have c52354 := (publicBatchWrapper86_copies1636 a h).2.2.1
  have c52355 := (publicBatchWrapper86_copies1636 a h).2.2.2.1
  have e_841_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_9
  simp only [← c52353, ← c52354, ← c52355] at e_841_9
  have hr := e_841_9
  linear_combination hr

theorem publicBatchWrapper86_f13077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 43) = a (.wire 64 63) * a (.virt 12683) := by
  have c52356 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.1
  have c52357 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.1
  have c52358 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.1
  have e_841_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_10
  simp only [← c52356, ← c52357, ← c52358] at e_841_10
  have hr := e_841_10
  linear_combination hr

theorem publicBatchWrapper86_f13078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 47) = a (.wire 64 63) * a (.virt 12684) := by
  have c52359 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.1
  have c52360 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.1
  have c52361 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.1
  have e_841_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_11
  simp only [← c52359, ← c52360, ← c52361] at e_841_11
  have hr := e_841_11
  linear_combination hr

theorem publicBatchWrapper86_f13079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 51) = a (.wire 64 63) * a (.virt 12685) := by
  have c52362 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52363 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52364 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_12
  simp only [← c52362, ← c52363, ← c52364] at e_841_12
  have hr := e_841_12
  linear_combination hr

theorem publicBatchWrapper86_f13080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 55) = a (.wire 64 63) * a (.virt 12686) := by
  have c52365 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52366 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52367 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_13
  simp only [← c52365, ← c52366, ← c52367] at e_841_13
  have hr := e_841_13
  linear_combination hr

theorem publicBatchWrapper86_f13081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 59) = a (.wire 64 63) * a (.virt 12687) := by
  have c52368 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52369 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52370 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_14
  simp only [← c52368, ← c52369, ← c52370] at e_841_14
  have hr := e_841_14
  linear_combination hr

theorem publicBatchWrapper86_f13082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 63) = a (.wire 64 63) * a (.virt 12688) := by
  have c52371 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52372 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52373 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_15
  simp only [← c52371, ← c52372, ← c52373] at e_841_15
  have hr := e_841_15
  linear_combination hr

theorem publicBatchWrapper86_f13083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 67) = a (.wire 64 63) * a (.virt 12689) := by
  have c52374 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52375 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52376 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_16
  simp only [← c52374, ← c52375, ← c52376] at e_841_16
  have hr := e_841_16
  linear_combination hr

theorem publicBatchWrapper86_f13084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 71) = a (.wire 64 63) * a (.virt 12690) := by
  have c52377 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52378 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52379 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_17
  simp only [← c52377, ← c52378, ← c52379] at e_841_17
  have hr := e_841_17
  linear_combination hr

theorem publicBatchWrapper86_f13085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 75) = a (.wire 64 63) * a (.virt 12691) := by
  have c52380 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52381 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52382 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_18
  simp only [← c52380, ← c52381, ← c52382] at e_841_18
  have hr := e_841_18
  linear_combination hr

theorem publicBatchWrapper86_f13086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 79) = a (.wire 64 63) * a (.virt 12692) := by
  have c52383 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52384 := (publicBatchWrapper86_copies1637 a h).1
  have c52385 := (publicBatchWrapper86_copies1637 a h).2.1
  have e_841_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_19
  simp only [← c52383, ← c52384, ← c52385] at e_841_19
  have hr := e_841_19
  linear_combination hr

theorem publicBatchWrapper86_f13087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 3) = a (.wire 64 63) * a (.virt 12693) := by
  have c52386 := (publicBatchWrapper86_copies1637 a h).2.2.1
  have c52387 := (publicBatchWrapper86_copies1637 a h).2.2.2.1
  have c52388 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.1
  have e_842_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_0
  simp only [← c52386, ← c52387, ← c52388] at e_842_0
  have hr := e_842_0
  linear_combination hr

theorem publicBatchWrapper86_f13088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 7) = a (.wire 64 63) * a (.virt 12694) := by
  have c52389 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.1
  have c52390 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.1
  have c52391 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.1
  have e_842_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_1
  simp only [← c52389, ← c52390, ← c52391] at e_842_1
  have hr := e_842_1
  linear_combination hr

theorem publicBatchWrapper86_f13089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 11) = a (.wire 64 63) * a (.virt 12695) := by
  have c52392 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.1
  have c52393 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.1
  have c52394 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_842_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_2
  simp only [← c52392, ← c52393, ← c52394] at e_842_2
  have hr := e_842_2
  linear_combination hr

theorem publicBatchWrapper86_f13090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 15) = a (.wire 64 63) * a (.virt 12696) := by
  have c52395 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52396 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52397 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_3
  simp only [← c52395, ← c52396, ← c52397] at e_842_3
  have hr := e_842_3
  linear_combination hr

theorem publicBatchWrapper86_f13091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 19) = a (.wire 64 63) * a (.virt 12697) := by
  have c52398 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52399 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52400 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_4
  simp only [← c52398, ← c52399, ← c52400] at e_842_4
  have hr := e_842_4
  linear_combination hr

theorem publicBatchWrapper86_f13092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 23) = a (.wire 64 63) * a (.virt 12698) := by
  have c52401 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52402 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52403 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_5
  simp only [← c52401, ← c52402, ← c52403] at e_842_5
  have hr := e_842_5
  linear_combination hr

theorem publicBatchWrapper86_f13093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 27) = a (.wire 64 63) * a (.virt 12699) := by
  have c52404 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52405 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52406 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_6
  simp only [← c52404, ← c52405, ← c52406] at e_842_6
  have hr := e_842_6
  linear_combination hr

theorem publicBatchWrapper86_f13094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 31) = a (.wire 64 63) * a (.virt 12700) := by
  have c52407 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52408 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52409 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_7
  simp only [← c52407, ← c52408, ← c52409] at e_842_7
  have hr := e_842_7
  linear_combination hr

theorem publicBatchWrapper86_f13095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 35) = a (.wire 64 63) * a (.virt 12701) := by
  have c52410 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52411 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52412 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_8
  simp only [← c52410, ← c52411, ← c52412] at e_842_8
  have hr := e_842_8
  linear_combination hr

theorem publicBatchWrapper86_f13096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 39) = a (.wire 64 63) * a (.virt 12702) := by
  have c52413 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52414 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52415 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_842_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_9
  simp only [← c52413, ← c52414, ← c52415] at e_842_9
  have hr := e_842_9
  linear_combination hr

theorem publicBatchWrapper86_f13097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 43) = a (.wire 64 63) * a (.virt 12703) := by
  have c52416 := (publicBatchWrapper86_copies1638 a h).1
  have c52417 := (publicBatchWrapper86_copies1638 a h).2.1
  have c52418 := (publicBatchWrapper86_copies1638 a h).2.2.1
  have e_842_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_10
  simp only [← c52416, ← c52417, ← c52418] at e_842_10
  have hr := e_842_10
  linear_combination hr

theorem publicBatchWrapper86_f13098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 47) = a (.wire 64 63) * a (.virt 12704) := by
  have c52419 := (publicBatchWrapper86_copies1638 a h).2.2.2.1
  have c52420 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.1
  have c52421 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.1
  have e_842_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_11
  simp only [← c52419, ← c52420, ← c52421] at e_842_11
  have hr := e_842_11
  linear_combination hr

theorem publicBatchWrapper86_f13099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 51) = a (.wire 64 63) * a (.virt 12705) := by
  have c52422 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.1
  have c52423 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.1
  have c52424 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.1
  have e_842_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_12
  simp only [← c52422, ← c52423, ← c52424] at e_842_12
  have hr := e_842_12
  linear_combination hr

theorem publicBatchWrapper86_f13100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 55) = a (.wire 64 63) * a (.virt 12706) := by
  have c52425 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.1
  have c52426 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52427 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_13
  simp only [← c52425, ← c52426, ← c52427] at e_842_13
  have hr := e_842_13
  linear_combination hr

theorem publicBatchWrapper86_f13101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 59) = a (.wire 64 63) * a (.virt 12707) := by
  have c52428 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52429 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52430 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_14
  simp only [← c52428, ← c52429, ← c52430] at e_842_14
  have hr := e_842_14
  linear_combination hr

theorem publicBatchWrapper86_f13102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 63) = a (.wire 64 63) * a (.virt 12708) := by
  have c52431 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52432 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52433 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_15
  simp only [← c52431, ← c52432, ← c52433] at e_842_15
  have hr := e_842_15
  linear_combination hr

theorem publicBatchWrapper86_f13103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 67) = a (.wire 64 63) * a (.virt 12709) := by
  have c52434 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52435 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52436 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_16
  simp only [← c52434, ← c52435, ← c52436] at e_842_16
  have hr := e_842_16
  linear_combination hr

theorem publicBatchWrapper86_f13104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 71) = a (.wire 64 63) * a (.virt 12710) := by
  have c52437 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52438 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52439 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_17
  simp only [← c52437, ← c52438, ← c52439] at e_842_17
  have hr := e_842_17
  linear_combination hr

theorem publicBatchWrapper86_f13105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 75) = a (.wire 64 63) * a (.virt 12711) := by
  have c52440 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52441 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52442 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_18
  simp only [← c52440, ← c52441, ← c52442] at e_842_18
  have hr := e_842_18
  linear_combination hr

theorem publicBatchWrapper86_f13106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 79) = a (.wire 64 63) * a (.virt 12712) := by
  have c52443 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52444 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52445 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_19
  simp only [← c52443, ← c52444, ← c52445] at e_842_19
  have hr := e_842_19
  linear_combination hr

theorem publicBatchWrapper86_f13107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 3) = a (.wire 64 63) * a (.virt 12713) := by
  have c52446 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52447 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52448 := (publicBatchWrapper86_copies1639 a h).1
  have e_843_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_0
  simp only [← c52446, ← c52447, ← c52448] at e_843_0
  have hr := e_843_0
  linear_combination hr

theorem publicBatchWrapper86_f13108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 7) = a (.wire 64 63) * a (.virt 12714) := by
  have c52449 := (publicBatchWrapper86_copies1639 a h).2.1
  have c52450 := (publicBatchWrapper86_copies1639 a h).2.2.1
  have c52451 := (publicBatchWrapper86_copies1639 a h).2.2.2.1
  have e_843_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_1
  simp only [← c52449, ← c52450, ← c52451] at e_843_1
  have hr := e_843_1
  linear_combination hr

theorem publicBatchWrapper86_f13109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 11) = a (.wire 64 63) * a (.virt 12715) := by
  have c52452 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.1
  have c52453 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.1
  have c52454 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.1
  have e_843_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_2
  simp only [← c52452, ← c52453, ← c52454] at e_843_2
  have hr := e_843_2
  linear_combination hr

theorem publicBatchWrapper86_f13110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 15) = a (.wire 64 63) * a (.virt 12716) := by
  have c52455 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.1
  have c52456 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.1
  have c52457 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.1
  have e_843_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_3
  simp only [← c52455, ← c52456, ← c52457] at e_843_3
  have hr := e_843_3
  linear_combination hr

theorem publicBatchWrapper86_f13111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 19) = a (.wire 64 63) * a (.virt 12717) := by
  have c52458 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52459 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52460 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_4
  simp only [← c52458, ← c52459, ← c52460] at e_843_4
  have hr := e_843_4
  linear_combination hr

theorem publicBatchWrapper86_f13112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 23) = a (.wire 64 63) * a (.virt 12718) := by
  have c52461 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52462 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52463 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_5
  simp only [← c52461, ← c52462, ← c52463] at e_843_5
  have hr := e_843_5
  linear_combination hr

theorem publicBatchWrapper86_f13113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 27) = a (.wire 64 63) * a (.virt 12719) := by
  have c52464 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52465 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52466 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_6
  simp only [← c52464, ← c52465, ← c52466] at e_843_6
  have hr := e_843_6
  linear_combination hr

theorem publicBatchWrapper86_f13114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 31) = a (.wire 64 63) * a (.virt 12720) := by
  have c52467 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52468 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52469 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_7
  simp only [← c52467, ← c52468, ← c52469] at e_843_7
  have hr := e_843_7
  linear_combination hr

theorem publicBatchWrapper86_f13115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 35) = a (.wire 64 63) * a (.virt 12721) := by
  have c52470 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52471 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52472 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_8
  simp only [← c52470, ← c52471, ← c52472] at e_843_8
  have hr := e_843_8
  linear_combination hr

theorem publicBatchWrapper86_f13116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 39) = a (.wire 64 63) * a (.virt 12722) := by
  have c52473 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52474 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52475 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_9
  simp only [← c52473, ← c52474, ← c52475] at e_843_9
  have hr := e_843_9
  linear_combination hr

theorem publicBatchWrapper86_f13117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 43) = a (.wire 64 63) * a (.virt 12723) := by
  have c52476 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52477 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52478 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_10
  simp only [← c52476, ← c52477, ← c52478] at e_843_10
  have hr := e_843_10
  linear_combination hr

theorem publicBatchWrapper86_f13118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 47) = a (.wire 64 63) * a (.virt 12724) := by
  have c52479 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52480 := (publicBatchWrapper86_copies1640 a h).1
  have c52481 := (publicBatchWrapper86_copies1640 a h).2.1
  have e_843_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_11
  simp only [← c52479, ← c52480, ← c52481] at e_843_11
  have hr := e_843_11
  linear_combination hr

theorem publicBatchWrapper86_f13119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 51) = a (.wire 64 63) * a (.virt 12725) := by
  have c52482 := (publicBatchWrapper86_copies1640 a h).2.2.1
  have c52483 := (publicBatchWrapper86_copies1640 a h).2.2.2.1
  have c52484 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.1
  have e_843_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_12
  simp only [← c52482, ← c52483, ← c52484] at e_843_12
  have hr := e_843_12
  linear_combination hr

theorem publicBatchWrapper86_f13120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 55) = a (.wire 64 63) * a (.virt 12726) := by
  have c52485 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.1
  have c52486 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.1
  have c52487 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.1
  have e_843_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_13
  simp only [← c52485, ← c52486, ← c52487] at e_843_13
  have hr := e_843_13
  linear_combination hr

theorem publicBatchWrapper86_f13121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 59) = a (.wire 64 63) * a (.virt 12727) := by
  have c52488 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.1
  have c52489 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.1
  have c52490 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_843_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_14
  simp only [← c52488, ← c52489, ← c52490] at e_843_14
  have hr := e_843_14
  linear_combination hr

theorem publicBatchWrapper86_f13122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 63) = a (.wire 64 63) * a (.virt 12728) := by
  have c52491 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52492 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52493 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_15
  simp only [← c52491, ← c52492, ← c52493] at e_843_15
  have hr := e_843_15
  linear_combination hr

theorem publicBatchWrapper86_f13123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 67) = a (.wire 64 63) * a (.virt 12729) := by
  have c52494 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52495 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52496 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_16
  simp only [← c52494, ← c52495, ← c52496] at e_843_16
  have hr := e_843_16
  linear_combination hr

theorem publicBatchWrapper86_f13124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 71) = a (.wire 64 63) * a (.virt 12730) := by
  have c52497 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52498 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52499 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_17
  simp only [← c52497, ← c52498, ← c52499] at e_843_17
  have hr := e_843_17
  linear_combination hr

theorem publicBatchWrapper86_f13125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 75) = a (.wire 64 63) * a (.virt 12731) := by
  have c52500 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52501 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52502 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_18
  simp only [← c52500, ← c52501, ← c52502] at e_843_18
  have hr := e_843_18
  linear_combination hr

theorem publicBatchWrapper86_f13126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 79) = a (.wire 64 63) * a (.virt 12732) := by
  have c52503 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52504 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52505 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_19
  simp only [← c52503, ← c52504, ← c52505] at e_843_19
  have hr := e_843_19
  linear_combination hr

theorem publicBatchWrapper86_f13127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 3) = a (.wire 64 63) * a (.virt 12733) := by
  have c52506 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52507 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52508 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_0
  simp only [← c52506, ← c52507, ← c52508] at e_844_0
  have hr := e_844_0
  linear_combination hr

theorem publicBatchWrapper86_f13128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 7) = a (.wire 64 63) * a (.virt 12734) := by
  have c52509 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52510 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52511 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_844_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_1
  simp only [← c52509, ← c52510, ← c52511] at e_844_1
  have hr := e_844_1
  linear_combination hr

theorem publicBatchWrapper86_f13129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 11) = a (.wire 64 63) * a (.virt 12735) := by
  have c52512 := (publicBatchWrapper86_copies1641 a h).1
  have c52513 := (publicBatchWrapper86_copies1641 a h).2.1
  have c52514 := (publicBatchWrapper86_copies1641 a h).2.2.1
  have e_844_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_2
  simp only [← c52512, ← c52513, ← c52514] at e_844_2
  have hr := e_844_2
  linear_combination hr

theorem publicBatchWrapper86_f13130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 15) = a (.wire 64 63) * a (.virt 12736) := by
  have c52515 := (publicBatchWrapper86_copies1641 a h).2.2.2.1
  have c52516 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.1
  have c52517 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.1
  have e_844_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_3
  simp only [← c52515, ← c52516, ← c52517] at e_844_3
  have hr := e_844_3
  linear_combination hr

theorem publicBatchWrapper86_f13131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 19) = a (.wire 64 63) * a (.virt 12737) := by
  have c52518 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.1
  have c52519 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.1
  have c52520 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.1
  have e_844_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_4
  simp only [← c52518, ← c52519, ← c52520] at e_844_4
  have hr := e_844_4
  linear_combination hr

theorem publicBatchWrapper86_f13132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 23) = a (.wire 64 63) * a (.virt 12738) := by
  have c52521 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.1
  have c52522 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52523 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_5
  simp only [← c52521, ← c52522, ← c52523] at e_844_5
  have hr := e_844_5
  linear_combination hr

theorem publicBatchWrapper86_f13133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 27) = a (.wire 64 63) * a (.virt 12739) := by
  have c52524 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52525 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52526 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_6
  simp only [← c52524, ← c52525, ← c52526] at e_844_6
  have hr := e_844_6
  linear_combination hr

theorem publicBatchWrapper86_f13134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 31) = a (.wire 64 63) * a (.virt 12740) := by
  have c52527 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52528 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52529 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_7
  simp only [← c52527, ← c52528, ← c52529] at e_844_7
  have hr := e_844_7
  linear_combination hr

theorem publicBatchWrapper86_f13135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 35) = a (.wire 64 63) * a (.virt 12741) := by
  have c52530 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52531 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52532 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_8
  simp only [← c52530, ← c52531, ← c52532] at e_844_8
  have hr := e_844_8
  linear_combination hr

theorem publicBatchWrapper86_f13136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 39) = a (.wire 64 63) * a (.virt 12742) := by
  have c52533 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52534 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52535 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_9
  simp only [← c52533, ← c52534, ← c52535] at e_844_9
  have hr := e_844_9
  linear_combination hr

theorem publicBatchWrapper86_f13137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 43) = a (.wire 64 63) * a (.virt 12743) := by
  have c52536 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52537 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52538 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_10
  simp only [← c52536, ← c52537, ← c52538] at e_844_10
  have hr := e_844_10
  linear_combination hr

theorem publicBatchWrapper86_f13138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 47) = a (.wire 64 63) * a (.virt 12744) := by
  have c52539 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52540 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52541 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_11
  simp only [← c52539, ← c52540, ← c52541] at e_844_11
  have hr := e_844_11
  linear_combination hr

theorem publicBatchWrapper86_f13139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 51) = a (.wire 64 63) * a (.virt 12745) := by
  have c52542 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52543 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52544 := (publicBatchWrapper86_copies1642 a h).1
  have e_844_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_12
  simp only [← c52542, ← c52543, ← c52544] at e_844_12
  have hr := e_844_12
  linear_combination hr

theorem publicBatchWrapper86_f13140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 55) = a (.wire 64 63) * a (.virt 12746) := by
  have c52545 := (publicBatchWrapper86_copies1642 a h).2.1
  have c52546 := (publicBatchWrapper86_copies1642 a h).2.2.1
  have c52547 := (publicBatchWrapper86_copies1642 a h).2.2.2.1
  have e_844_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_13
  simp only [← c52545, ← c52546, ← c52547] at e_844_13
  have hr := e_844_13
  linear_combination hr

theorem publicBatchWrapper86_f13141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 59) = a (.wire 64 63) * a (.virt 12747) := by
  have c52548 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.1
  have c52549 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.1
  have c52550 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.1
  have e_844_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_14
  simp only [← c52548, ← c52549, ← c52550] at e_844_14
  have hr := e_844_14
  linear_combination hr

theorem publicBatchWrapper86_f13142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 63) = a (.wire 64 63) * a (.virt 12748) := by
  have c52551 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.1
  have c52552 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.1
  have c52553 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.1
  have e_844_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_15
  simp only [← c52551, ← c52552, ← c52553] at e_844_15
  have hr := e_844_15
  linear_combination hr

theorem publicBatchWrapper86_f13143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 67) = a (.wire 64 63) * a (.virt 12749) := by
  have c52554 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52555 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52556 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_16
  simp only [← c52554, ← c52555, ← c52556] at e_844_16
  have hr := e_844_16
  linear_combination hr

theorem publicBatchWrapper86_f13144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 71) = a (.wire 64 63) * a (.virt 12750) := by
  have c52557 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52558 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52559 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_17
  simp only [← c52557, ← c52558, ← c52559] at e_844_17
  have hr := e_844_17
  linear_combination hr

theorem publicBatchWrapper86_f13145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 75) = a (.wire 64 63) * a (.virt 12751) := by
  have c52560 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52561 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52562 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_18
  simp only [← c52560, ← c52561, ← c52562] at e_844_18
  have hr := e_844_18
  linear_combination hr

theorem publicBatchWrapper86_f13146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 79) = a (.wire 64 63) * a (.virt 12752) := by
  have c52563 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52564 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52565 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_19
  simp only [← c52563, ← c52564, ← c52565] at e_844_19
  have hr := e_844_19
  linear_combination hr

theorem publicBatchWrapper86_f13147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 3) = a (.wire 64 63) * a (.virt 12753) := by
  have c52566 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52567 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52568 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_0
  simp only [← c52566, ← c52567, ← c52568] at e_845_0
  have hr := e_845_0
  linear_combination hr

theorem publicBatchWrapper86_f13148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 7) = a (.wire 64 63) * a (.virt 12754) := by
  have c52569 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52570 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52571 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_1
  simp only [← c52569, ← c52570, ← c52571] at e_845_1
  have hr := e_845_1
  linear_combination hr

theorem publicBatchWrapper86_f13149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 11) = a (.wire 64 63) * a (.virt 12755) := by
  have c52572 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52573 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52574 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_2
  simp only [← c52572, ← c52573, ← c52574] at e_845_2
  have hr := e_845_2
  linear_combination hr

theorem publicBatchWrapper86_f13150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 15) = a (.wire 64 63) * a (.virt 12756) := by
  have c52575 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52576 := (publicBatchWrapper86_copies1643 a h).1
  have c52577 := (publicBatchWrapper86_copies1643 a h).2.1
  have e_845_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_3
  simp only [← c52575, ← c52576, ← c52577] at e_845_3
  have hr := e_845_3
  linear_combination hr

theorem publicBatchWrapper86_f13151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 19) = a (.wire 64 63) * a (.virt 12757) := by
  have c52578 := (publicBatchWrapper86_copies1643 a h).2.2.1
  have c52579 := (publicBatchWrapper86_copies1643 a h).2.2.2.1
  have c52580 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.1
  have e_845_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_4
  simp only [← c52578, ← c52579, ← c52580] at e_845_4
  have hr := e_845_4
  linear_combination hr

theorem publicBatchWrapper86_f13152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 23) = a (.wire 64 63) * a (.virt 12758) := by
  have c52581 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.1
  have c52582 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.1
  have c52583 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.1
  have e_845_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_5
  simp only [← c52581, ← c52582, ← c52583] at e_845_5
  have hr := e_845_5
  linear_combination hr

theorem publicBatchWrapper86_f13153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 27) = a (.wire 64 63) * a (.virt 12759) := by
  have c52584 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.1
  have c52585 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.1
  have c52586 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_845_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_6
  simp only [← c52584, ← c52585, ← c52586] at e_845_6
  have hr := e_845_6
  linear_combination hr

theorem publicBatchWrapper86_f13154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 31) = a (.wire 64 63) * a (.virt 12760) := by
  have c52587 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52588 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52589 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_7
  simp only [← c52587, ← c52588, ← c52589] at e_845_7
  have hr := e_845_7
  linear_combination hr

theorem publicBatchWrapper86_f13155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 35) = a (.wire 64 63) * a (.virt 12761) := by
  have c52590 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52591 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52592 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_8
  simp only [← c52590, ← c52591, ← c52592] at e_845_8
  have hr := e_845_8
  linear_combination hr

theorem publicBatchWrapper86_f13156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 39) = a (.wire 64 63) * a (.virt 12762) := by
  have c52593 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52594 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52595 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_9
  simp only [← c52593, ← c52594, ← c52595] at e_845_9
  have hr := e_845_9
  linear_combination hr

theorem publicBatchWrapper86_f13157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 43) = a (.wire 64 63) * a (.virt 12763) := by
  have c52596 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52597 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52598 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_10
  simp only [← c52596, ← c52597, ← c52598] at e_845_10
  have hr := e_845_10
  linear_combination hr

theorem publicBatchWrapper86_f13158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 47) = a (.wire 64 63) * a (.virt 12764) := by
  have c52599 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52600 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52601 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_11
  simp only [← c52599, ← c52600, ← c52601] at e_845_11
  have hr := e_845_11
  linear_combination hr

theorem publicBatchWrapper86_f13159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 51) = a (.wire 64 63) * a (.virt 12765) := by
  have c52602 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52603 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52604 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_12
  simp only [← c52602, ← c52603, ← c52604] at e_845_12
  have hr := e_845_12
  linear_combination hr

theorem publicBatchWrapper86_f13160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 55) = a (.wire 64 63) * a (.virt 12766) := by
  have c52605 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52606 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52607 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_845_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_13
  simp only [← c52605, ← c52606, ← c52607] at e_845_13
  have hr := e_845_13
  linear_combination hr

theorem publicBatchWrapper86_f13161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 59) = a (.wire 64 63) * a (.virt 12767) := by
  have c52608 := (publicBatchWrapper86_copies1644 a h).1
  have c52609 := (publicBatchWrapper86_copies1644 a h).2.1
  have c52610 := (publicBatchWrapper86_copies1644 a h).2.2.1
  have e_845_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_14
  simp only [← c52608, ← c52609, ← c52610] at e_845_14
  have hr := e_845_14
  linear_combination hr

theorem publicBatchWrapper86_f13162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 63) = a (.wire 64 63) * a (.virt 12768) := by
  have c52611 := (publicBatchWrapper86_copies1644 a h).2.2.2.1
  have c52612 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.1
  have c52613 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.1
  have e_845_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_15
  simp only [← c52611, ← c52612, ← c52613] at e_845_15
  have hr := e_845_15
  linear_combination hr

theorem publicBatchWrapper86_f13163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 67) = a (.wire 64 63) * a (.virt 12769) := by
  have c52614 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.1
  have c52615 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.1
  have c52616 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.1
  have e_845_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_16
  simp only [← c52614, ← c52615, ← c52616] at e_845_16
  have hr := e_845_16
  linear_combination hr

theorem publicBatchWrapper86_f13164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 71) = a (.wire 67 19) * a (.virt 12810) := by
  have c52617 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.1
  have c52618 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52619 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_17
  simp only [← c52617, ← c52618, ← c52619] at e_845_17
  have hr := e_845_17
  linear_combination hr

theorem publicBatchWrapper86_f13165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 75) = a (.wire 67 19) * a (.virt 12811) := by
  have c52620 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52621 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52622 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_18
  simp only [← c52620, ← c52621, ← c52622] at e_845_18
  have hr := e_845_18
  linear_combination hr

theorem publicBatchWrapper86_f13166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 79) = a (.wire 67 19) * a (.virt 12812) := by
  have c52623 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52624 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52625 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_19
  simp only [← c52623, ← c52624, ← c52625] at e_845_19
  have hr := e_845_19
  linear_combination hr

theorem publicBatchWrapper86_f13167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 3) = a (.wire 67 19) * a (.virt 12813) := by
  have c52626 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52627 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52628 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_0
  simp only [← c52626, ← c52627, ← c52628] at e_846_0
  have hr := e_846_0
  linear_combination hr

theorem publicBatchWrapper86_f13168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 7) = a (.wire 67 19) * a (.virt 12814) := by
  have c52629 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52630 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52631 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_1
  simp only [← c52629, ← c52630, ← c52631] at e_846_1
  have hr := e_846_1
  linear_combination hr

theorem publicBatchWrapper86_f13169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 11) = a (.wire 67 19) * a (.virt 12815) := by
  have c52632 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52633 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52634 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_2
  simp only [← c52632, ← c52633, ← c52634] at e_846_2
  have hr := e_846_2
  linear_combination hr

theorem publicBatchWrapper86_f13170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 15) = a (.wire 67 19) * a (.virt 12816) := by
  have c52635 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52636 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52637 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_3
  simp only [← c52635, ← c52636, ← c52637] at e_846_3
  have hr := e_846_3
  linear_combination hr

theorem publicBatchWrapper86_f13171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 19) = a (.wire 67 19) * a (.virt 12817) := by
  have c52638 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52639 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52640 := (publicBatchWrapper86_copies1645 a h).1
  have e_846_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_4
  simp only [← c52638, ← c52639, ← c52640] at e_846_4
  have hr := e_846_4
  linear_combination hr

theorem publicBatchWrapper86_f13172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 23) = a (.wire 67 19) * a (.virt 12818) := by
  have c52641 := (publicBatchWrapper86_copies1645 a h).2.1
  have c52642 := (publicBatchWrapper86_copies1645 a h).2.2.1
  have c52643 := (publicBatchWrapper86_copies1645 a h).2.2.2.1
  have e_846_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_5
  simp only [← c52641, ← c52642, ← c52643] at e_846_5
  have hr := e_846_5
  linear_combination hr

theorem publicBatchWrapper86_f13173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 27) = a (.wire 67 19) * a (.virt 12819) := by
  have c52644 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.1
  have c52645 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.1
  have c52646 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.1
  have e_846_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_6
  simp only [← c52644, ← c52645, ← c52646] at e_846_6
  have hr := e_846_6
  linear_combination hr

theorem publicBatchWrapper86_f13174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 31) = a (.wire 67 19) * a (.virt 12820) := by
  have c52647 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.1
  have c52648 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.1
  have c52649 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.1
  have e_846_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_7
  simp only [← c52647, ← c52648, ← c52649] at e_846_7
  have hr := e_846_7
  linear_combination hr

theorem publicBatchWrapper86_f13175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 35) = a (.wire 67 19) * a (.virt 12821) := by
  have c52650 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52651 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52652 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_8
  simp only [← c52650, ← c52651, ← c52652] at e_846_8
  have hr := e_846_8
  linear_combination hr

theorem publicBatchWrapper86_f13176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 39) = a (.wire 67 19) * a (.virt 12822) := by
  have c52653 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52654 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52655 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_9
  simp only [← c52653, ← c52654, ← c52655] at e_846_9
  have hr := e_846_9
  linear_combination hr

theorem publicBatchWrapper86_f13177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 43) = a (.wire 67 19) * a (.virt 12823) := by
  have c52656 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52657 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52658 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_10
  simp only [← c52656, ← c52657, ← c52658] at e_846_10
  have hr := e_846_10
  linear_combination hr

theorem publicBatchWrapper86_f13178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 47) = a (.wire 67 19) * a (.virt 12824) := by
  have c52659 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52660 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52661 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_11
  simp only [← c52659, ← c52660, ← c52661] at e_846_11
  have hr := e_846_11
  linear_combination hr

theorem publicBatchWrapper86_f13179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 51) = a (.wire 67 19) * a (.virt 12825) := by
  have c52662 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52663 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52664 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_12
  simp only [← c52662, ← c52663, ← c52664] at e_846_12
  have hr := e_846_12
  linear_combination hr

theorem publicBatchWrapper86_f13180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 55) = a (.wire 67 19) * a (.virt 12826) := by
  have c52665 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52666 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52667 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_13
  simp only [← c52665, ← c52666, ← c52667] at e_846_13
  have hr := e_846_13
  linear_combination hr

theorem publicBatchWrapper86_f13181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 59) = a (.wire 67 19) * a (.virt 12827) := by
  have c52668 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52669 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52670 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_14
  simp only [← c52668, ← c52669, ← c52670] at e_846_14
  have hr := e_846_14
  linear_combination hr

theorem publicBatchWrapper86_f13182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 63) = a (.wire 67 19) * a (.virt 12828) := by
  have c52671 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52672 := (publicBatchWrapper86_copies1646 a h).1
  have c52673 := (publicBatchWrapper86_copies1646 a h).2.1
  have e_846_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_15
  simp only [← c52671, ← c52672, ← c52673] at e_846_15
  have hr := e_846_15
  linear_combination hr

theorem publicBatchWrapper86_f13183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 67) = a (.wire 67 19) * a (.virt 12829) := by
  have c52674 := (publicBatchWrapper86_copies1646 a h).2.2.1
  have c52675 := (publicBatchWrapper86_copies1646 a h).2.2.2.1
  have c52676 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.1
  have e_846_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_16
  simp only [← c52674, ← c52675, ← c52676] at e_846_16
  have hr := e_846_16
  linear_combination hr

theorem publicBatchWrapper86_f13184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 71) = a (.wire 67 19) * a (.virt 12830) := by
  have c52677 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.1
  have c52678 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.1
  have c52679 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.1
  have e_846_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_17
  simp only [← c52677, ← c52678, ← c52679] at e_846_17
  have hr := e_846_17
  linear_combination hr

theorem publicBatchWrapper86_f13185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 75) = a (.wire 67 19) * a (.virt 12831) := by
  have c52680 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.1
  have c52681 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.1
  have c52682 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_846_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_18
  simp only [← c52680, ← c52681, ← c52682] at e_846_18
  have hr := e_846_18
  linear_combination hr

theorem publicBatchWrapper86_f13186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 79) = a (.wire 67 19) * a (.virt 12832) := by
  have c52683 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52684 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52685 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_19
  simp only [← c52683, ← c52684, ← c52685] at e_846_19
  have hr := e_846_19
  linear_combination hr

theorem publicBatchWrapper86_f13187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 3) = a (.wire 67 19) * a (.virt 12833) := by
  have c52686 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52687 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52688 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_0
  simp only [← c52686, ← c52687, ← c52688] at e_847_0
  have hr := e_847_0
  linear_combination hr

theorem publicBatchWrapper86_f13188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 7) = a (.wire 67 19) * a (.virt 12834) := by
  have c52689 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52690 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52691 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_1
  simp only [← c52689, ← c52690, ← c52691] at e_847_1
  have hr := e_847_1
  linear_combination hr

theorem publicBatchWrapper86_f13189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 11) = a (.wire 67 19) * a (.virt 12835) := by
  have c52692 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52693 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52694 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_2
  simp only [← c52692, ← c52693, ← c52694] at e_847_2
  have hr := e_847_2
  linear_combination hr

theorem publicBatchWrapper86_f13190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 15) = a (.wire 67 19) * a (.virt 12836) := by
  have c52695 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52696 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52697 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_3
  simp only [← c52695, ← c52696, ← c52697] at e_847_3
  have hr := e_847_3
  linear_combination hr

theorem publicBatchWrapper86_f13191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 19) = a (.wire 67 19) * a (.virt 12837) := by
  have c52698 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52699 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52700 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_4
  simp only [← c52698, ← c52699, ← c52700] at e_847_4
  have hr := e_847_4
  linear_combination hr

theorem publicBatchWrapper86_f13192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 23) = a (.wire 67 19) * a (.virt 12838) := by
  have c52701 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52702 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52703 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_847_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_5
  simp only [← c52701, ← c52702, ← c52703] at e_847_5
  have hr := e_847_5
  linear_combination hr

theorem publicBatchWrapper86_f13193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 27) = a (.wire 67 19) * a (.virt 12839) := by
  have c52704 := (publicBatchWrapper86_copies1647 a h).1
  have c52705 := (publicBatchWrapper86_copies1647 a h).2.1
  have c52706 := (publicBatchWrapper86_copies1647 a h).2.2.1
  have e_847_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_6
  simp only [← c52704, ← c52705, ← c52706] at e_847_6
  have hr := e_847_6
  linear_combination hr

theorem publicBatchWrapper86_f13194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 31) = a (.wire 67 19) * a (.virt 12840) := by
  have c52707 := (publicBatchWrapper86_copies1647 a h).2.2.2.1
  have c52708 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.1
  have c52709 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.1
  have e_847_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_7
  simp only [← c52707, ← c52708, ← c52709] at e_847_7
  have hr := e_847_7
  linear_combination hr

theorem publicBatchWrapper86_f13195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 35) = a (.wire 67 19) * a (.virt 12841) := by
  have c52710 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.1
  have c52711 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.1
  have c52712 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.1
  have e_847_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_8
  simp only [← c52710, ← c52711, ← c52712] at e_847_8
  have hr := e_847_8
  linear_combination hr

theorem publicBatchWrapper86_f13196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 39) = a (.wire 67 19) * a (.virt 12842) := by
  have c52713 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.1
  have c52714 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52715 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_9
  simp only [← c52713, ← c52714, ← c52715] at e_847_9
  have hr := e_847_9
  linear_combination hr

theorem publicBatchWrapper86_f13197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 43) = a (.wire 67 19) * a (.virt 12843) := by
  have c52716 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52717 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52718 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_10
  simp only [← c52716, ← c52717, ← c52718] at e_847_10
  have hr := e_847_10
  linear_combination hr

theorem publicBatchWrapper86_f13198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 47) = a (.wire 67 19) * a (.virt 12844) := by
  have c52719 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52720 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52721 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_11
  simp only [← c52719, ← c52720, ← c52721] at e_847_11
  have hr := e_847_11
  linear_combination hr

theorem publicBatchWrapper86_f13199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 51) = a (.wire 67 19) * a (.virt 12845) := by
  have c52722 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52723 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52724 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_12
  simp only [← c52722, ← c52723, ← c52724] at e_847_12
  have hr := e_847_12
  linear_combination hr

theorem publicBatchWrapper86_f13200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 55) = a (.wire 67 19) * a (.virt 12846) := by
  have c52725 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52726 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52727 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_13
  simp only [← c52725, ← c52726, ← c52727] at e_847_13
  have hr := e_847_13
  linear_combination hr

theorem publicBatchWrapper86_f13201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 59) = a (.wire 67 19) * a (.virt 12847) := by
  have c52728 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52729 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52730 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_14
  simp only [← c52728, ← c52729, ← c52730] at e_847_14
  have hr := e_847_14
  linear_combination hr

theorem publicBatchWrapper86_f13202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 63) = a (.wire 67 19) * a (.virt 12848) := by
  have c52731 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52732 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52733 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_15
  simp only [← c52731, ← c52732, ← c52733] at e_847_15
  have hr := e_847_15
  linear_combination hr

theorem publicBatchWrapper86_f13203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 67) = a (.wire 67 19) * a (.virt 12849) := by
  have c52734 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52735 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52736 := (publicBatchWrapper86_copies1648 a h).1
  have e_847_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_16
  simp only [← c52734, ← c52735, ← c52736] at e_847_16
  have hr := e_847_16
  linear_combination hr

theorem publicBatchWrapper86_f13204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 71) = a (.wire 67 19) * a (.virt 12850) := by
  have c52737 := (publicBatchWrapper86_copies1648 a h).2.1
  have c52738 := (publicBatchWrapper86_copies1648 a h).2.2.1
  have c52739 := (publicBatchWrapper86_copies1648 a h).2.2.2.1
  have e_847_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_17
  simp only [← c52737, ← c52738, ← c52739] at e_847_17
  have hr := e_847_17
  linear_combination hr

theorem publicBatchWrapper86_f13205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 75) = a (.wire 67 19) * a (.virt 12851) := by
  have c52740 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.1
  have c52741 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.1
  have c52742 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.1
  have e_847_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_18
  simp only [← c52740, ← c52741, ← c52742] at e_847_18
  have hr := e_847_18
  linear_combination hr

theorem publicBatchWrapper86_f13206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 79) = a (.wire 67 19) * a (.virt 12852) := by
  have c52743 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.1
  have c52744 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.1
  have c52745 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.1
  have e_847_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_19
  simp only [← c52743, ← c52744, ← c52745] at e_847_19
  have hr := e_847_19
  linear_combination hr

theorem publicBatchWrapper86_f13207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 3) = a (.wire 67 19) * a (.virt 12853) := by
  have c52746 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52747 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52748 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_0
  simp only [← c52746, ← c52747, ← c52748] at e_848_0
  have hr := e_848_0
  linear_combination hr

theorem publicBatchWrapper86_f13208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 7) = a (.wire 67 19) * a (.virt 12854) := by
  have c52749 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52750 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52751 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_1
  simp only [← c52749, ← c52750, ← c52751] at e_848_1
  have hr := e_848_1
  linear_combination hr

theorem publicBatchWrapper86_f13209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 11) = a (.wire 67 19) * a (.virt 12855) := by
  have c52752 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52753 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52754 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_2
  simp only [← c52752, ← c52753, ← c52754] at e_848_2
  have hr := e_848_2
  linear_combination hr

theorem publicBatchWrapper86_f13210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 15) = a (.wire 67 19) * a (.virt 12856) := by
  have c52755 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52756 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52757 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_3
  simp only [← c52755, ← c52756, ← c52757] at e_848_3
  have hr := e_848_3
  linear_combination hr

theorem publicBatchWrapper86_f13211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 19) = a (.wire 67 19) * a (.virt 12857) := by
  have c52758 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52759 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52760 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_4
  simp only [← c52758, ← c52759, ← c52760] at e_848_4
  have hr := e_848_4
  linear_combination hr

theorem publicBatchWrapper86_f13212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 23) = a (.wire 67 19) * a (.virt 12858) := by
  have c52761 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52762 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52763 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_5
  simp only [← c52761, ← c52762, ← c52763] at e_848_5
  have hr := e_848_5
  linear_combination hr

theorem publicBatchWrapper86_f13213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 27) = a (.wire 67 19) * a (.virt 12859) := by
  have c52764 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52765 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52766 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_6
  simp only [← c52764, ← c52765, ← c52766] at e_848_6
  have hr := e_848_6
  linear_combination hr

theorem publicBatchWrapper86_f13214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 31) = a (.wire 67 19) * a (.virt 12860) := by
  have c52767 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52768 := (publicBatchWrapper86_copies1649 a h).1
  have c52769 := (publicBatchWrapper86_copies1649 a h).2.1
  have e_848_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_7
  simp only [← c52767, ← c52768, ← c52769] at e_848_7
  have hr := e_848_7
  linear_combination hr

theorem publicBatchWrapper86_f13215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 35) = a (.wire 67 19) * a (.virt 12861) := by
  have c52770 := (publicBatchWrapper86_copies1649 a h).2.2.1
  have c52771 := (publicBatchWrapper86_copies1649 a h).2.2.2.1
  have c52772 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.1
  have e_848_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_8
  simp only [← c52770, ← c52771, ← c52772] at e_848_8
  have hr := e_848_8
  linear_combination hr

theorem publicBatchWrapper86_f13216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 39) = a (.wire 67 19) * a (.virt 12862) := by
  have c52773 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.1
  have c52774 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.1
  have c52775 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.1
  have e_848_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_9
  simp only [← c52773, ← c52774, ← c52775] at e_848_9
  have hr := e_848_9
  linear_combination hr

theorem publicBatchWrapper86_f13217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 43) = a (.wire 67 19) * a (.virt 12863) := by
  have c52776 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.1
  have c52777 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.1
  have c52778 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_848_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_10
  simp only [← c52776, ← c52777, ← c52778] at e_848_10
  have hr := e_848_10
  linear_combination hr

theorem publicBatchWrapper86_f13218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 47) = a (.wire 67 19) * a (.virt 12864) := by
  have c52779 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52780 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52781 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_11
  simp only [← c52779, ← c52780, ← c52781] at e_848_11
  have hr := e_848_11
  linear_combination hr

theorem publicBatchWrapper86_f13219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 51) = a (.wire 67 19) * a (.virt 12865) := by
  have c52782 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52783 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52784 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_12
  simp only [← c52782, ← c52783, ← c52784] at e_848_12
  have hr := e_848_12
  linear_combination hr

theorem publicBatchWrapper86_f13220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 55) = a (.wire 67 19) * a (.virt 12866) := by
  have c52785 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52786 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52787 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_13
  simp only [← c52785, ← c52786, ← c52787] at e_848_13
  have hr := e_848_13
  linear_combination hr

theorem publicBatchWrapper86_f13221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 59) = a (.wire 67 19) * a (.virt 12867) := by
  have c52788 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52789 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52790 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_14
  simp only [← c52788, ← c52789, ← c52790] at e_848_14
  have hr := e_848_14
  linear_combination hr

theorem publicBatchWrapper86_f13222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 63) = a (.wire 67 19) * a (.virt 12868) := by
  have c52791 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52792 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52793 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_15
  simp only [← c52791, ← c52792, ← c52793] at e_848_15
  have hr := e_848_15
  linear_combination hr

theorem publicBatchWrapper86_f13223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 67) = a (.wire 67 19) * a (.virt 12869) := by
  have c52794 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52795 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52796 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_16
  simp only [← c52794, ← c52795, ← c52796] at e_848_16
  have hr := e_848_16
  linear_combination hr

theorem publicBatchWrapper86_f13224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 71) = a (.wire 67 19) * a (.virt 12870) := by
  have c52797 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52798 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52799 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_848_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_17
  simp only [← c52797, ← c52798, ← c52799] at e_848_17
  have hr := e_848_17
  linear_combination hr

theorem publicBatchWrapper86_f13225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 75) = a (.wire 67 19) * a (.virt 12871) := by
  have c52800 := (publicBatchWrapper86_copies1650 a h).1
  have c52801 := (publicBatchWrapper86_copies1650 a h).2.1
  have c52802 := (publicBatchWrapper86_copies1650 a h).2.2.1
  have e_848_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_18
  simp only [← c52800, ← c52801, ← c52802] at e_848_18
  have hr := e_848_18
  linear_combination hr

theorem publicBatchWrapper86_f13226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 79) = a (.wire 67 19) * a (.virt 12872) := by
  have c52803 := (publicBatchWrapper86_copies1650 a h).2.2.2.1
  have c52804 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.1
  have c52805 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.1
  have e_848_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_19
  simp only [← c52803, ← c52804, ← c52805] at e_848_19
  have hr := e_848_19
  linear_combination hr

theorem publicBatchWrapper86_f13227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 3) = a (.wire 67 19) * a (.virt 12873) := by
  have c52806 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.1
  have c52807 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.1
  have c52808 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.1
  have e_849_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_0
  simp only [← c52806, ← c52807, ← c52808] at e_849_0
  have hr := e_849_0
  linear_combination hr

theorem publicBatchWrapper86_f13228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 7) = a (.wire 67 19) * a (.virt 12874) := by
  have c52809 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.1
  have c52810 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52811 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_1
  simp only [← c52809, ← c52810, ← c52811] at e_849_1
  have hr := e_849_1
  linear_combination hr

theorem publicBatchWrapper86_f13229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 11) = a (.wire 67 19) * a (.virt 12875) := by
  have c52812 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52813 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52814 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_2
  simp only [← c52812, ← c52813, ← c52814] at e_849_2
  have hr := e_849_2
  linear_combination hr

theorem publicBatchWrapper86_f13230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 15) = a (.wire 67 19) * a (.virt 12876) := by
  have c52815 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52816 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52817 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_3
  simp only [← c52815, ← c52816, ← c52817] at e_849_3
  have hr := e_849_3
  linear_combination hr

theorem publicBatchWrapper86_f13231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 19) = a (.wire 67 19) * a (.virt 12877) := by
  have c52818 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52819 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52820 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_4
  simp only [← c52818, ← c52819, ← c52820] at e_849_4
  have hr := e_849_4
  linear_combination hr

theorem publicBatchWrapper86_f13232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 23) = a (.wire 67 19) * a (.virt 12878) := by
  have c52821 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52822 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52823 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_5
  simp only [← c52821, ← c52822, ← c52823] at e_849_5
  have hr := e_849_5
  linear_combination hr

theorem publicBatchWrapper86_f13233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 27) = a (.wire 67 19) * a (.virt 12879) := by
  have c52824 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52825 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52826 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_6
  simp only [← c52824, ← c52825, ← c52826] at e_849_6
  have hr := e_849_6
  linear_combination hr

theorem publicBatchWrapper86_f13234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 31) = a (.wire 67 19) * a (.virt 12880) := by
  have c52827 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52828 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52829 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_7
  simp only [← c52827, ← c52828, ← c52829] at e_849_7
  have hr := e_849_7
  linear_combination hr

theorem publicBatchWrapper86_f13235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 35) = a (.wire 67 19) * a (.virt 12881) := by
  have c52830 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52831 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52832 := (publicBatchWrapper86_copies1651 a h).1
  have e_849_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_8
  simp only [← c52830, ← c52831, ← c52832] at e_849_8
  have hr := e_849_8
  linear_combination hr

theorem publicBatchWrapper86_f13236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 39) = a (.wire 67 19) * a (.virt 12882) := by
  have c52833 := (publicBatchWrapper86_copies1651 a h).2.1
  have c52834 := (publicBatchWrapper86_copies1651 a h).2.2.1
  have c52835 := (publicBatchWrapper86_copies1651 a h).2.2.2.1
  have e_849_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_9
  simp only [← c52833, ← c52834, ← c52835] at e_849_9
  have hr := e_849_9
  linear_combination hr

theorem publicBatchWrapper86_f13237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 43) = a (.wire 67 19) * a (.virt 12883) := by
  have c52836 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.1
  have c52837 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.1
  have c52838 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.1
  have e_849_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_10
  simp only [← c52836, ← c52837, ← c52838] at e_849_10
  have hr := e_849_10
  linear_combination hr

theorem publicBatchWrapper86_f13238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 47) = a (.wire 67 19) * a (.virt 12884) := by
  have c52839 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.1
  have c52840 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.1
  have c52841 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.1
  have e_849_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_11
  simp only [← c52839, ← c52840, ← c52841] at e_849_11
  have hr := e_849_11
  linear_combination hr

theorem publicBatchWrapper86_f13239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 51) = a (.wire 67 19) * a (.virt 12885) := by
  have c52842 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52843 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52844 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_12
  simp only [← c52842, ← c52843, ← c52844] at e_849_12
  have hr := e_849_12
  linear_combination hr

theorem publicBatchWrapper86_f13240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 55) = a (.wire 67 19) * a (.virt 12886) := by
  have c52845 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52846 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52847 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_13
  simp only [← c52845, ← c52846, ← c52847] at e_849_13
  have hr := e_849_13
  linear_combination hr

theorem publicBatchWrapper86_f13241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 59) = a (.wire 67 19) * a (.virt 12887) := by
  have c52848 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52849 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52850 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_14
  simp only [← c52848, ← c52849, ← c52850] at e_849_14
  have hr := e_849_14
  linear_combination hr

theorem publicBatchWrapper86_f13242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 63) = a (.wire 67 19) * a (.virt 12888) := by
  have c52851 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52852 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52853 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_15
  simp only [← c52851, ← c52852, ← c52853] at e_849_15
  have hr := e_849_15
  linear_combination hr

theorem publicBatchWrapper86_f13243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 67) = a (.wire 67 19) * a (.virt 12889) := by
  have c52854 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52855 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52856 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_16
  simp only [← c52854, ← c52855, ← c52856] at e_849_16
  have hr := e_849_16
  linear_combination hr

theorem publicBatchWrapper86_f13244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 71) = a (.wire 67 19) * a (.virt 12890) := by
  have c52857 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52858 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52859 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_17
  simp only [← c52857, ← c52858, ← c52859] at e_849_17
  have hr := e_849_17
  linear_combination hr

theorem publicBatchWrapper86_f13245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 75) = a (.wire 67 19) * a (.virt 12891) := by
  have c52860 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52861 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52862 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_18
  simp only [← c52860, ← c52861, ← c52862] at e_849_18
  have hr := e_849_18
  linear_combination hr

theorem publicBatchWrapper86_f13246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 79) = a (.wire 67 19) * a (.virt 12892) := by
  have c52863 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52864 := (publicBatchWrapper86_copies1652 a h).1
  have c52865 := (publicBatchWrapper86_copies1652 a h).2.1
  have e_849_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_19
  simp only [← c52863, ← c52864, ← c52865] at e_849_19
  have hr := e_849_19
  linear_combination hr

theorem publicBatchWrapper86_f13247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 3) = a (.wire 67 19) * a (.virt 12893) := by
  have c52866 := (publicBatchWrapper86_copies1652 a h).2.2.1
  have c52867 := (publicBatchWrapper86_copies1652 a h).2.2.2.1
  have c52868 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.1
  have e_850_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_0
  simp only [← c52866, ← c52867, ← c52868] at e_850_0
  have hr := e_850_0
  linear_combination hr

theorem publicBatchWrapper86_f13248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 7) = a (.wire 67 19) * a (.virt 12894) := by
  have c52869 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.1
  have c52870 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.1
  have c52871 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.1
  have e_850_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_1
  simp only [← c52869, ← c52870, ← c52871] at e_850_1
  have hr := e_850_1
  linear_combination hr

theorem publicBatchWrapper86_f13249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 11) = a (.wire 67 19) * a (.virt 12895) := by
  have c52872 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.1
  have c52873 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.1
  have c52874 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_850_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_2
  simp only [← c52872, ← c52873, ← c52874] at e_850_2
  have hr := e_850_2
  linear_combination hr

theorem publicBatchWrapper86_f13250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 15) = a (.wire 67 19) * a (.virt 12896) := by
  have c52875 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52876 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52877 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_3
  simp only [← c52875, ← c52876, ← c52877] at e_850_3
  have hr := e_850_3
  linear_combination hr

theorem publicBatchWrapper86_f13251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 19) = a (.wire 67 19) * a (.virt 12897) := by
  have c52878 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52879 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52880 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_4
  simp only [← c52878, ← c52879, ← c52880] at e_850_4
  have hr := e_850_4
  linear_combination hr

theorem publicBatchWrapper86_f13252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 23) = a (.wire 67 19) * a (.virt 12898) := by
  have c52881 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52882 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52883 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_5
  simp only [← c52881, ← c52882, ← c52883] at e_850_5
  have hr := e_850_5
  linear_combination hr

theorem publicBatchWrapper86_f13253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 27) = a (.wire 67 19) * a (.virt 12899) := by
  have c52884 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52885 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52886 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_6
  simp only [← c52884, ← c52885, ← c52886] at e_850_6
  have hr := e_850_6
  linear_combination hr

theorem publicBatchWrapper86_f13254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 31) = a (.wire 67 19) * a (.virt 12900) := by
  have c52887 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52888 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52889 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_7
  simp only [← c52887, ← c52888, ← c52889] at e_850_7
  have hr := e_850_7
  linear_combination hr

theorem publicBatchWrapper86_f13255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 35) = a (.wire 67 19) * a (.virt 12901) := by
  have c52890 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52891 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52892 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_8
  simp only [← c52890, ← c52891, ← c52892] at e_850_8
  have hr := e_850_8
  linear_combination hr

theorem publicBatchWrapper86_f13256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 39) = a (.wire 67 19) * a (.virt 12902) := by
  have c52893 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52894 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52895 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_850_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_9
  simp only [← c52893, ← c52894, ← c52895] at e_850_9
  have hr := e_850_9
  linear_combination hr

theorem publicBatchWrapper86_f13257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 43) = a (.wire 67 19) * a (.virt 12903) := by
  have c52896 := (publicBatchWrapper86_copies1653 a h).1
  have c52897 := (publicBatchWrapper86_copies1653 a h).2.1
  have c52898 := (publicBatchWrapper86_copies1653 a h).2.2.1
  have e_850_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_10
  simp only [← c52896, ← c52897, ← c52898] at e_850_10
  have hr := e_850_10
  linear_combination hr

theorem publicBatchWrapper86_f13258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 47) = a (.wire 67 19) * a (.virt 12904) := by
  have c52899 := (publicBatchWrapper86_copies1653 a h).2.2.2.1
  have c52900 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.1
  have c52901 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.1
  have e_850_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_11
  simp only [← c52899, ← c52900, ← c52901] at e_850_11
  have hr := e_850_11
  linear_combination hr

theorem publicBatchWrapper86_f13259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 51) = a (.wire 67 19) * a (.virt 12905) := by
  have c52902 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.1
  have c52903 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.1
  have c52904 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.1
  have e_850_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_12
  simp only [← c52902, ← c52903, ← c52904] at e_850_12
  have hr := e_850_12
  linear_combination hr

theorem publicBatchWrapper86_f13260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 55) = a (.wire 67 19) * a (.virt 12906) := by
  have c52905 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.1
  have c52906 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52907 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_13
  simp only [← c52905, ← c52906, ← c52907] at e_850_13
  have hr := e_850_13
  linear_combination hr

theorem publicBatchWrapper86_f13261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 59) = a (.wire 67 19) * a (.virt 12907) := by
  have c52908 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52909 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52910 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_14
  simp only [← c52908, ← c52909, ← c52910] at e_850_14
  have hr := e_850_14
  linear_combination hr

theorem publicBatchWrapper86_f13262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 63) = a (.wire 67 19) * a (.virt 12908) := by
  have c52911 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52912 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52913 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_15
  simp only [← c52911, ← c52912, ← c52913] at e_850_15
  have hr := e_850_15
  linear_combination hr

theorem publicBatchWrapper86_f13263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 67) = a (.wire 67 19) * a (.virt 12909) := by
  have c52914 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52915 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52916 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_16
  simp only [← c52914, ← c52915, ← c52916] at e_850_16
  have hr := e_850_16
  linear_combination hr

theorem publicBatchWrapper86_f13264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 71) = a (.wire 67 19) * a (.virt 12910) := by
  have c52917 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52918 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52919 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_17
  simp only [← c52917, ← c52918, ← c52919] at e_850_17
  have hr := e_850_17
  linear_combination hr

theorem publicBatchWrapper86_f13265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 75) = a (.wire 67 19) * a (.virt 12911) := by
  have c52920 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52921 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52922 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_18
  simp only [← c52920, ← c52921, ← c52922] at e_850_18
  have hr := e_850_18
  linear_combination hr

theorem publicBatchWrapper86_f13266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 79) = a (.wire 67 19) * a (.virt 12912) := by
  have c52923 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52924 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52925 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_19
  simp only [← c52923, ← c52924, ← c52925] at e_850_19
  have hr := e_850_19
  linear_combination hr

theorem publicBatchWrapper86_f13267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 3) = a (.wire 67 19) * a (.virt 12913) := by
  have c52926 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52927 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52928 := (publicBatchWrapper86_copies1654 a h).1
  have e_851_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_0
  simp only [← c52926, ← c52927, ← c52928] at e_851_0
  have hr := e_851_0
  linear_combination hr

theorem publicBatchWrapper86_f13268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 7) = a (.wire 67 19) * a (.virt 12914) := by
  have c52929 := (publicBatchWrapper86_copies1654 a h).2.1
  have c52930 := (publicBatchWrapper86_copies1654 a h).2.2.1
  have c52931 := (publicBatchWrapper86_copies1654 a h).2.2.2.1
  have e_851_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_1
  simp only [← c52929, ← c52930, ← c52931] at e_851_1
  have hr := e_851_1
  linear_combination hr

theorem publicBatchWrapper86_f13269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 11) = a (.wire 67 19) * a (.virt 12915) := by
  have c52932 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.1
  have c52933 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.1
  have c52934 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.1
  have e_851_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_2
  simp only [← c52932, ← c52933, ← c52934] at e_851_2
  have hr := e_851_2
  linear_combination hr

theorem publicBatchWrapper86_f13270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 15) = a (.wire 67 19) * a (.virt 12916) := by
  have c52935 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.1
  have c52936 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.1
  have c52937 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.1
  have e_851_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_3
  simp only [← c52935, ← c52936, ← c52937] at e_851_3
  have hr := e_851_3
  linear_combination hr

theorem publicBatchWrapper86_f13271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 19) = a (.wire 67 19) * a (.virt 12917) := by
  have c52938 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52939 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52940 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_4
  simp only [← c52938, ← c52939, ← c52940] at e_851_4
  have hr := e_851_4
  linear_combination hr

theorem publicBatchWrapper86_f13272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 23) = a (.wire 67 19) * a (.virt 12918) := by
  have c52941 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52942 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52943 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_5
  simp only [← c52941, ← c52942, ← c52943] at e_851_5
  have hr := e_851_5
  linear_combination hr

theorem publicBatchWrapper86_f13273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 27) = a (.wire 67 19) * a (.virt 12919) := by
  have c52944 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52945 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52946 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_6
  simp only [← c52944, ← c52945, ← c52946] at e_851_6
  have hr := e_851_6
  linear_combination hr

theorem publicBatchWrapper86_f13274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 31) = a (.wire 67 19) * a (.virt 12920) := by
  have c52947 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52948 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52949 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_7
  simp only [← c52947, ← c52948, ← c52949] at e_851_7
  have hr := e_851_7
  linear_combination hr

theorem publicBatchWrapper86_f13275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 35) = a (.wire 67 19) * a (.virt 12921) := by
  have c52950 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52951 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52952 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_8
  simp only [← c52950, ← c52951, ← c52952] at e_851_8
  have hr := e_851_8
  linear_combination hr

theorem publicBatchWrapper86_f13276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 39) = a (.wire 67 19) * a (.virt 12922) := by
  have c52953 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52954 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52955 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_9
  simp only [← c52953, ← c52954, ← c52955] at e_851_9
  have hr := e_851_9
  linear_combination hr

theorem publicBatchWrapper86_f13277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 43) = a (.wire 67 19) * a (.virt 12923) := by
  have c52956 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52957 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52958 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_10
  simp only [← c52956, ← c52957, ← c52958] at e_851_10
  have hr := e_851_10
  linear_combination hr

theorem publicBatchWrapper86_f13278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 47) = a (.wire 67 19) * a (.virt 12924) := by
  have c52959 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52960 := (publicBatchWrapper86_copies1655 a h).1
  have c52961 := (publicBatchWrapper86_copies1655 a h).2.1
  have e_851_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_11
  simp only [← c52959, ← c52960, ← c52961] at e_851_11
  have hr := e_851_11
  linear_combination hr

theorem publicBatchWrapper86_f13279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 51) = a (.wire 67 19) * a (.virt 12925) := by
  have c52962 := (publicBatchWrapper86_copies1655 a h).2.2.1
  have c52963 := (publicBatchWrapper86_copies1655 a h).2.2.2.1
  have c52964 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.1
  have e_851_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_12
  simp only [← c52962, ← c52963, ← c52964] at e_851_12
  have hr := e_851_12
  linear_combination hr

theorem publicBatchWrapper86_f13280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 55) = a (.wire 67 19) * a (.virt 12926) := by
  have c52965 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.1
  have c52966 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.1
  have c52967 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.1
  have e_851_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_13
  simp only [← c52965, ← c52966, ← c52967] at e_851_13
  have hr := e_851_13
  linear_combination hr

theorem publicBatchWrapper86_f13281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 59) = a (.wire 67 19) * a (.virt 12927) := by
  have c52968 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.1
  have c52969 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.1
  have c52970 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_851_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_14
  simp only [← c52968, ← c52969, ← c52970] at e_851_14
  have hr := e_851_14
  linear_combination hr

theorem publicBatchWrapper86_f13282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 63) = a (.wire 67 19) * a (.virt 12928) := by
  have c52971 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52972 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52973 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_15
  simp only [← c52971, ← c52972, ← c52973] at e_851_15
  have hr := e_851_15
  linear_combination hr

theorem publicBatchWrapper86_f13283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 67) = a (.wire 67 19) * a (.virt 12929) := by
  have c52974 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52975 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52976 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_16
  simp only [← c52974, ← c52975, ← c52976] at e_851_16
  have hr := e_851_16
  linear_combination hr

theorem publicBatchWrapper86_f13284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 71) = a (.wire 67 19) * a (.virt 12930) := by
  have c52977 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52978 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52979 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_17
  simp only [← c52977, ← c52978, ← c52979] at e_851_17
  have hr := e_851_17
  linear_combination hr

theorem publicBatchWrapper86_f13285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 75) = a (.wire 67 19) * a (.virt 12931) := by
  have c52980 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52981 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52982 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_18
  simp only [← c52980, ← c52981, ← c52982] at e_851_18
  have hr := e_851_18
  linear_combination hr

theorem publicBatchWrapper86_f13286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 79) = a (.wire 67 19) * a (.virt 12932) := by
  have c52983 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52984 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52985 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_19
  simp only [← c52983, ← c52984, ← c52985] at e_851_19
  have hr := e_851_19
  linear_combination hr

theorem publicBatchWrapper86_f13287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 3) = a (.wire 67 19) * a (.virt 12933) := by
  have c52986 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52987 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52988 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_0
  simp only [← c52986, ← c52987, ← c52988] at e_852_0
  have hr := e_852_0
  linear_combination hr

theorem publicBatchWrapper86_f13288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 7) = a (.wire 67 19) * a (.virt 12934) := by
  have c52989 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52990 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52991 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_852_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_1
  simp only [← c52989, ← c52990, ← c52991] at e_852_1
  have hr := e_852_1
  linear_combination hr

theorem publicBatchWrapper86_f13289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 11) = a (.wire 67 19) * a (.virt 12935) := by
  have c52992 := (publicBatchWrapper86_copies1656 a h).1
  have c52993 := (publicBatchWrapper86_copies1656 a h).2.1
  have c52994 := (publicBatchWrapper86_copies1656 a h).2.2.1
  have e_852_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_2
  simp only [← c52992, ← c52993, ← c52994] at e_852_2
  have hr := e_852_2
  linear_combination hr

theorem publicBatchWrapper86_f13290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 15) = a (.wire 67 19) * a (.virt 12936) := by
  have c52995 := (publicBatchWrapper86_copies1656 a h).2.2.2.1
  have c52996 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.1
  have c52997 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.1
  have e_852_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_3
  simp only [← c52995, ← c52996, ← c52997] at e_852_3
  have hr := e_852_3
  linear_combination hr

theorem publicBatchWrapper86_f13291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 19) = a (.wire 67 19) * a (.virt 12937) := by
  have c52998 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.1
  have c52999 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.1
  have c53000 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.1
  have e_852_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_4
  simp only [← c52998, ← c52999, ← c53000] at e_852_4
  have hr := e_852_4
  linear_combination hr

theorem publicBatchWrapper86_f13292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 23) = a (.wire 67 19) * a (.virt 12938) := by
  have c53001 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.1
  have c53002 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53003 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_5
  simp only [← c53001, ← c53002, ← c53003] at e_852_5
  have hr := e_852_5
  linear_combination hr

theorem publicBatchWrapper86_f13293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 27) = a (.wire 67 19) * a (.virt 12939) := by
  have c53004 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53005 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53006 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_6
  simp only [← c53004, ← c53005, ← c53006] at e_852_6
  have hr := e_852_6
  linear_combination hr

theorem publicBatchWrapper86_f13294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 31) = a (.wire 67 19) * a (.virt 12940) := by
  have c53007 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53008 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53009 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_7
  simp only [← c53007, ← c53008, ← c53009] at e_852_7
  have hr := e_852_7
  linear_combination hr

theorem publicBatchWrapper86_f13295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 35) = a (.wire 67 19) * a (.virt 12941) := by
  have c53010 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53011 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53012 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_8
  simp only [← c53010, ← c53011, ← c53012] at e_852_8
  have hr := e_852_8
  linear_combination hr

theorem publicBatchWrapper86_f13296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 39) = a (.wire 67 19) * a (.virt 12942) := by
  have c53013 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53014 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53015 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_9
  simp only [← c53013, ← c53014, ← c53015] at e_852_9
  have hr := e_852_9
  linear_combination hr

theorem publicBatchWrapper86_f13297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 43) = a (.wire 67 19) * a (.virt 12943) := by
  have c53016 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53017 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53018 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_10
  simp only [← c53016, ← c53017, ← c53018] at e_852_10
  have hr := e_852_10
  linear_combination hr

theorem publicBatchWrapper86_f13298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 47) = a (.wire 67 19) * a (.virt 12944) := by
  have c53019 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53020 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53021 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_11
  simp only [← c53019, ← c53020, ← c53021] at e_852_11
  have hr := e_852_11
  linear_combination hr

theorem publicBatchWrapper86_f13299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 51) = a (.wire 67 19) * a (.virt 12945) := by
  have c53022 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53023 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53024 := (publicBatchWrapper86_copies1657 a h).1
  have e_852_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_12
  simp only [← c53022, ← c53023, ← c53024] at e_852_12
  have hr := e_852_12
  linear_combination hr

theorem publicBatchWrapper86_f13300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 55) = a (.wire 67 19) * a (.virt 12946) := by
  have c53025 := (publicBatchWrapper86_copies1657 a h).2.1
  have c53026 := (publicBatchWrapper86_copies1657 a h).2.2.1
  have c53027 := (publicBatchWrapper86_copies1657 a h).2.2.2.1
  have e_852_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_13
  simp only [← c53025, ← c53026, ← c53027] at e_852_13
  have hr := e_852_13
  linear_combination hr

theorem publicBatchWrapper86_f13301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 59) = a (.wire 67 19) * a (.virt 12947) := by
  have c53028 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.1
  have c53029 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.1
  have c53030 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.1
  have e_852_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_14
  simp only [← c53028, ← c53029, ← c53030] at e_852_14
  have hr := e_852_14
  linear_combination hr

theorem publicBatchWrapper86_f13302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 63) = a (.wire 67 19) * a (.virt 12948) := by
  have c53031 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.1
  have c53032 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.1
  have c53033 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.1
  have e_852_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_15
  simp only [← c53031, ← c53032, ← c53033] at e_852_15
  have hr := e_852_15
  linear_combination hr

theorem publicBatchWrapper86_f13303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 67) = a (.wire 67 19) * a (.virt 12949) := by
  have c53034 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53035 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53036 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_16
  simp only [← c53034, ← c53035, ← c53036] at e_852_16
  have hr := e_852_16
  linear_combination hr

theorem publicBatchWrapper86_f13304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 71) = a (.wire 67 19) * a (.virt 12950) := by
  have c53037 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53038 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53039 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_17
  simp only [← c53037, ← c53038, ← c53039] at e_852_17
  have hr := e_852_17
  linear_combination hr

theorem publicBatchWrapper86_f13305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 75) = a (.wire 67 19) * a (.virt 12951) := by
  have c53040 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53041 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53042 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_18
  simp only [← c53040, ← c53041, ← c53042] at e_852_18
  have hr := e_852_18
  linear_combination hr

theorem publicBatchWrapper86_f13306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 79) = a (.wire 67 19) * a (.virt 12952) := by
  have c53043 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53044 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53045 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_19
  simp only [← c53043, ← c53044, ← c53045] at e_852_19
  have hr := e_852_19
  linear_combination hr

theorem publicBatchWrapper86_f13307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 3) = a (.wire 67 19) * a (.virt 12953) := by
  have c53046 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53047 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53048 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_0
  simp only [← c53046, ← c53047, ← c53048] at e_853_0
  have hr := e_853_0
  linear_combination hr

theorem publicBatchWrapper86_f13308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 7) = a (.wire 67 19) * a (.virt 12954) := by
  have c53049 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53050 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53051 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_1
  simp only [← c53049, ← c53050, ← c53051] at e_853_1
  have hr := e_853_1
  linear_combination hr

theorem publicBatchWrapper86_f13309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 11) = a (.wire 67 19) * a (.virt 12955) := by
  have c53052 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53053 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53054 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_2
  simp only [← c53052, ← c53053, ← c53054] at e_853_2
  have hr := e_853_2
  linear_combination hr

theorem publicBatchWrapper86_f13310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 15) = a (.wire 67 19) * a (.virt 12956) := by
  have c53055 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53056 := (publicBatchWrapper86_copies1658 a h).1
  have c53057 := (publicBatchWrapper86_copies1658 a h).2.1
  have e_853_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_3
  simp only [← c53055, ← c53056, ← c53057] at e_853_3
  have hr := e_853_3
  linear_combination hr

theorem publicBatchWrapper86_f13311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 19) = a (.wire 67 19) * a (.virt 12957) := by
  have c53058 := (publicBatchWrapper86_copies1658 a h).2.2.1
  have c53059 := (publicBatchWrapper86_copies1658 a h).2.2.2.1
  have c53060 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.1
  have e_853_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_4
  simp only [← c53058, ← c53059, ← c53060] at e_853_4
  have hr := e_853_4
  linear_combination hr

theorem publicBatchWrapper86_f13312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 23) = a (.wire 67 19) * a (.virt 12958) := by
  have c53061 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.1
  have c53062 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.1
  have c53063 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.1
  have e_853_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_5
  simp only [← c53061, ← c53062, ← c53063] at e_853_5
  have hr := e_853_5
  linear_combination hr

theorem publicBatchWrapper86_f13313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 27) = a (.wire 67 19) * a (.virt 12959) := by
  have c53064 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.1
  have c53065 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.1
  have c53066 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_853_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_6
  simp only [← c53064, ← c53065, ← c53066] at e_853_6
  have hr := e_853_6
  linear_combination hr

theorem publicBatchWrapper86_f13314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 31) = a (.wire 67 19) * a (.virt 12960) := by
  have c53067 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53068 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53069 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_7
  simp only [← c53067, ← c53068, ← c53069] at e_853_7
  have hr := e_853_7
  linear_combination hr

theorem publicBatchWrapper86_f13315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 35) = a (.wire 67 19) * a (.virt 12961) := by
  have c53070 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53071 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53072 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_8
  simp only [← c53070, ← c53071, ← c53072] at e_853_8
  have hr := e_853_8
  linear_combination hr

theorem publicBatchWrapper86_f13316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 39) = a (.wire 67 19) * a (.virt 12962) := by
  have c53073 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53074 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53075 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_9
  simp only [← c53073, ← c53074, ← c53075] at e_853_9
  have hr := e_853_9
  linear_combination hr

theorem publicBatchWrapper86_f13317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 43) = a (.wire 67 19) * a (.virt 12963) := by
  have c53076 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53077 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53078 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_10
  simp only [← c53076, ← c53077, ← c53078] at e_853_10
  have hr := e_853_10
  linear_combination hr

theorem publicBatchWrapper86_f13318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 47) = a (.wire 67 19) * a (.virt 12964) := by
  have c53079 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53080 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53081 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_11
  simp only [← c53079, ← c53080, ← c53081] at e_853_11
  have hr := e_853_11
  linear_combination hr

theorem publicBatchWrapper86_f13319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 51) = a (.wire 67 19) * a (.virt 12965) := by
  have c53082 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53083 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53084 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_12
  simp only [← c53082, ← c53083, ← c53084] at e_853_12
  have hr := e_853_12
  linear_combination hr

theorem publicBatchWrapper86_f13320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 55) = a (.wire 67 19) * a (.virt 12966) := by
  have c53085 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53086 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53087 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_853_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_13
  simp only [← c53085, ← c53086, ← c53087] at e_853_13
  have hr := e_853_13
  linear_combination hr

theorem publicBatchWrapper86_f13321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 59) = a (.wire 67 19) * a (.virt 12967) := by
  have c53088 := (publicBatchWrapper86_copies1659 a h).1
  have c53089 := (publicBatchWrapper86_copies1659 a h).2.1
  have c53090 := (publicBatchWrapper86_copies1659 a h).2.2.1
  have e_853_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_14
  simp only [← c53088, ← c53089, ← c53090] at e_853_14
  have hr := e_853_14
  linear_combination hr

theorem publicBatchWrapper86_f13322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 63) = a (.wire 67 19) * a (.virt 12968) := by
  have c53091 := (publicBatchWrapper86_copies1659 a h).2.2.2.1
  have c53092 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.1
  have c53093 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.1
  have e_853_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_15
  simp only [← c53091, ← c53092, ← c53093] at e_853_15
  have hr := e_853_15
  linear_combination hr

theorem publicBatchWrapper86_f13323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 67) = a (.wire 67 19) * a (.virt 12969) := by
  have c53094 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.1
  have c53095 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.1
  have c53096 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.1
  have e_853_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_16
  simp only [← c53094, ← c53095, ← c53096] at e_853_16
  have hr := e_853_16
  linear_combination hr

theorem publicBatchWrapper86_f13324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 71) = a (.wire 67 55) * a (.virt 13010) := by
  have c53097 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.1
  have c53098 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53099 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_17
  simp only [← c53097, ← c53098, ← c53099] at e_853_17
  have hr := e_853_17
  linear_combination hr

theorem publicBatchWrapper86_f13325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 75) = a (.wire 67 55) * a (.virt 13011) := by
  have c53100 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53101 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53102 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_18
  simp only [← c53100, ← c53101, ← c53102] at e_853_18
  have hr := e_853_18
  linear_combination hr

theorem publicBatchWrapper86_f13326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 79) = a (.wire 67 55) * a (.virt 13012) := by
  have c53103 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53104 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53105 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_19
  simp only [← c53103, ← c53104, ← c53105] at e_853_19
  have hr := e_853_19
  linear_combination hr

theorem publicBatchWrapper86_f13327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 3) = a (.wire 67 55) * a (.virt 13013) := by
  have c53106 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53107 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53108 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_0
  simp only [← c53106, ← c53107, ← c53108] at e_854_0
  have hr := e_854_0
  linear_combination hr

theorem publicBatchWrapper86_f13328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 7) = a (.wire 67 55) * a (.virt 13014) := by
  have c53109 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53110 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53111 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_1
  simp only [← c53109, ← c53110, ← c53111] at e_854_1
  have hr := e_854_1
  linear_combination hr

theorem publicBatchWrapper86_f13329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 11) = a (.wire 67 55) * a (.virt 13015) := by
  have c53112 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53113 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53114 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_2
  simp only [← c53112, ← c53113, ← c53114] at e_854_2
  have hr := e_854_2
  linear_combination hr

theorem publicBatchWrapper86_f13330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 15) = a (.wire 67 55) * a (.virt 13016) := by
  have c53115 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53116 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53117 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_3
  simp only [← c53115, ← c53116, ← c53117] at e_854_3
  have hr := e_854_3
  linear_combination hr

theorem publicBatchWrapper86_f13331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 19) = a (.wire 67 55) * a (.virt 13017) := by
  have c53118 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53119 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53120 := (publicBatchWrapper86_copies1660 a h).1
  have e_854_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_4
  simp only [← c53118, ← c53119, ← c53120] at e_854_4
  have hr := e_854_4
  linear_combination hr

theorem publicBatchWrapper86_f13332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 23) = a (.wire 67 55) * a (.virt 13018) := by
  have c53121 := (publicBatchWrapper86_copies1660 a h).2.1
  have c53122 := (publicBatchWrapper86_copies1660 a h).2.2.1
  have c53123 := (publicBatchWrapper86_copies1660 a h).2.2.2.1
  have e_854_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_5
  simp only [← c53121, ← c53122, ← c53123] at e_854_5
  have hr := e_854_5
  linear_combination hr

theorem publicBatchWrapper86_f13333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 27) = a (.wire 67 55) * a (.virt 13019) := by
  have c53124 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.1
  have c53125 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.1
  have c53126 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.1
  have e_854_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_6
  simp only [← c53124, ← c53125, ← c53126] at e_854_6
  have hr := e_854_6
  linear_combination hr

theorem publicBatchWrapper86_f13334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 31) = a (.wire 67 55) * a (.virt 13020) := by
  have c53127 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.1
  have c53128 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.1
  have c53129 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.1
  have e_854_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_7
  simp only [← c53127, ← c53128, ← c53129] at e_854_7
  have hr := e_854_7
  linear_combination hr

theorem publicBatchWrapper86_f13335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 35) = a (.wire 67 55) * a (.virt 13021) := by
  have c53130 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53131 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53132 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_8
  simp only [← c53130, ← c53131, ← c53132] at e_854_8
  have hr := e_854_8
  linear_combination hr

theorem publicBatchWrapper86_f13336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 39) = a (.wire 67 55) * a (.virt 13022) := by
  have c53133 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53134 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53135 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_9
  simp only [← c53133, ← c53134, ← c53135] at e_854_9
  have hr := e_854_9
  linear_combination hr

theorem publicBatchWrapper86_f13337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 43) = a (.wire 67 55) * a (.virt 13023) := by
  have c53136 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53137 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53138 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_10
  simp only [← c53136, ← c53137, ← c53138] at e_854_10
  have hr := e_854_10
  linear_combination hr

theorem publicBatchWrapper86_f13338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 47) = a (.wire 67 55) * a (.virt 13024) := by
  have c53139 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53140 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53141 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_11
  simp only [← c53139, ← c53140, ← c53141] at e_854_11
  have hr := e_854_11
  linear_combination hr

theorem publicBatchWrapper86_f13339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 51) = a (.wire 67 55) * a (.virt 13025) := by
  have c53142 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53143 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53144 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_12
  simp only [← c53142, ← c53143, ← c53144] at e_854_12
  have hr := e_854_12
  linear_combination hr

theorem publicBatchWrapper86_f13340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 55) = a (.wire 67 55) * a (.virt 13026) := by
  have c53145 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53146 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53147 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_13
  simp only [← c53145, ← c53146, ← c53147] at e_854_13
  have hr := e_854_13
  linear_combination hr

theorem publicBatchWrapper86_f13341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 59) = a (.wire 67 55) * a (.virt 13027) := by
  have c53148 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53149 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53150 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_14
  simp only [← c53148, ← c53149, ← c53150] at e_854_14
  have hr := e_854_14
  linear_combination hr

theorem publicBatchWrapper86_f13342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 63) = a (.wire 67 55) * a (.virt 13028) := by
  have c53151 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53152 := (publicBatchWrapper86_copies1661 a h).1
  have c53153 := (publicBatchWrapper86_copies1661 a h).2.1
  have e_854_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_15
  simp only [← c53151, ← c53152, ← c53153] at e_854_15
  have hr := e_854_15
  linear_combination hr

theorem publicBatchWrapper86_f13343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 67) = a (.wire 67 55) * a (.virt 13029) := by
  have c53154 := (publicBatchWrapper86_copies1661 a h).2.2.1
  have c53155 := (publicBatchWrapper86_copies1661 a h).2.2.2.1
  have c53156 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.1
  have e_854_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_16
  simp only [← c53154, ← c53155, ← c53156] at e_854_16
  have hr := e_854_16
  linear_combination hr

theorem publicBatchWrapper86_f13344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 71) = a (.wire 67 55) * a (.virt 13030) := by
  have c53157 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.1
  have c53158 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.1
  have c53159 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.1
  have e_854_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_17
  simp only [← c53157, ← c53158, ← c53159] at e_854_17
  have hr := e_854_17
  linear_combination hr

theorem publicBatchWrapper86_f13345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 75) = a (.wire 67 55) * a (.virt 13031) := by
  have c53160 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.1
  have c53161 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.1
  have c53162 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_854_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_18
  simp only [← c53160, ← c53161, ← c53162] at e_854_18
  have hr := e_854_18
  linear_combination hr

theorem publicBatchWrapper86_f13346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 79) = a (.wire 67 55) * a (.virt 13032) := by
  have c53163 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53164 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53165 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_19
  simp only [← c53163, ← c53164, ← c53165] at e_854_19
  have hr := e_854_19
  linear_combination hr

theorem publicBatchWrapper86_f13347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 3) = a (.wire 67 55) * a (.virt 13033) := by
  have c53166 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53167 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53168 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_0
  simp only [← c53166, ← c53167, ← c53168] at e_855_0
  have hr := e_855_0
  linear_combination hr

theorem publicBatchWrapper86_f13348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 7) = a (.wire 67 55) * a (.virt 13034) := by
  have c53169 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53170 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53171 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_1
  simp only [← c53169, ← c53170, ← c53171] at e_855_1
  have hr := e_855_1
  linear_combination hr

theorem publicBatchWrapper86_f13349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 11) = a (.wire 67 55) * a (.virt 13035) := by
  have c53172 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53173 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53174 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_2
  simp only [← c53172, ← c53173, ← c53174] at e_855_2
  have hr := e_855_2
  linear_combination hr

theorem publicBatchWrapper86_f13350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 15) = a (.wire 67 55) * a (.virt 13036) := by
  have c53175 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53176 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53177 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_3
  simp only [← c53175, ← c53176, ← c53177] at e_855_3
  have hr := e_855_3
  linear_combination hr

theorem publicBatchWrapper86_f13351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 19) = a (.wire 67 55) * a (.virt 13037) := by
  have c53178 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53179 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53180 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_4
  simp only [← c53178, ← c53179, ← c53180] at e_855_4
  have hr := e_855_4
  linear_combination hr

theorem publicBatchWrapper86_f13352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 23) = a (.wire 67 55) * a (.virt 13038) := by
  have c53181 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53182 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53183 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_855_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_5
  simp only [← c53181, ← c53182, ← c53183] at e_855_5
  have hr := e_855_5
  linear_combination hr

theorem publicBatchWrapper86_f13353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 27) = a (.wire 67 55) * a (.virt 13039) := by
  have c53184 := (publicBatchWrapper86_copies1662 a h).1
  have c53185 := (publicBatchWrapper86_copies1662 a h).2.1
  have c53186 := (publicBatchWrapper86_copies1662 a h).2.2.1
  have e_855_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_6
  simp only [← c53184, ← c53185, ← c53186] at e_855_6
  have hr := e_855_6
  linear_combination hr

theorem publicBatchWrapper86_f13354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 31) = a (.wire 67 55) * a (.virt 13040) := by
  have c53187 := (publicBatchWrapper86_copies1662 a h).2.2.2.1
  have c53188 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.1
  have c53189 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.1
  have e_855_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_7
  simp only [← c53187, ← c53188, ← c53189] at e_855_7
  have hr := e_855_7
  linear_combination hr

theorem publicBatchWrapper86_f13355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 35) = a (.wire 67 55) * a (.virt 13041) := by
  have c53190 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.1
  have c53191 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.1
  have c53192 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.1
  have e_855_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_8
  simp only [← c53190, ← c53191, ← c53192] at e_855_8
  have hr := e_855_8
  linear_combination hr

theorem publicBatchWrapper86_f13356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 39) = a (.wire 67 55) * a (.virt 13042) := by
  have c53193 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.1
  have c53194 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53195 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_9
  simp only [← c53193, ← c53194, ← c53195] at e_855_9
  have hr := e_855_9
  linear_combination hr

theorem publicBatchWrapper86_f13357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 43) = a (.wire 67 55) * a (.virt 13043) := by
  have c53196 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53197 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53198 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_10
  simp only [← c53196, ← c53197, ← c53198] at e_855_10
  have hr := e_855_10
  linear_combination hr

theorem publicBatchWrapper86_f13358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 47) = a (.wire 67 55) * a (.virt 13044) := by
  have c53199 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53200 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53201 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_11
  simp only [← c53199, ← c53200, ← c53201] at e_855_11
  have hr := e_855_11
  linear_combination hr

theorem publicBatchWrapper86_f13359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 51) = a (.wire 67 55) * a (.virt 13045) := by
  have c53202 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53203 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53204 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_12
  simp only [← c53202, ← c53203, ← c53204] at e_855_12
  have hr := e_855_12
  linear_combination hr

theorem publicBatchWrapper86_f13360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 55) = a (.wire 67 55) * a (.virt 13046) := by
  have c53205 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53206 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53207 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_13
  simp only [← c53205, ← c53206, ← c53207] at e_855_13
  have hr := e_855_13
  linear_combination hr

theorem publicBatchWrapper86_f13361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 59) = a (.wire 67 55) * a (.virt 13047) := by
  have c53208 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53209 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53210 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_14
  simp only [← c53208, ← c53209, ← c53210] at e_855_14
  have hr := e_855_14
  linear_combination hr

theorem publicBatchWrapper86_f13362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 63) = a (.wire 67 55) * a (.virt 13048) := by
  have c53211 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53212 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53213 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_15
  simp only [← c53211, ← c53212, ← c53213] at e_855_15
  have hr := e_855_15
  linear_combination hr

theorem publicBatchWrapper86_f13363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 67) = a (.wire 67 55) * a (.virt 13049) := by
  have c53214 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53215 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53216 := (publicBatchWrapper86_copies1663 a h).1
  have e_855_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_16
  simp only [← c53214, ← c53215, ← c53216] at e_855_16
  have hr := e_855_16
  linear_combination hr

theorem publicBatchWrapper86_f13364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 71) = a (.wire 67 55) * a (.virt 13050) := by
  have c53217 := (publicBatchWrapper86_copies1663 a h).2.1
  have c53218 := (publicBatchWrapper86_copies1663 a h).2.2.1
  have c53219 := (publicBatchWrapper86_copies1663 a h).2.2.2.1
  have e_855_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_17
  simp only [← c53217, ← c53218, ← c53219] at e_855_17
  have hr := e_855_17
  linear_combination hr

theorem publicBatchWrapper86_f13365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 75) = a (.wire 67 55) * a (.virt 13051) := by
  have c53220 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.1
  have c53221 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.1
  have c53222 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.1
  have e_855_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_18
  simp only [← c53220, ← c53221, ← c53222] at e_855_18
  have hr := e_855_18
  linear_combination hr

theorem publicBatchWrapper86_f13366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 79) = a (.wire 67 55) * a (.virt 13052) := by
  have c53223 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.1
  have c53224 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.1
  have c53225 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.1
  have e_855_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_19
  simp only [← c53223, ← c53224, ← c53225] at e_855_19
  have hr := e_855_19
  linear_combination hr

theorem publicBatchWrapper86_f13367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 3) = a (.wire 67 55) * a (.virt 13053) := by
  have c53226 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53227 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53228 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_0
  simp only [← c53226, ← c53227, ← c53228] at e_856_0
  have hr := e_856_0
  linear_combination hr

theorem publicBatchWrapper86_f13368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 7) = a (.wire 67 55) * a (.virt 13054) := by
  have c53229 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53230 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53231 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_1
  simp only [← c53229, ← c53230, ← c53231] at e_856_1
  have hr := e_856_1
  linear_combination hr

theorem publicBatchWrapper86_f13369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 11) = a (.wire 67 55) * a (.virt 13055) := by
  have c53232 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53233 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53234 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_2
  simp only [← c53232, ← c53233, ← c53234] at e_856_2
  have hr := e_856_2
  linear_combination hr

theorem publicBatchWrapper86_f13370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 15) = a (.wire 67 55) * a (.virt 13056) := by
  have c53235 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53236 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53237 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_3
  simp only [← c53235, ← c53236, ← c53237] at e_856_3
  have hr := e_856_3
  linear_combination hr

theorem publicBatchWrapper86_f13371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 19) = a (.wire 67 55) * a (.virt 13057) := by
  have c53238 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53239 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53240 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_4
  simp only [← c53238, ← c53239, ← c53240] at e_856_4
  have hr := e_856_4
  linear_combination hr

theorem publicBatchWrapper86_f13372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 23) = a (.wire 67 55) * a (.virt 13058) := by
  have c53241 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53242 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53243 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_5
  simp only [← c53241, ← c53242, ← c53243] at e_856_5
  have hr := e_856_5
  linear_combination hr

theorem publicBatchWrapper86_f13373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 27) = a (.wire 67 55) * a (.virt 13059) := by
  have c53244 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53245 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53246 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_6
  simp only [← c53244, ← c53245, ← c53246] at e_856_6
  have hr := e_856_6
  linear_combination hr

theorem publicBatchWrapper86_f13374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 31) = a (.wire 67 55) * a (.virt 13060) := by
  have c53247 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53248 := (publicBatchWrapper86_copies1664 a h).1
  have c53249 := (publicBatchWrapper86_copies1664 a h).2.1
  have e_856_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_7
  simp only [← c53247, ← c53248, ← c53249] at e_856_7
  have hr := e_856_7
  linear_combination hr

theorem publicBatchWrapper86_f13375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 35) = a (.wire 67 55) * a (.virt 13061) := by
  have c53250 := (publicBatchWrapper86_copies1664 a h).2.2.1
  have c53251 := (publicBatchWrapper86_copies1664 a h).2.2.2.1
  have c53252 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.1
  have e_856_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_8
  simp only [← c53250, ← c53251, ← c53252] at e_856_8
  have hr := e_856_8
  linear_combination hr

theorem publicBatchWrapper86_f13376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 39) = a (.wire 67 55) * a (.virt 13062) := by
  have c53253 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.1
  have c53254 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.1
  have c53255 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.1
  have e_856_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_9
  simp only [← c53253, ← c53254, ← c53255] at e_856_9
  have hr := e_856_9
  linear_combination hr

theorem publicBatchWrapper86_f13377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 43) = a (.wire 67 55) * a (.virt 13063) := by
  have c53256 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.1
  have c53257 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.1
  have c53258 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_856_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_10
  simp only [← c53256, ← c53257, ← c53258] at e_856_10
  have hr := e_856_10
  linear_combination hr

theorem publicBatchWrapper86_f13378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 47) = a (.wire 67 55) * a (.virt 13064) := by
  have c53259 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53260 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53261 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_11
  simp only [← c53259, ← c53260, ← c53261] at e_856_11
  have hr := e_856_11
  linear_combination hr

theorem publicBatchWrapper86_f13379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 51) = a (.wire 67 55) * a (.virt 13065) := by
  have c53262 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53263 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53264 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_12
  simp only [← c53262, ← c53263, ← c53264] at e_856_12
  have hr := e_856_12
  linear_combination hr

theorem publicBatchWrapper86_f13380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 55) = a (.wire 67 55) * a (.virt 13066) := by
  have c53265 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53266 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53267 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_13
  simp only [← c53265, ← c53266, ← c53267] at e_856_13
  have hr := e_856_13
  linear_combination hr

theorem publicBatchWrapper86_f13381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 59) = a (.wire 67 55) * a (.virt 13067) := by
  have c53268 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53269 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53270 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_14
  simp only [← c53268, ← c53269, ← c53270] at e_856_14
  have hr := e_856_14
  linear_combination hr

theorem publicBatchWrapper86_f13382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 63) = a (.wire 67 55) * a (.virt 13068) := by
  have c53271 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53272 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53273 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_15
  simp only [← c53271, ← c53272, ← c53273] at e_856_15
  have hr := e_856_15
  linear_combination hr

theorem publicBatchWrapper86_f13383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 67) = a (.wire 67 55) * a (.virt 13069) := by
  have c53274 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53275 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53276 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_16
  simp only [← c53274, ← c53275, ← c53276] at e_856_16
  have hr := e_856_16
  linear_combination hr

theorem publicBatchWrapper86_f13384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 71) = a (.wire 67 55) * a (.virt 13070) := by
  have c53277 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53278 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53279 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_856_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_17
  simp only [← c53277, ← c53278, ← c53279] at e_856_17
  have hr := e_856_17
  linear_combination hr

theorem publicBatchWrapper86_f13385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 75) = a (.wire 67 55) * a (.virt 13071) := by
  have c53280 := (publicBatchWrapper86_copies1665 a h).1
  have c53281 := (publicBatchWrapper86_copies1665 a h).2.1
  have c53282 := (publicBatchWrapper86_copies1665 a h).2.2.1
  have e_856_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_18
  simp only [← c53280, ← c53281, ← c53282] at e_856_18
  have hr := e_856_18
  linear_combination hr

theorem publicBatchWrapper86_f13386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 79) = a (.wire 67 55) * a (.virt 13072) := by
  have c53283 := (publicBatchWrapper86_copies1665 a h).2.2.2.1
  have c53284 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.1
  have c53285 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.1
  have e_856_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_19
  simp only [← c53283, ← c53284, ← c53285] at e_856_19
  have hr := e_856_19
  linear_combination hr

theorem publicBatchWrapper86_f13387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 3) = a (.wire 67 55) * a (.virt 13073) := by
  have c53286 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.1
  have c53287 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.1
  have c53288 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.1
  have e_857_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_0
  simp only [← c53286, ← c53287, ← c53288] at e_857_0
  have hr := e_857_0
  linear_combination hr

theorem publicBatchWrapper86_f13388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 7) = a (.wire 67 55) * a (.virt 13074) := by
  have c53289 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.1
  have c53290 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53291 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_1
  simp only [← c53289, ← c53290, ← c53291] at e_857_1
  have hr := e_857_1
  linear_combination hr

theorem publicBatchWrapper86_f13389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 11) = a (.wire 67 55) * a (.virt 13075) := by
  have c53292 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53293 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53294 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_2
  simp only [← c53292, ← c53293, ← c53294] at e_857_2
  have hr := e_857_2
  linear_combination hr

theorem publicBatchWrapper86_f13390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 15) = a (.wire 67 55) * a (.virt 13076) := by
  have c53295 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53296 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53297 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_3
  simp only [← c53295, ← c53296, ← c53297] at e_857_3
  have hr := e_857_3
  linear_combination hr

theorem publicBatchWrapper86_f13391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 19) = a (.wire 67 55) * a (.virt 13077) := by
  have c53298 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53299 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53300 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_4
  simp only [← c53298, ← c53299, ← c53300] at e_857_4
  have hr := e_857_4
  linear_combination hr

theorem publicBatchWrapper86_f13392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 23) = a (.wire 67 55) * a (.virt 13078) := by
  have c53301 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53302 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53303 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_5
  simp only [← c53301, ← c53302, ← c53303] at e_857_5
  have hr := e_857_5
  linear_combination hr

theorem publicBatchWrapper86_f13393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 27) = a (.wire 67 55) * a (.virt 13079) := by
  have c53304 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53305 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53306 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_6
  simp only [← c53304, ← c53305, ← c53306] at e_857_6
  have hr := e_857_6
  linear_combination hr

theorem publicBatchWrapper86_f13394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 31) = a (.wire 67 55) * a (.virt 13080) := by
  have c53307 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53308 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53309 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_7
  simp only [← c53307, ← c53308, ← c53309] at e_857_7
  have hr := e_857_7
  linear_combination hr

theorem publicBatchWrapper86_f13395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 35) = a (.wire 67 55) * a (.virt 13081) := by
  have c53310 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53311 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53312 := (publicBatchWrapper86_copies1666 a h).1
  have e_857_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_8
  simp only [← c53310, ← c53311, ← c53312] at e_857_8
  have hr := e_857_8
  linear_combination hr

theorem publicBatchWrapper86_f13396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 39) = a (.wire 67 55) * a (.virt 13082) := by
  have c53313 := (publicBatchWrapper86_copies1666 a h).2.1
  have c53314 := (publicBatchWrapper86_copies1666 a h).2.2.1
  have c53315 := (publicBatchWrapper86_copies1666 a h).2.2.2.1
  have e_857_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_9
  simp only [← c53313, ← c53314, ← c53315] at e_857_9
  have hr := e_857_9
  linear_combination hr

theorem publicBatchWrapper86_f13397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 43) = a (.wire 67 55) * a (.virt 13083) := by
  have c53316 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.1
  have c53317 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.1
  have c53318 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.1
  have e_857_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_10
  simp only [← c53316, ← c53317, ← c53318] at e_857_10
  have hr := e_857_10
  linear_combination hr

theorem publicBatchWrapper86_f13398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 47) = a (.wire 67 55) * a (.virt 13084) := by
  have c53319 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.1
  have c53320 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.1
  have c53321 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.1
  have e_857_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_11
  simp only [← c53319, ← c53320, ← c53321] at e_857_11
  have hr := e_857_11
  linear_combination hr

theorem publicBatchWrapper86_f13399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 51) = a (.wire 67 55) * a (.virt 13085) := by
  have c53322 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53323 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53324 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_12
  simp only [← c53322, ← c53323, ← c53324] at e_857_12
  have hr := e_857_12
  linear_combination hr

theorem publicBatchWrapper86_f13400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 55) = a (.wire 67 55) * a (.virt 13086) := by
  have c53325 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53326 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53327 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_13
  simp only [← c53325, ← c53326, ← c53327] at e_857_13
  have hr := e_857_13
  linear_combination hr

theorem publicBatchWrapper86_f13401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 59) = a (.wire 67 55) * a (.virt 13087) := by
  have c53328 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53329 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53330 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_14
  simp only [← c53328, ← c53329, ← c53330] at e_857_14
  have hr := e_857_14
  linear_combination hr

theorem publicBatchWrapper86_f13402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 63) = a (.wire 67 55) * a (.virt 13088) := by
  have c53331 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53332 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53333 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_15
  simp only [← c53331, ← c53332, ← c53333] at e_857_15
  have hr := e_857_15
  linear_combination hr

theorem publicBatchWrapper86_f13403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 67) = a (.wire 67 55) * a (.virt 13089) := by
  have c53334 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53335 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53336 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_16
  simp only [← c53334, ← c53335, ← c53336] at e_857_16
  have hr := e_857_16
  linear_combination hr

theorem publicBatchWrapper86_f13404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 71) = a (.wire 67 55) * a (.virt 13090) := by
  have c53337 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53338 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53339 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_17
  simp only [← c53337, ← c53338, ← c53339] at e_857_17
  have hr := e_857_17
  linear_combination hr

theorem publicBatchWrapper86_f13405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 75) = a (.wire 67 55) * a (.virt 13091) := by
  have c53340 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53341 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53342 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_18
  simp only [← c53340, ← c53341, ← c53342] at e_857_18
  have hr := e_857_18
  linear_combination hr

theorem publicBatchWrapper86_f13406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 79) = a (.wire 67 55) * a (.virt 13092) := by
  have c53343 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53344 := (publicBatchWrapper86_copies1667 a h).1
  have c53345 := (publicBatchWrapper86_copies1667 a h).2.1
  have e_857_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_19
  simp only [← c53343, ← c53344, ← c53345] at e_857_19
  have hr := e_857_19
  linear_combination hr

theorem publicBatchWrapper86_f13407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 3) = a (.wire 67 55) * a (.virt 13093) := by
  have c53346 := (publicBatchWrapper86_copies1667 a h).2.2.1
  have c53347 := (publicBatchWrapper86_copies1667 a h).2.2.2.1
  have c53348 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.1
  have e_858_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_0
  simp only [← c53346, ← c53347, ← c53348] at e_858_0
  have hr := e_858_0
  linear_combination hr

theorem publicBatchWrapper86_f13408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 7) = a (.wire 67 55) * a (.virt 13094) := by
  have c53349 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.1
  have c53350 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.1
  have c53351 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.1
  have e_858_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_1
  simp only [← c53349, ← c53350, ← c53351] at e_858_1
  have hr := e_858_1
  linear_combination hr

theorem publicBatchWrapper86_f13409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 11) = a (.wire 67 55) * a (.virt 13095) := by
  have c53352 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.1
  have c53353 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.1
  have c53354 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_858_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_2
  simp only [← c53352, ← c53353, ← c53354] at e_858_2
  have hr := e_858_2
  linear_combination hr

theorem publicBatchWrapper86_f13410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 15) = a (.wire 67 55) * a (.virt 13096) := by
  have c53355 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53356 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53357 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_3
  simp only [← c53355, ← c53356, ← c53357] at e_858_3
  have hr := e_858_3
  linear_combination hr

theorem publicBatchWrapper86_f13411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 19) = a (.wire 67 55) * a (.virt 13097) := by
  have c53358 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53359 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53360 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_4
  simp only [← c53358, ← c53359, ← c53360] at e_858_4
  have hr := e_858_4
  linear_combination hr

theorem publicBatchWrapper86_f13412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 23) = a (.wire 67 55) * a (.virt 13098) := by
  have c53361 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53362 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53363 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_5
  simp only [← c53361, ← c53362, ← c53363] at e_858_5
  have hr := e_858_5
  linear_combination hr

theorem publicBatchWrapper86_f13413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 27) = a (.wire 67 55) * a (.virt 13099) := by
  have c53364 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53365 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53366 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_6
  simp only [← c53364, ← c53365, ← c53366] at e_858_6
  have hr := e_858_6
  linear_combination hr

theorem publicBatchWrapper86_f13414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 31) = a (.wire 67 55) * a (.virt 13100) := by
  have c53367 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53368 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53369 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_7
  simp only [← c53367, ← c53368, ← c53369] at e_858_7
  have hr := e_858_7
  linear_combination hr

theorem publicBatchWrapper86_f13415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 35) = a (.wire 67 55) * a (.virt 13101) := by
  have c53370 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53371 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53372 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_8
  simp only [← c53370, ← c53371, ← c53372] at e_858_8
  have hr := e_858_8
  linear_combination hr

theorem publicBatchWrapper86_f13416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 39) = a (.wire 67 55) * a (.virt 13102) := by
  have c53373 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53374 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53375 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_858_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_9
  simp only [← c53373, ← c53374, ← c53375] at e_858_9
  have hr := e_858_9
  linear_combination hr

theorem publicBatchWrapper86_f13417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 43) = a (.wire 67 55) * a (.virt 13103) := by
  have c53376 := (publicBatchWrapper86_copies1668 a h).1
  have c53377 := (publicBatchWrapper86_copies1668 a h).2.1
  have c53378 := (publicBatchWrapper86_copies1668 a h).2.2.1
  have e_858_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_10
  simp only [← c53376, ← c53377, ← c53378] at e_858_10
  have hr := e_858_10
  linear_combination hr

theorem publicBatchWrapper86_f13418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 47) = a (.wire 67 55) * a (.virt 13104) := by
  have c53379 := (publicBatchWrapper86_copies1668 a h).2.2.2.1
  have c53380 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.1
  have c53381 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.1
  have e_858_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_11
  simp only [← c53379, ← c53380, ← c53381] at e_858_11
  have hr := e_858_11
  linear_combination hr

theorem publicBatchWrapper86_f13419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 51) = a (.wire 67 55) * a (.virt 13105) := by
  have c53382 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.1
  have c53383 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.1
  have c53384 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.1
  have e_858_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_12
  simp only [← c53382, ← c53383, ← c53384] at e_858_12
  have hr := e_858_12
  linear_combination hr

theorem publicBatchWrapper86_f13420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 55) = a (.wire 67 55) * a (.virt 13106) := by
  have c53385 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.1
  have c53386 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53387 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_13
  simp only [← c53385, ← c53386, ← c53387] at e_858_13
  have hr := e_858_13
  linear_combination hr

theorem publicBatchWrapper86_f13421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 59) = a (.wire 67 55) * a (.virt 13107) := by
  have c53388 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53389 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53390 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_14
  simp only [← c53388, ← c53389, ← c53390] at e_858_14
  have hr := e_858_14
  linear_combination hr

theorem publicBatchWrapper86_f13422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 63) = a (.wire 67 55) * a (.virt 13108) := by
  have c53391 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53392 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53393 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_15
  simp only [← c53391, ← c53392, ← c53393] at e_858_15
  have hr := e_858_15
  linear_combination hr

theorem publicBatchWrapper86_f13423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 67) = a (.wire 67 55) * a (.virt 13109) := by
  have c53394 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53395 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53396 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_16
  simp only [← c53394, ← c53395, ← c53396] at e_858_16
  have hr := e_858_16
  linear_combination hr

theorem publicBatchWrapper86_f13424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 71) = a (.wire 67 55) * a (.virt 13110) := by
  have c53397 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53398 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53399 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_17
  simp only [← c53397, ← c53398, ← c53399] at e_858_17
  have hr := e_858_17
  linear_combination hr

theorem publicBatchWrapper86_f13425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 75) = a (.wire 67 55) * a (.virt 13111) := by
  have c53400 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53401 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53402 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_18
  simp only [← c53400, ← c53401, ← c53402] at e_858_18
  have hr := e_858_18
  linear_combination hr

theorem publicBatchWrapper86_f13426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 79) = a (.wire 67 55) * a (.virt 13112) := by
  have c53403 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53404 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53405 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_19
  simp only [← c53403, ← c53404, ← c53405] at e_858_19
  have hr := e_858_19
  linear_combination hr

theorem publicBatchWrapper86_f13427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 3) = a (.wire 67 55) * a (.virt 13113) := by
  have c53406 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53407 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53408 := (publicBatchWrapper86_copies1669 a h).1
  have e_859_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_0
  simp only [← c53406, ← c53407, ← c53408] at e_859_0
  have hr := e_859_0
  linear_combination hr

theorem publicBatchWrapper86_f13428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 7) = a (.wire 67 55) * a (.virt 13114) := by
  have c53409 := (publicBatchWrapper86_copies1669 a h).2.1
  have c53410 := (publicBatchWrapper86_copies1669 a h).2.2.1
  have c53411 := (publicBatchWrapper86_copies1669 a h).2.2.2.1
  have e_859_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_1
  simp only [← c53409, ← c53410, ← c53411] at e_859_1
  have hr := e_859_1
  linear_combination hr

theorem publicBatchWrapper86_f13429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 11) = a (.wire 67 55) * a (.virt 13115) := by
  have c53412 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.1
  have c53413 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.1
  have c53414 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.1
  have e_859_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_2
  simp only [← c53412, ← c53413, ← c53414] at e_859_2
  have hr := e_859_2
  linear_combination hr

theorem publicBatchWrapper86_f13430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 15) = a (.wire 67 55) * a (.virt 13116) := by
  have c53415 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.1
  have c53416 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.1
  have c53417 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.1
  have e_859_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_3
  simp only [← c53415, ← c53416, ← c53417] at e_859_3
  have hr := e_859_3
  linear_combination hr

theorem publicBatchWrapper86_f13431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 19) = a (.wire 67 55) * a (.virt 13117) := by
  have c53418 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53419 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53420 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_4
  simp only [← c53418, ← c53419, ← c53420] at e_859_4
  have hr := e_859_4
  linear_combination hr

theorem publicBatchWrapper86_f13432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 23) = a (.wire 67 55) * a (.virt 13118) := by
  have c53421 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53422 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53423 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_5
  simp only [← c53421, ← c53422, ← c53423] at e_859_5
  have hr := e_859_5
  linear_combination hr

theorem publicBatchWrapper86_f13433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 27) = a (.wire 67 55) * a (.virt 13119) := by
  have c53424 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53425 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53426 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_6
  simp only [← c53424, ← c53425, ← c53426] at e_859_6
  have hr := e_859_6
  linear_combination hr

theorem publicBatchWrapper86_f13434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 31) = a (.wire 67 55) * a (.virt 13120) := by
  have c53427 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53428 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53429 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_7
  simp only [← c53427, ← c53428, ← c53429] at e_859_7
  have hr := e_859_7
  linear_combination hr

theorem publicBatchWrapper86_f13435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 35) = a (.wire 67 55) * a (.virt 13121) := by
  have c53430 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53431 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53432 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_8
  simp only [← c53430, ← c53431, ← c53432] at e_859_8
  have hr := e_859_8
  linear_combination hr

theorem publicBatchWrapper86_f13436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 39) = a (.wire 67 55) * a (.virt 13122) := by
  have c53433 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53434 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53435 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_9
  simp only [← c53433, ← c53434, ← c53435] at e_859_9
  have hr := e_859_9
  linear_combination hr

theorem publicBatchWrapper86_f13437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 43) = a (.wire 67 55) * a (.virt 13123) := by
  have c53436 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53437 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53438 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_10
  simp only [← c53436, ← c53437, ← c53438] at e_859_10
  have hr := e_859_10
  linear_combination hr

theorem publicBatchWrapper86_f13438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 47) = a (.wire 67 55) * a (.virt 13124) := by
  have c53439 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53440 := (publicBatchWrapper86_copies1670 a h).1
  have c53441 := (publicBatchWrapper86_copies1670 a h).2.1
  have e_859_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_11
  simp only [← c53439, ← c53440, ← c53441] at e_859_11
  have hr := e_859_11
  linear_combination hr

theorem publicBatchWrapper86_f13439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 51) = a (.wire 67 55) * a (.virt 13125) := by
  have c53442 := (publicBatchWrapper86_copies1670 a h).2.2.1
  have c53443 := (publicBatchWrapper86_copies1670 a h).2.2.2.1
  have c53444 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.1
  have e_859_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_12
  simp only [← c53442, ← c53443, ← c53444] at e_859_12
  have hr := e_859_12
  linear_combination hr

theorem publicBatchWrapper86_f13440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 55) = a (.wire 67 55) * a (.virt 13126) := by
  have c53445 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.1
  have c53446 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.1
  have c53447 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.1
  have e_859_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_13
  simp only [← c53445, ← c53446, ← c53447] at e_859_13
  have hr := e_859_13
  linear_combination hr

theorem publicBatchWrapper86_f13441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 59) = a (.wire 67 55) * a (.virt 13127) := by
  have c53448 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.1
  have c53449 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.1
  have c53450 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_859_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_14
  simp only [← c53448, ← c53449, ← c53450] at e_859_14
  have hr := e_859_14
  linear_combination hr

theorem publicBatchWrapper86_f13442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 63) = a (.wire 67 55) * a (.virt 13128) := by
  have c53451 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53452 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53453 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_15
  simp only [← c53451, ← c53452, ← c53453] at e_859_15
  have hr := e_859_15
  linear_combination hr

theorem publicBatchWrapper86_f13443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 67) = a (.wire 67 55) * a (.virt 13129) := by
  have c53454 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53455 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53456 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_16
  simp only [← c53454, ← c53455, ← c53456] at e_859_16
  have hr := e_859_16
  linear_combination hr

theorem publicBatchWrapper86_f13444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 71) = a (.wire 67 55) * a (.virt 13130) := by
  have c53457 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53458 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53459 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_17
  simp only [← c53457, ← c53458, ← c53459] at e_859_17
  have hr := e_859_17
  linear_combination hr

theorem publicBatchWrapper86_f13445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 75) = a (.wire 67 55) * a (.virt 13131) := by
  have c53460 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53461 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53462 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_18
  simp only [← c53460, ← c53461, ← c53462] at e_859_18
  have hr := e_859_18
  linear_combination hr

theorem publicBatchWrapper86_f13446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 79) = a (.wire 67 55) * a (.virt 13132) := by
  have c53463 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53464 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53465 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_19
  simp only [← c53463, ← c53464, ← c53465] at e_859_19
  have hr := e_859_19
  linear_combination hr

theorem publicBatchWrapper86_f13447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 3) = a (.wire 67 55) * a (.virt 13133) := by
  have c53466 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53467 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53468 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_0
  simp only [← c53466, ← c53467, ← c53468] at e_860_0
  have hr := e_860_0
  linear_combination hr

theorem publicBatchWrapper86_f13448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 7) = a (.wire 67 55) * a (.virt 13134) := by
  have c53469 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53470 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53471 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_860_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_1
  simp only [← c53469, ← c53470, ← c53471] at e_860_1
  have hr := e_860_1
  linear_combination hr

theorem publicBatchWrapper86_f13449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 11) = a (.wire 67 55) * a (.virt 13135) := by
  have c53472 := (publicBatchWrapper86_copies1671 a h).1
  have c53473 := (publicBatchWrapper86_copies1671 a h).2.1
  have c53474 := (publicBatchWrapper86_copies1671 a h).2.2.1
  have e_860_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_2
  simp only [← c53472, ← c53473, ← c53474] at e_860_2
  have hr := e_860_2
  linear_combination hr

theorem publicBatchWrapper86_f13450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 15) = a (.wire 67 55) * a (.virt 13136) := by
  have c53475 := (publicBatchWrapper86_copies1671 a h).2.2.2.1
  have c53476 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.1
  have c53477 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.1
  have e_860_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_3
  simp only [← c53475, ← c53476, ← c53477] at e_860_3
  have hr := e_860_3
  linear_combination hr

theorem publicBatchWrapper86_f13451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 19) = a (.wire 67 55) * a (.virt 13137) := by
  have c53478 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.1
  have c53479 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.1
  have c53480 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.1
  have e_860_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_4
  simp only [← c53478, ← c53479, ← c53480] at e_860_4
  have hr := e_860_4
  linear_combination hr

theorem publicBatchWrapper86_f13452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 23) = a (.wire 67 55) * a (.virt 13138) := by
  have c53481 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.1
  have c53482 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53483 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_5
  simp only [← c53481, ← c53482, ← c53483] at e_860_5
  have hr := e_860_5
  linear_combination hr

theorem publicBatchWrapper86_f13453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 27) = a (.wire 67 55) * a (.virt 13139) := by
  have c53484 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53485 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53486 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_6
  simp only [← c53484, ← c53485, ← c53486] at e_860_6
  have hr := e_860_6
  linear_combination hr

theorem publicBatchWrapper86_f13454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 31) = a (.wire 67 55) * a (.virt 13140) := by
  have c53487 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53488 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53489 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_7
  simp only [← c53487, ← c53488, ← c53489] at e_860_7
  have hr := e_860_7
  linear_combination hr

theorem publicBatchWrapper86_f13455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 35) = a (.wire 67 55) * a (.virt 13141) := by
  have c53490 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53491 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53492 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_8
  simp only [← c53490, ← c53491, ← c53492] at e_860_8
  have hr := e_860_8
  linear_combination hr

theorem publicBatchWrapper86_f13456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 39) = a (.wire 67 55) * a (.virt 13142) := by
  have c53493 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53494 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53495 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_9
  simp only [← c53493, ← c53494, ← c53495] at e_860_9
  have hr := e_860_9
  linear_combination hr

theorem publicBatchWrapper86_f13457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 43) = a (.wire 67 55) * a (.virt 13143) := by
  have c53496 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53497 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53498 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_10
  simp only [← c53496, ← c53497, ← c53498] at e_860_10
  have hr := e_860_10
  linear_combination hr

theorem publicBatchWrapper86_f13458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 47) = a (.wire 67 55) * a (.virt 13144) := by
  have c53499 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53500 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53501 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_11
  simp only [← c53499, ← c53500, ← c53501] at e_860_11
  have hr := e_860_11
  linear_combination hr

theorem publicBatchWrapper86_f13459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 51) = a (.wire 67 55) * a (.virt 13145) := by
  have c53502 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53503 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53504 := (publicBatchWrapper86_copies1672 a h).1
  have e_860_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_12
  simp only [← c53502, ← c53503, ← c53504] at e_860_12
  have hr := e_860_12
  linear_combination hr

theorem publicBatchWrapper86_f13460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 55) = a (.wire 67 55) * a (.virt 13146) := by
  have c53505 := (publicBatchWrapper86_copies1672 a h).2.1
  have c53506 := (publicBatchWrapper86_copies1672 a h).2.2.1
  have c53507 := (publicBatchWrapper86_copies1672 a h).2.2.2.1
  have e_860_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_13
  simp only [← c53505, ← c53506, ← c53507] at e_860_13
  have hr := e_860_13
  linear_combination hr

theorem publicBatchWrapper86_f13461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 59) = a (.wire 67 55) * a (.virt 13147) := by
  have c53508 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.1
  have c53509 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.1
  have c53510 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.1
  have e_860_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_14
  simp only [← c53508, ← c53509, ← c53510] at e_860_14
  have hr := e_860_14
  linear_combination hr

theorem publicBatchWrapper86_f13462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 63) = a (.wire 67 55) * a (.virt 13148) := by
  have c53511 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.1
  have c53512 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.1
  have c53513 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.1
  have e_860_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_15
  simp only [← c53511, ← c53512, ← c53513] at e_860_15
  have hr := e_860_15
  linear_combination hr

theorem publicBatchWrapper86_f13463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 67) = a (.wire 67 55) * a (.virt 13149) := by
  have c53514 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53515 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53516 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_16
  simp only [← c53514, ← c53515, ← c53516] at e_860_16
  have hr := e_860_16
  linear_combination hr

theorem publicBatchWrapper86_f13464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 71) = a (.wire 67 55) * a (.virt 13150) := by
  have c53517 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53518 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53519 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_17
  simp only [← c53517, ← c53518, ← c53519] at e_860_17
  have hr := e_860_17
  linear_combination hr

theorem publicBatchWrapper86_f13465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 75) = a (.wire 67 55) * a (.virt 13151) := by
  have c53520 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53521 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53522 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_18
  simp only [← c53520, ← c53521, ← c53522] at e_860_18
  have hr := e_860_18
  linear_combination hr

theorem publicBatchWrapper86_f13466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 79) = a (.wire 67 55) * a (.virt 13152) := by
  have c53523 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53524 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53525 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_19
  simp only [← c53523, ← c53524, ← c53525] at e_860_19
  have hr := e_860_19
  linear_combination hr

theorem publicBatchWrapper86_f13467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 3) = a (.wire 67 55) * a (.virt 13153) := by
  have c53526 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53527 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53528 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_0
  simp only [← c53526, ← c53527, ← c53528] at e_861_0
  have hr := e_861_0
  linear_combination hr

theorem publicBatchWrapper86_f13468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 7) = a (.wire 67 55) * a (.virt 13154) := by
  have c53529 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53530 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53531 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_1
  simp only [← c53529, ← c53530, ← c53531] at e_861_1
  have hr := e_861_1
  linear_combination hr

theorem publicBatchWrapper86_f13469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 11) = a (.wire 67 55) * a (.virt 13155) := by
  have c53532 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53533 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53534 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_2
  simp only [← c53532, ← c53533, ← c53534] at e_861_2
  have hr := e_861_2
  linear_combination hr

theorem publicBatchWrapper86_f13470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 15) = a (.wire 67 55) * a (.virt 13156) := by
  have c53535 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53536 := (publicBatchWrapper86_copies1673 a h).1
  have c53537 := (publicBatchWrapper86_copies1673 a h).2.1
  have e_861_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_3
  simp only [← c53535, ← c53536, ← c53537] at e_861_3
  have hr := e_861_3
  linear_combination hr

theorem publicBatchWrapper86_f13471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 19) = a (.wire 67 55) * a (.virt 13157) := by
  have c53538 := (publicBatchWrapper86_copies1673 a h).2.2.1
  have c53539 := (publicBatchWrapper86_copies1673 a h).2.2.2.1
  have c53540 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.1
  have e_861_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_4
  simp only [← c53538, ← c53539, ← c53540] at e_861_4
  have hr := e_861_4
  linear_combination hr

theorem publicBatchWrapper86_f13472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 23) = a (.wire 67 55) * a (.virt 13158) := by
  have c53541 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.1
  have c53542 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.1
  have c53543 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.1
  have e_861_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_5
  simp only [← c53541, ← c53542, ← c53543] at e_861_5
  have hr := e_861_5
  linear_combination hr

theorem publicBatchWrapper86_f13473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 27) = a (.wire 67 55) * a (.virt 13159) := by
  have c53544 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.1
  have c53545 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.1
  have c53546 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_861_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_6
  simp only [← c53544, ← c53545, ← c53546] at e_861_6
  have hr := e_861_6
  linear_combination hr

theorem publicBatchWrapper86_f13474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 31) = a (.wire 67 55) * a (.virt 13160) := by
  have c53547 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53548 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53549 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_7
  simp only [← c53547, ← c53548, ← c53549] at e_861_7
  have hr := e_861_7
  linear_combination hr

theorem publicBatchWrapper86_f13475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 35) = a (.wire 67 55) * a (.virt 13161) := by
  have c53550 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53551 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53552 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_8
  simp only [← c53550, ← c53551, ← c53552] at e_861_8
  have hr := e_861_8
  linear_combination hr

theorem publicBatchWrapper86_f13476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 39) = a (.wire 67 55) * a (.virt 13162) := by
  have c53553 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53554 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53555 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_9
  simp only [← c53553, ← c53554, ← c53555] at e_861_9
  have hr := e_861_9
  linear_combination hr

theorem publicBatchWrapper86_f13477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 43) = a (.wire 67 55) * a (.virt 13163) := by
  have c53556 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53557 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53558 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_10
  simp only [← c53556, ← c53557, ← c53558] at e_861_10
  have hr := e_861_10
  linear_combination hr

theorem publicBatchWrapper86_f13478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 47) = a (.wire 67 55) * a (.virt 13164) := by
  have c53559 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53560 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53561 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_11
  simp only [← c53559, ← c53560, ← c53561] at e_861_11
  have hr := e_861_11
  linear_combination hr

theorem publicBatchWrapper86_f13479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 51) = a (.wire 67 55) * a (.virt 13165) := by
  have c53562 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53563 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53564 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_12
  simp only [← c53562, ← c53563, ← c53564] at e_861_12
  have hr := e_861_12
  linear_combination hr

theorem publicBatchWrapper86_f13480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 55) = a (.wire 67 55) * a (.virt 13166) := by
  have c53565 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53566 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53567 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_861_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_13
  simp only [← c53565, ← c53566, ← c53567] at e_861_13
  have hr := e_861_13
  linear_combination hr

theorem publicBatchWrapper86_f13481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 59) = a (.wire 67 55) * a (.virt 13167) := by
  have c53568 := (publicBatchWrapper86_copies1674 a h).1
  have c53569 := (publicBatchWrapper86_copies1674 a h).2.1
  have c53570 := (publicBatchWrapper86_copies1674 a h).2.2.1
  have e_861_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_14
  simp only [← c53568, ← c53569, ← c53570] at e_861_14
  have hr := e_861_14
  linear_combination hr

theorem publicBatchWrapper86_f13482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 63) = a (.wire 67 55) * a (.virt 13168) := by
  have c53571 := (publicBatchWrapper86_copies1674 a h).2.2.2.1
  have c53572 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.1
  have c53573 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.1
  have e_861_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_15
  simp only [← c53571, ← c53572, ← c53573] at e_861_15
  have hr := e_861_15
  linear_combination hr

theorem publicBatchWrapper86_f13483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 67) = a (.wire 67 55) * a (.virt 13169) := by
  have c53574 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.1
  have c53575 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.1
  have c53576 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.1
  have e_861_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_16
  simp only [← c53574, ← c53575, ← c53576] at e_861_16
  have hr := e_861_16
  linear_combination hr

theorem publicBatchWrapper86_f13484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 71) = a (.wire 69 11) * a (.virt 13210) := by
  have c53577 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.1
  have c53578 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53579 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_17
  simp only [← c53577, ← c53578, ← c53579] at e_861_17
  have hr := e_861_17
  linear_combination hr

theorem publicBatchWrapper86_f13485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 75) = a (.wire 69 11) * a (.virt 13211) := by
  have c53580 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53581 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53582 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_18
  simp only [← c53580, ← c53581, ← c53582] at e_861_18
  have hr := e_861_18
  linear_combination hr

theorem publicBatchWrapper86_f13486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 79) = a (.wire 69 11) * a (.virt 13212) := by
  have c53583 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53584 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53585 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_19
  simp only [← c53583, ← c53584, ← c53585] at e_861_19
  have hr := e_861_19
  linear_combination hr

theorem publicBatchWrapper86_f13487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 3) = a (.wire 69 11) * a (.virt 13213) := by
  have c53586 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53587 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53588 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_0
  simp only [← c53586, ← c53587, ← c53588] at e_862_0
  have hr := e_862_0
  linear_combination hr

theorem publicBatchWrapper86_f13488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 7) = a (.wire 69 11) * a (.virt 13214) := by
  have c53589 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53590 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53591 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_1
  simp only [← c53589, ← c53590, ← c53591] at e_862_1
  have hr := e_862_1
  linear_combination hr

theorem publicBatchWrapper86_f13489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 11) = a (.wire 69 11) * a (.virt 13215) := by
  have c53592 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53593 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53594 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_2
  simp only [← c53592, ← c53593, ← c53594] at e_862_2
  have hr := e_862_2
  linear_combination hr

theorem publicBatchWrapper86_f13490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 15) = a (.wire 69 11) * a (.virt 13216) := by
  have c53595 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53596 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53597 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_3
  simp only [← c53595, ← c53596, ← c53597] at e_862_3
  have hr := e_862_3
  linear_combination hr

theorem publicBatchWrapper86_f13491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 19) = a (.wire 69 11) * a (.virt 13217) := by
  have c53598 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53599 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53600 := (publicBatchWrapper86_copies1675 a h).1
  have e_862_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_4
  simp only [← c53598, ← c53599, ← c53600] at e_862_4
  have hr := e_862_4
  linear_combination hr

theorem publicBatchWrapper86_f13492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 23) = a (.wire 69 11) * a (.virt 13218) := by
  have c53601 := (publicBatchWrapper86_copies1675 a h).2.1
  have c53602 := (publicBatchWrapper86_copies1675 a h).2.2.1
  have c53603 := (publicBatchWrapper86_copies1675 a h).2.2.2.1
  have e_862_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_5
  simp only [← c53601, ← c53602, ← c53603] at e_862_5
  have hr := e_862_5
  linear_combination hr

theorem publicBatchWrapper86_f13493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 27) = a (.wire 69 11) * a (.virt 13219) := by
  have c53604 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.1
  have c53605 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.1
  have c53606 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.1
  have e_862_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_6
  simp only [← c53604, ← c53605, ← c53606] at e_862_6
  have hr := e_862_6
  linear_combination hr

theorem publicBatchWrapper86_f13494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 31) = a (.wire 69 11) * a (.virt 13220) := by
  have c53607 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.1
  have c53608 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.1
  have c53609 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.1
  have e_862_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_7
  simp only [← c53607, ← c53608, ← c53609] at e_862_7
  have hr := e_862_7
  linear_combination hr

theorem publicBatchWrapper86_f13495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 35) = a (.wire 69 11) * a (.virt 13221) := by
  have c53610 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53611 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53612 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_8
  simp only [← c53610, ← c53611, ← c53612] at e_862_8
  have hr := e_862_8
  linear_combination hr

theorem publicBatchWrapper86_f13496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 39) = a (.wire 69 11) * a (.virt 13222) := by
  have c53613 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53614 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53615 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_9
  simp only [← c53613, ← c53614, ← c53615] at e_862_9
  have hr := e_862_9
  linear_combination hr

theorem publicBatchWrapper86_f13497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 43) = a (.wire 69 11) * a (.virt 13223) := by
  have c53616 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53617 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53618 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_10
  simp only [← c53616, ← c53617, ← c53618] at e_862_10
  have hr := e_862_10
  linear_combination hr

theorem publicBatchWrapper86_f13498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 47) = a (.wire 69 11) * a (.virt 13224) := by
  have c53619 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53620 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53621 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_11
  simp only [← c53619, ← c53620, ← c53621] at e_862_11
  have hr := e_862_11
  linear_combination hr

theorem publicBatchWrapper86_f13499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 51) = a (.wire 69 11) * a (.virt 13225) := by
  have c53622 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53623 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53624 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_12
  simp only [← c53622, ← c53623, ← c53624] at e_862_12
  have hr := e_862_12
  linear_combination hr

theorem publicBatchWrapper86_f13500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 55) = a (.wire 69 11) * a (.virt 13226) := by
  have c53625 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53626 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53627 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_13
  simp only [← c53625, ← c53626, ← c53627] at e_862_13
  have hr := e_862_13
  linear_combination hr

theorem publicBatchWrapper86_f13501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 59) = a (.wire 69 11) * a (.virt 13227) := by
  have c53628 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53629 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53630 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_14
  simp only [← c53628, ← c53629, ← c53630] at e_862_14
  have hr := e_862_14
  linear_combination hr

theorem publicBatchWrapper86_f13502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 63) = a (.wire 69 11) * a (.virt 13228) := by
  have c53631 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53632 := (publicBatchWrapper86_copies1676 a h).1
  have c53633 := (publicBatchWrapper86_copies1676 a h).2.1
  have e_862_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_15
  simp only [← c53631, ← c53632, ← c53633] at e_862_15
  have hr := e_862_15
  linear_combination hr

theorem publicBatchWrapper86_f13503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 67) = a (.wire 69 11) * a (.virt 13229) := by
  have c53634 := (publicBatchWrapper86_copies1676 a h).2.2.1
  have c53635 := (publicBatchWrapper86_copies1676 a h).2.2.2.1
  have c53636 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.1
  have e_862_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_16
  simp only [← c53634, ← c53635, ← c53636] at e_862_16
  have hr := e_862_16
  linear_combination hr

theorem publicBatchWrapper86_f13504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 71) = a (.wire 69 11) * a (.virt 13230) := by
  have c53637 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.1
  have c53638 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.1
  have c53639 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.1
  have e_862_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_17
  simp only [← c53637, ← c53638, ← c53639] at e_862_17
  have hr := e_862_17
  linear_combination hr

theorem publicBatchWrapper86_f13505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 75) = a (.wire 69 11) * a (.virt 13231) := by
  have c53640 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.1
  have c53641 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.1
  have c53642 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_862_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_18
  simp only [← c53640, ← c53641, ← c53642] at e_862_18
  have hr := e_862_18
  linear_combination hr

theorem publicBatchWrapper86_f13506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 79) = a (.wire 69 11) * a (.virt 13232) := by
  have c53643 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53644 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53645 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_19
  simp only [← c53643, ← c53644, ← c53645] at e_862_19
  have hr := e_862_19
  linear_combination hr

theorem publicBatchWrapper86_f13507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 3) = a (.wire 69 11) * a (.virt 13233) := by
  have c53646 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53647 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53648 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_0
  simp only [← c53646, ← c53647, ← c53648] at e_863_0
  have hr := e_863_0
  linear_combination hr

theorem publicBatchWrapper86_f13508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 7) = a (.wire 69 11) * a (.virt 13234) := by
  have c53649 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53650 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53651 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_1
  simp only [← c53649, ← c53650, ← c53651] at e_863_1
  have hr := e_863_1
  linear_combination hr

theorem publicBatchWrapper86_f13509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 11) = a (.wire 69 11) * a (.virt 13235) := by
  have c53652 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53653 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53654 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_2
  simp only [← c53652, ← c53653, ← c53654] at e_863_2
  have hr := e_863_2
  linear_combination hr

theorem publicBatchWrapper86_f13510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 15) = a (.wire 69 11) * a (.virt 13236) := by
  have c53655 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53656 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53657 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_3
  simp only [← c53655, ← c53656, ← c53657] at e_863_3
  have hr := e_863_3
  linear_combination hr

theorem publicBatchWrapper86_f13511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 19) = a (.wire 69 11) * a (.virt 13237) := by
  have c53658 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53659 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53660 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_4
  simp only [← c53658, ← c53659, ← c53660] at e_863_4
  have hr := e_863_4
  linear_combination hr

theorem publicBatchWrapper86_f13512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 23) = a (.wire 69 11) * a (.virt 13238) := by
  have c53661 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53662 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53663 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_863_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_5
  simp only [← c53661, ← c53662, ← c53663] at e_863_5
  have hr := e_863_5
  linear_combination hr

theorem publicBatchWrapper86_f13513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 27) = a (.wire 69 11) * a (.virt 13239) := by
  have c53664 := (publicBatchWrapper86_copies1677 a h).1
  have c53665 := (publicBatchWrapper86_copies1677 a h).2.1
  have c53666 := (publicBatchWrapper86_copies1677 a h).2.2.1
  have e_863_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_6
  simp only [← c53664, ← c53665, ← c53666] at e_863_6
  have hr := e_863_6
  linear_combination hr

theorem publicBatchWrapper86_f13514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 31) = a (.wire 69 11) * a (.virt 13240) := by
  have c53667 := (publicBatchWrapper86_copies1677 a h).2.2.2.1
  have c53668 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.1
  have c53669 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.1
  have e_863_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_7
  simp only [← c53667, ← c53668, ← c53669] at e_863_7
  have hr := e_863_7
  linear_combination hr

theorem publicBatchWrapper86_f13515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 35) = a (.wire 69 11) * a (.virt 13241) := by
  have c53670 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.1
  have c53671 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.1
  have c53672 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.1
  have e_863_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_8
  simp only [← c53670, ← c53671, ← c53672] at e_863_8
  have hr := e_863_8
  linear_combination hr

theorem publicBatchWrapper86_f13516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 39) = a (.wire 69 11) * a (.virt 13242) := by
  have c53673 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.1
  have c53674 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53675 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_9
  simp only [← c53673, ← c53674, ← c53675] at e_863_9
  have hr := e_863_9
  linear_combination hr

theorem publicBatchWrapper86_f13517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 43) = a (.wire 69 11) * a (.virt 13243) := by
  have c53676 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53677 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53678 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_10
  simp only [← c53676, ← c53677, ← c53678] at e_863_10
  have hr := e_863_10
  linear_combination hr

theorem publicBatchWrapper86_f13518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 47) = a (.wire 69 11) * a (.virt 13244) := by
  have c53679 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53680 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53681 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_11
  simp only [← c53679, ← c53680, ← c53681] at e_863_11
  have hr := e_863_11
  linear_combination hr

theorem publicBatchWrapper86_f13519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 51) = a (.wire 69 11) * a (.virt 13245) := by
  have c53682 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53683 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53684 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_12
  simp only [← c53682, ← c53683, ← c53684] at e_863_12
  have hr := e_863_12
  linear_combination hr

theorem publicBatchWrapper86_f13520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 55) = a (.wire 69 11) * a (.virt 13246) := by
  have c53685 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53686 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53687 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_13
  simp only [← c53685, ← c53686, ← c53687] at e_863_13
  have hr := e_863_13
  linear_combination hr

theorem publicBatchWrapper86_f13521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 59) = a (.wire 69 11) * a (.virt 13247) := by
  have c53688 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53689 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53690 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_14
  simp only [← c53688, ← c53689, ← c53690] at e_863_14
  have hr := e_863_14
  linear_combination hr

theorem publicBatchWrapper86_f13522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 63) = a (.wire 69 11) * a (.virt 13248) := by
  have c53691 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53692 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53693 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_15
  simp only [← c53691, ← c53692, ← c53693] at e_863_15
  have hr := e_863_15
  linear_combination hr

theorem publicBatchWrapper86_f13523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 67) = a (.wire 69 11) * a (.virt 13249) := by
  have c53694 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53695 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53696 := (publicBatchWrapper86_copies1678 a h).1
  have e_863_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_16
  simp only [← c53694, ← c53695, ← c53696] at e_863_16
  have hr := e_863_16
  linear_combination hr

theorem publicBatchWrapper86_f13524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 71) = a (.wire 69 11) * a (.virt 13250) := by
  have c53697 := (publicBatchWrapper86_copies1678 a h).2.1
  have c53698 := (publicBatchWrapper86_copies1678 a h).2.2.1
  have c53699 := (publicBatchWrapper86_copies1678 a h).2.2.2.1
  have e_863_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_17
  simp only [← c53697, ← c53698, ← c53699] at e_863_17
  have hr := e_863_17
  linear_combination hr

theorem publicBatchWrapper86_f13525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 75) = a (.wire 69 11) * a (.virt 13251) := by
  have c53700 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.1
  have c53701 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.1
  have c53702 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.1
  have e_863_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_18
  simp only [← c53700, ← c53701, ← c53702] at e_863_18
  have hr := e_863_18
  linear_combination hr

theorem publicBatchWrapper86_f13526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 79) = a (.wire 69 11) * a (.virt 13252) := by
  have c53703 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.1
  have c53704 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.1
  have c53705 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.1
  have e_863_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_19
  simp only [← c53703, ← c53704, ← c53705] at e_863_19
  have hr := e_863_19
  linear_combination hr

theorem publicBatchWrapper86_f13527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 3) = a (.wire 69 11) * a (.virt 13253) := by
  have c53706 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53707 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53708 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_0
  simp only [← c53706, ← c53707, ← c53708] at e_864_0
  have hr := e_864_0
  linear_combination hr

theorem publicBatchWrapper86_f13528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 7) = a (.wire 69 11) * a (.virt 13254) := by
  have c53709 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53710 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53711 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_1
  simp only [← c53709, ← c53710, ← c53711] at e_864_1
  have hr := e_864_1
  linear_combination hr

theorem publicBatchWrapper86_f13529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 11) = a (.wire 69 11) * a (.virt 13255) := by
  have c53712 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53713 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53714 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_2
  simp only [← c53712, ← c53713, ← c53714] at e_864_2
  have hr := e_864_2
  linear_combination hr

theorem publicBatchWrapper86_f13530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 15) = a (.wire 69 11) * a (.virt 13256) := by
  have c53715 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53716 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53717 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_3
  simp only [← c53715, ← c53716, ← c53717] at e_864_3
  have hr := e_864_3
  linear_combination hr

theorem publicBatchWrapper86_f13531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 19) = a (.wire 69 11) * a (.virt 13257) := by
  have c53718 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53719 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53720 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_4
  simp only [← c53718, ← c53719, ← c53720] at e_864_4
  have hr := e_864_4
  linear_combination hr

theorem publicBatchWrapper86_f13532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 23) = a (.wire 69 11) * a (.virt 13258) := by
  have c53721 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53722 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53723 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_5
  simp only [← c53721, ← c53722, ← c53723] at e_864_5
  have hr := e_864_5
  linear_combination hr

theorem publicBatchWrapper86_f13533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 27) = a (.wire 69 11) * a (.virt 13259) := by
  have c53724 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53725 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53726 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_6
  simp only [← c53724, ← c53725, ← c53726] at e_864_6
  have hr := e_864_6
  linear_combination hr

theorem publicBatchWrapper86_f13534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 31) = a (.wire 69 11) * a (.virt 13260) := by
  have c53727 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53728 := (publicBatchWrapper86_copies1679 a h).1
  have c53729 := (publicBatchWrapper86_copies1679 a h).2.1
  have e_864_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_7
  simp only [← c53727, ← c53728, ← c53729] at e_864_7
  have hr := e_864_7
  linear_combination hr

theorem publicBatchWrapper86_f13535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 35) = a (.wire 69 11) * a (.virt 13261) := by
  have c53730 := (publicBatchWrapper86_copies1679 a h).2.2.1
  have c53731 := (publicBatchWrapper86_copies1679 a h).2.2.2.1
  have c53732 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.1
  have e_864_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_8
  simp only [← c53730, ← c53731, ← c53732] at e_864_8
  have hr := e_864_8
  linear_combination hr

theorem publicBatchWrapper86_f13536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 39) = a (.wire 69 11) * a (.virt 13262) := by
  have c53733 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.1
  have c53734 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.1
  have c53735 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.1
  have e_864_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_9
  simp only [← c53733, ← c53734, ← c53735] at e_864_9
  have hr := e_864_9
  linear_combination hr

theorem publicBatchWrapper86_f13537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 43) = a (.wire 69 11) * a (.virt 13263) := by
  have c53736 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.1
  have c53737 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.1
  have c53738 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_864_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_10
  simp only [← c53736, ← c53737, ← c53738] at e_864_10
  have hr := e_864_10
  linear_combination hr

theorem publicBatchWrapper86_f13538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 47) = a (.wire 69 11) * a (.virt 13264) := by
  have c53739 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53740 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53741 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_11
  simp only [← c53739, ← c53740, ← c53741] at e_864_11
  have hr := e_864_11
  linear_combination hr

theorem publicBatchWrapper86_f13539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 51) = a (.wire 69 11) * a (.virt 13265) := by
  have c53742 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53743 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53744 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_12
  simp only [← c53742, ← c53743, ← c53744] at e_864_12
  have hr := e_864_12
  linear_combination hr

theorem publicBatchWrapper86_f13540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 55) = a (.wire 69 11) * a (.virt 13266) := by
  have c53745 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53746 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53747 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_13
  simp only [← c53745, ← c53746, ← c53747] at e_864_13
  have hr := e_864_13
  linear_combination hr

theorem publicBatchWrapper86_f13541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 59) = a (.wire 69 11) * a (.virt 13267) := by
  have c53748 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53749 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53750 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_14
  simp only [← c53748, ← c53749, ← c53750] at e_864_14
  have hr := e_864_14
  linear_combination hr

theorem publicBatchWrapper86_f13542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 63) = a (.wire 69 11) * a (.virt 13268) := by
  have c53751 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53752 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53753 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_15
  simp only [← c53751, ← c53752, ← c53753] at e_864_15
  have hr := e_864_15
  linear_combination hr

theorem publicBatchWrapper86_f13543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 67) = a (.wire 69 11) * a (.virt 13269) := by
  have c53754 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53755 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53756 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_16
  simp only [← c53754, ← c53755, ← c53756] at e_864_16
  have hr := e_864_16
  linear_combination hr

theorem publicBatchWrapper86_f13544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 71) = a (.wire 69 11) * a (.virt 13270) := by
  have c53757 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53758 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53759 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_864_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_17
  simp only [← c53757, ← c53758, ← c53759] at e_864_17
  have hr := e_864_17
  linear_combination hr

theorem publicBatchWrapper86_f13545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 75) = a (.wire 69 11) * a (.virt 13271) := by
  have c53760 := (publicBatchWrapper86_copies1680 a h).1
  have c53761 := (publicBatchWrapper86_copies1680 a h).2.1
  have c53762 := (publicBatchWrapper86_copies1680 a h).2.2.1
  have e_864_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_18
  simp only [← c53760, ← c53761, ← c53762] at e_864_18
  have hr := e_864_18
  linear_combination hr

theorem publicBatchWrapper86_f13546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 79) = a (.wire 69 11) * a (.virt 13272) := by
  have c53763 := (publicBatchWrapper86_copies1680 a h).2.2.2.1
  have c53764 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.1
  have c53765 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.1
  have e_864_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_19
  simp only [← c53763, ← c53764, ← c53765] at e_864_19
  have hr := e_864_19
  linear_combination hr

theorem publicBatchWrapper86_f13547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 3) = a (.wire 69 11) * a (.virt 13273) := by
  have c53766 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.1
  have c53767 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.1
  have c53768 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.1
  have e_865_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_0
  simp only [← c53766, ← c53767, ← c53768] at e_865_0
  have hr := e_865_0
  linear_combination hr

theorem publicBatchWrapper86_f13548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 7) = a (.wire 69 11) * a (.virt 13274) := by
  have c53769 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.1
  have c53770 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53771 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_1
  simp only [← c53769, ← c53770, ← c53771] at e_865_1
  have hr := e_865_1
  linear_combination hr

theorem publicBatchWrapper86_f13549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 11) = a (.wire 69 11) * a (.virt 13275) := by
  have c53772 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53773 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53774 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_2
  simp only [← c53772, ← c53773, ← c53774] at e_865_2
  have hr := e_865_2
  linear_combination hr

theorem publicBatchWrapper86_f13550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 15) = a (.wire 69 11) * a (.virt 13276) := by
  have c53775 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53776 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53777 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_3
  simp only [← c53775, ← c53776, ← c53777] at e_865_3
  have hr := e_865_3
  linear_combination hr

theorem publicBatchWrapper86_f13551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 19) = a (.wire 69 11) * a (.virt 13277) := by
  have c53778 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53779 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53780 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_4
  simp only [← c53778, ← c53779, ← c53780] at e_865_4
  have hr := e_865_4
  linear_combination hr

theorem publicBatchWrapper86_f13552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 23) = a (.wire 69 11) * a (.virt 13278) := by
  have c53781 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53782 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53783 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_5
  simp only [← c53781, ← c53782, ← c53783] at e_865_5
  have hr := e_865_5
  linear_combination hr

theorem publicBatchWrapper86_f13553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 27) = a (.wire 69 11) * a (.virt 13279) := by
  have c53784 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53785 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53786 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_6
  simp only [← c53784, ← c53785, ← c53786] at e_865_6
  have hr := e_865_6
  linear_combination hr

theorem publicBatchWrapper86_f13554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 31) = a (.wire 69 11) * a (.virt 13280) := by
  have c53787 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53788 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53789 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_7
  simp only [← c53787, ← c53788, ← c53789] at e_865_7
  have hr := e_865_7
  linear_combination hr

theorem publicBatchWrapper86_f13555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 35) = a (.wire 69 11) * a (.virt 13281) := by
  have c53790 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53791 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53792 := (publicBatchWrapper86_copies1681 a h).1
  have e_865_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_8
  simp only [← c53790, ← c53791, ← c53792] at e_865_8
  have hr := e_865_8
  linear_combination hr

theorem publicBatchWrapper86_f13556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 39) = a (.wire 69 11) * a (.virt 13282) := by
  have c53793 := (publicBatchWrapper86_copies1681 a h).2.1
  have c53794 := (publicBatchWrapper86_copies1681 a h).2.2.1
  have c53795 := (publicBatchWrapper86_copies1681 a h).2.2.2.1
  have e_865_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_9
  simp only [← c53793, ← c53794, ← c53795] at e_865_9
  have hr := e_865_9
  linear_combination hr

theorem publicBatchWrapper86_f13557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 43) = a (.wire 69 11) * a (.virt 13283) := by
  have c53796 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.1
  have c53797 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.1
  have c53798 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.1
  have e_865_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_10
  simp only [← c53796, ← c53797, ← c53798] at e_865_10
  have hr := e_865_10
  linear_combination hr

theorem publicBatchWrapper86_f13558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 47) = a (.wire 69 11) * a (.virt 13284) := by
  have c53799 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.1
  have c53800 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.1
  have c53801 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.1
  have e_865_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_11
  simp only [← c53799, ← c53800, ← c53801] at e_865_11
  have hr := e_865_11
  linear_combination hr

theorem publicBatchWrapper86_f13559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 51) = a (.wire 69 11) * a (.virt 13285) := by
  have c53802 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53803 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53804 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_12
  simp only [← c53802, ← c53803, ← c53804] at e_865_12
  have hr := e_865_12
  linear_combination hr

theorem publicBatchWrapper86_f13560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 55) = a (.wire 69 11) * a (.virt 13286) := by
  have c53805 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53806 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53807 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_13
  simp only [← c53805, ← c53806, ← c53807] at e_865_13
  have hr := e_865_13
  linear_combination hr

theorem publicBatchWrapper86_f13561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 59) = a (.wire 69 11) * a (.virt 13287) := by
  have c53808 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53809 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53810 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_14
  simp only [← c53808, ← c53809, ← c53810] at e_865_14
  have hr := e_865_14
  linear_combination hr

theorem publicBatchWrapper86_f13562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 63) = a (.wire 69 11) * a (.virt 13288) := by
  have c53811 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53812 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53813 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_15
  simp only [← c53811, ← c53812, ← c53813] at e_865_15
  have hr := e_865_15
  linear_combination hr

theorem publicBatchWrapper86_f13563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 67) = a (.wire 69 11) * a (.virt 13289) := by
  have c53814 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53815 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53816 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_16
  simp only [← c53814, ← c53815, ← c53816] at e_865_16
  have hr := e_865_16
  linear_combination hr

theorem publicBatchWrapper86_f13564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 71) = a (.wire 69 11) * a (.virt 13290) := by
  have c53817 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53818 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53819 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_17
  simp only [← c53817, ← c53818, ← c53819] at e_865_17
  have hr := e_865_17
  linear_combination hr

theorem publicBatchWrapper86_f13565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 75) = a (.wire 69 11) * a (.virt 13291) := by
  have c53820 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53821 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53822 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_18
  simp only [← c53820, ← c53821, ← c53822] at e_865_18
  have hr := e_865_18
  linear_combination hr

theorem publicBatchWrapper86_f13566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 79) = a (.wire 69 11) * a (.virt 13292) := by
  have c53823 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53824 := (publicBatchWrapper86_copies1682 a h).1
  have c53825 := (publicBatchWrapper86_copies1682 a h).2.1
  have e_865_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_19
  simp only [← c53823, ← c53824, ← c53825] at e_865_19
  have hr := e_865_19
  linear_combination hr

theorem publicBatchWrapper86_f13567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 3) = a (.wire 69 11) * a (.virt 13293) := by
  have c53826 := (publicBatchWrapper86_copies1682 a h).2.2.1
  have c53827 := (publicBatchWrapper86_copies1682 a h).2.2.2.1
  have c53828 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.1
  have e_866_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_0
  simp only [← c53826, ← c53827, ← c53828] at e_866_0
  have hr := e_866_0
  linear_combination hr

theorem publicBatchWrapper86_f13568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 7) = a (.wire 69 11) * a (.virt 13294) := by
  have c53829 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.1
  have c53830 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.1
  have c53831 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.1
  have e_866_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_1
  simp only [← c53829, ← c53830, ← c53831] at e_866_1
  have hr := e_866_1
  linear_combination hr

theorem publicBatchWrapper86_f13569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 11) = a (.wire 69 11) * a (.virt 13295) := by
  have c53832 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.1
  have c53833 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.1
  have c53834 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_866_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_2
  simp only [← c53832, ← c53833, ← c53834] at e_866_2
  have hr := e_866_2
  linear_combination hr

theorem publicBatchWrapper86_f13570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 15) = a (.wire 69 11) * a (.virt 13296) := by
  have c53835 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53836 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53837 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_3
  simp only [← c53835, ← c53836, ← c53837] at e_866_3
  have hr := e_866_3
  linear_combination hr

theorem publicBatchWrapper86_f13571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 19) = a (.wire 69 11) * a (.virt 13297) := by
  have c53838 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53839 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53840 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_4
  simp only [← c53838, ← c53839, ← c53840] at e_866_4
  have hr := e_866_4
  linear_combination hr

theorem publicBatchWrapper86_f13572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 23) = a (.wire 69 11) * a (.virt 13298) := by
  have c53841 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53842 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53843 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_5
  simp only [← c53841, ← c53842, ← c53843] at e_866_5
  have hr := e_866_5
  linear_combination hr

theorem publicBatchWrapper86_f13573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 27) = a (.wire 69 11) * a (.virt 13299) := by
  have c53844 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53845 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53846 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_6
  simp only [← c53844, ← c53845, ← c53846] at e_866_6
  have hr := e_866_6
  linear_combination hr

theorem publicBatchWrapper86_f13574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 31) = a (.wire 69 11) * a (.virt 13300) := by
  have c53847 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53848 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53849 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_7
  simp only [← c53847, ← c53848, ← c53849] at e_866_7
  have hr := e_866_7
  linear_combination hr

theorem publicBatchWrapper86_f13575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 35) = a (.wire 69 11) * a (.virt 13301) := by
  have c53850 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53851 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53852 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_8
  simp only [← c53850, ← c53851, ← c53852] at e_866_8
  have hr := e_866_8
  linear_combination hr

theorem publicBatchWrapper86_f13576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 39) = a (.wire 69 11) * a (.virt 13302) := by
  have c53853 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53854 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53855 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_866_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_9
  simp only [← c53853, ← c53854, ← c53855] at e_866_9
  have hr := e_866_9
  linear_combination hr

theorem publicBatchWrapper86_f13577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 43) = a (.wire 69 11) * a (.virt 13303) := by
  have c53856 := (publicBatchWrapper86_copies1683 a h).1
  have c53857 := (publicBatchWrapper86_copies1683 a h).2.1
  have c53858 := (publicBatchWrapper86_copies1683 a h).2.2.1
  have e_866_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_10
  simp only [← c53856, ← c53857, ← c53858] at e_866_10
  have hr := e_866_10
  linear_combination hr

theorem publicBatchWrapper86_f13578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 47) = a (.wire 69 11) * a (.virt 13304) := by
  have c53859 := (publicBatchWrapper86_copies1683 a h).2.2.2.1
  have c53860 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.1
  have c53861 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.1
  have e_866_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_11
  simp only [← c53859, ← c53860, ← c53861] at e_866_11
  have hr := e_866_11
  linear_combination hr

theorem publicBatchWrapper86_f13579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 51) = a (.wire 69 11) * a (.virt 13305) := by
  have c53862 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.1
  have c53863 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.1
  have c53864 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.1
  have e_866_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_12
  simp only [← c53862, ← c53863, ← c53864] at e_866_12
  have hr := e_866_12
  linear_combination hr

theorem publicBatchWrapper86_f13580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 55) = a (.wire 69 11) * a (.virt 13306) := by
  have c53865 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.1
  have c53866 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53867 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_13
  simp only [← c53865, ← c53866, ← c53867] at e_866_13
  have hr := e_866_13
  linear_combination hr

theorem publicBatchWrapper86_f13581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 59) = a (.wire 69 11) * a (.virt 13307) := by
  have c53868 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53869 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53870 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_14
  simp only [← c53868, ← c53869, ← c53870] at e_866_14
  have hr := e_866_14
  linear_combination hr

theorem publicBatchWrapper86_f13582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 63) = a (.wire 69 11) * a (.virt 13308) := by
  have c53871 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53872 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53873 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_15
  simp only [← c53871, ← c53872, ← c53873] at e_866_15
  have hr := e_866_15
  linear_combination hr

theorem publicBatchWrapper86_f13583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 67) = a (.wire 69 11) * a (.virt 13309) := by
  have c53874 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53875 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53876 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_16
  simp only [← c53874, ← c53875, ← c53876] at e_866_16
  have hr := e_866_16
  linear_combination hr

theorem publicBatchWrapper86_f13584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 71) = a (.wire 69 11) * a (.virt 13310) := by
  have c53877 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53878 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53879 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_17
  simp only [← c53877, ← c53878, ← c53879] at e_866_17
  have hr := e_866_17
  linear_combination hr

theorem publicBatchWrapper86_f13585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 75) = a (.wire 69 11) * a (.virt 13311) := by
  have c53880 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53881 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53882 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_18
  simp only [← c53880, ← c53881, ← c53882] at e_866_18
  have hr := e_866_18
  linear_combination hr

theorem publicBatchWrapper86_f13586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 79) = a (.wire 69 11) * a (.virt 13312) := by
  have c53883 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53884 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53885 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_19
  simp only [← c53883, ← c53884, ← c53885] at e_866_19
  have hr := e_866_19
  linear_combination hr

theorem publicBatchWrapper86_f13587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 3) = a (.wire 69 11) * a (.virt 13313) := by
  have c53886 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53887 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53888 := (publicBatchWrapper86_copies1684 a h).1
  have e_867_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_0
  simp only [← c53886, ← c53887, ← c53888] at e_867_0
  have hr := e_867_0
  linear_combination hr

theorem publicBatchWrapper86_f13588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 7) = a (.wire 69 11) * a (.virt 13314) := by
  have c53889 := (publicBatchWrapper86_copies1684 a h).2.1
  have c53890 := (publicBatchWrapper86_copies1684 a h).2.2.1
  have c53891 := (publicBatchWrapper86_copies1684 a h).2.2.2.1
  have e_867_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_1
  simp only [← c53889, ← c53890, ← c53891] at e_867_1
  have hr := e_867_1
  linear_combination hr

theorem publicBatchWrapper86_f13589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 11) = a (.wire 69 11) * a (.virt 13315) := by
  have c53892 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.1
  have c53893 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.1
  have c53894 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.1
  have e_867_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_2
  simp only [← c53892, ← c53893, ← c53894] at e_867_2
  have hr := e_867_2
  linear_combination hr

theorem publicBatchWrapper86_f13590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 15) = a (.wire 69 11) * a (.virt 13316) := by
  have c53895 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.1
  have c53896 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.1
  have c53897 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.1
  have e_867_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_3
  simp only [← c53895, ← c53896, ← c53897] at e_867_3
  have hr := e_867_3
  linear_combination hr

theorem publicBatchWrapper86_f13591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 19) = a (.wire 69 11) * a (.virt 13317) := by
  have c53898 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53899 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53900 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_4
  simp only [← c53898, ← c53899, ← c53900] at e_867_4
  have hr := e_867_4
  linear_combination hr

theorem publicBatchWrapper86_f13592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 23) = a (.wire 69 11) * a (.virt 13318) := by
  have c53901 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53902 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53903 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_5
  simp only [← c53901, ← c53902, ← c53903] at e_867_5
  have hr := e_867_5
  linear_combination hr

theorem publicBatchWrapper86_f13593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 27) = a (.wire 69 11) * a (.virt 13319) := by
  have c53904 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53905 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53906 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_6
  simp only [← c53904, ← c53905, ← c53906] at e_867_6
  have hr := e_867_6
  linear_combination hr

theorem publicBatchWrapper86_f13594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 31) = a (.wire 69 11) * a (.virt 13320) := by
  have c53907 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53908 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53909 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_7
  simp only [← c53907, ← c53908, ← c53909] at e_867_7
  have hr := e_867_7
  linear_combination hr

theorem publicBatchWrapper86_f13595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 35) = a (.wire 69 11) * a (.virt 13321) := by
  have c53910 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53911 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53912 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_8
  simp only [← c53910, ← c53911, ← c53912] at e_867_8
  have hr := e_867_8
  linear_combination hr

theorem publicBatchWrapper86_f13596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 39) = a (.wire 69 11) * a (.virt 13322) := by
  have c53913 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53914 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53915 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_9
  simp only [← c53913, ← c53914, ← c53915] at e_867_9
  have hr := e_867_9
  linear_combination hr

theorem publicBatchWrapper86_f13597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 43) = a (.wire 69 11) * a (.virt 13323) := by
  have c53916 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53917 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53918 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_10
  simp only [← c53916, ← c53917, ← c53918] at e_867_10
  have hr := e_867_10
  linear_combination hr

theorem publicBatchWrapper86_f13598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 47) = a (.wire 69 11) * a (.virt 13324) := by
  have c53919 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53920 := (publicBatchWrapper86_copies1685 a h).1
  have c53921 := (publicBatchWrapper86_copies1685 a h).2.1
  have e_867_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_11
  simp only [← c53919, ← c53920, ← c53921] at e_867_11
  have hr := e_867_11
  linear_combination hr

theorem publicBatchWrapper86_f13599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 51) = a (.wire 69 11) * a (.virt 13325) := by
  have c53922 := (publicBatchWrapper86_copies1685 a h).2.2.1
  have c53923 := (publicBatchWrapper86_copies1685 a h).2.2.2.1
  have c53924 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.1
  have e_867_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_12
  simp only [← c53922, ← c53923, ← c53924] at e_867_12
  have hr := e_867_12
  linear_combination hr

theorem publicBatchWrapper86_f13600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 55) = a (.wire 69 11) * a (.virt 13326) := by
  have c53925 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.1
  have c53926 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.1
  have c53927 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.1
  have e_867_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_13
  simp only [← c53925, ← c53926, ← c53927] at e_867_13
  have hr := e_867_13
  linear_combination hr

theorem publicBatchWrapper86_f13601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 59) = a (.wire 69 11) * a (.virt 13327) := by
  have c53928 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.1
  have c53929 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.1
  have c53930 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_867_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_14
  simp only [← c53928, ← c53929, ← c53930] at e_867_14
  have hr := e_867_14
  linear_combination hr

theorem publicBatchWrapper86_f13602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 63) = a (.wire 69 11) * a (.virt 13328) := by
  have c53931 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53932 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53933 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_15
  simp only [← c53931, ← c53932, ← c53933] at e_867_15
  have hr := e_867_15
  linear_combination hr

theorem publicBatchWrapper86_f13603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 67) = a (.wire 69 11) * a (.virt 13329) := by
  have c53934 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53935 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53936 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_16
  simp only [← c53934, ← c53935, ← c53936] at e_867_16
  have hr := e_867_16
  linear_combination hr

theorem publicBatchWrapper86_f13604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 71) = a (.wire 69 11) * a (.virt 13330) := by
  have c53937 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53938 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53939 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_17
  simp only [← c53937, ← c53938, ← c53939] at e_867_17
  have hr := e_867_17
  linear_combination hr

theorem publicBatchWrapper86_f13605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 75) = a (.wire 69 11) * a (.virt 13331) := by
  have c53940 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53941 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53942 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_18
  simp only [← c53940, ← c53941, ← c53942] at e_867_18
  have hr := e_867_18
  linear_combination hr

theorem publicBatchWrapper86_f13606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 79) = a (.wire 69 11) * a (.virt 13332) := by
  have c53943 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53944 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53945 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_19
  simp only [← c53943, ← c53944, ← c53945] at e_867_19
  have hr := e_867_19
  linear_combination hr

theorem publicBatchWrapper86_f13607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 3) = a (.wire 69 11) * a (.virt 13333) := by
  have c53946 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53947 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53948 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_0
  simp only [← c53946, ← c53947, ← c53948] at e_868_0
  have hr := e_868_0
  linear_combination hr

theorem publicBatchWrapper86_f13608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 7) = a (.wire 69 11) * a (.virt 13334) := by
  have c53949 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53950 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53951 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_868_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_1
  simp only [← c53949, ← c53950, ← c53951] at e_868_1
  have hr := e_868_1
  linear_combination hr

theorem publicBatchWrapper86_f13609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 11) = a (.wire 69 11) * a (.virt 13335) := by
  have c53952 := (publicBatchWrapper86_copies1686 a h).1
  have c53953 := (publicBatchWrapper86_copies1686 a h).2.1
  have c53954 := (publicBatchWrapper86_copies1686 a h).2.2.1
  have e_868_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_2
  simp only [← c53952, ← c53953, ← c53954] at e_868_2
  have hr := e_868_2
  linear_combination hr

theorem publicBatchWrapper86_f13610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 15) = a (.wire 69 11) * a (.virt 13336) := by
  have c53955 := (publicBatchWrapper86_copies1686 a h).2.2.2.1
  have c53956 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.1
  have c53957 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.1
  have e_868_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_3
  simp only [← c53955, ← c53956, ← c53957] at e_868_3
  have hr := e_868_3
  linear_combination hr

theorem publicBatchWrapper86_f13611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 19) = a (.wire 69 11) * a (.virt 13337) := by
  have c53958 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.1
  have c53959 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.1
  have c53960 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.1
  have e_868_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_4
  simp only [← c53958, ← c53959, ← c53960] at e_868_4
  have hr := e_868_4
  linear_combination hr

theorem publicBatchWrapper86_f13612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 23) = a (.wire 69 11) * a (.virt 13338) := by
  have c53961 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.1
  have c53962 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53963 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_5
  simp only [← c53961, ← c53962, ← c53963] at e_868_5
  have hr := e_868_5
  linear_combination hr

theorem publicBatchWrapper86_f13613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 27) = a (.wire 69 11) * a (.virt 13339) := by
  have c53964 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53965 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53966 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_6
  simp only [← c53964, ← c53965, ← c53966] at e_868_6
  have hr := e_868_6
  linear_combination hr

theorem publicBatchWrapper86_f13614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 31) = a (.wire 69 11) * a (.virt 13340) := by
  have c53967 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53968 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53969 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_7
  simp only [← c53967, ← c53968, ← c53969] at e_868_7
  have hr := e_868_7
  linear_combination hr

theorem publicBatchWrapper86_f13615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 35) = a (.wire 69 11) * a (.virt 13341) := by
  have c53970 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53971 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53972 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_8
  simp only [← c53970, ← c53971, ← c53972] at e_868_8
  have hr := e_868_8
  linear_combination hr

theorem publicBatchWrapper86_f13616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 39) = a (.wire 69 11) * a (.virt 13342) := by
  have c53973 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53974 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53975 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_9
  simp only [← c53973, ← c53974, ← c53975] at e_868_9
  have hr := e_868_9
  linear_combination hr

theorem publicBatchWrapper86_f13617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 43) = a (.wire 69 11) * a (.virt 13343) := by
  have c53976 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53977 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53978 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_10
  simp only [← c53976, ← c53977, ← c53978] at e_868_10
  have hr := e_868_10
  linear_combination hr

theorem publicBatchWrapper86_f13618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 47) = a (.wire 69 11) * a (.virt 13344) := by
  have c53979 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53980 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53981 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_11
  simp only [← c53979, ← c53980, ← c53981] at e_868_11
  have hr := e_868_11
  linear_combination hr

theorem publicBatchWrapper86_f13619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 51) = a (.wire 69 11) * a (.virt 13345) := by
  have c53982 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53983 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53984 := (publicBatchWrapper86_copies1687 a h).1
  have e_868_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_12
  simp only [← c53982, ← c53983, ← c53984] at e_868_12
  have hr := e_868_12
  linear_combination hr

theorem publicBatchWrapper86_f13620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 55) = a (.wire 69 11) * a (.virt 13346) := by
  have c53985 := (publicBatchWrapper86_copies1687 a h).2.1
  have c53986 := (publicBatchWrapper86_copies1687 a h).2.2.1
  have c53987 := (publicBatchWrapper86_copies1687 a h).2.2.2.1
  have e_868_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_13
  simp only [← c53985, ← c53986, ← c53987] at e_868_13
  have hr := e_868_13
  linear_combination hr

theorem publicBatchWrapper86_f13621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 59) = a (.wire 69 11) * a (.virt 13347) := by
  have c53988 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.1
  have c53989 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.1
  have c53990 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.1
  have e_868_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_14
  simp only [← c53988, ← c53989, ← c53990] at e_868_14
  have hr := e_868_14
  linear_combination hr

theorem publicBatchWrapper86_f13622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 63) = a (.wire 69 11) * a (.virt 13348) := by
  have c53991 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.1
  have c53992 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.1
  have c53993 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.1
  have e_868_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_15
  simp only [← c53991, ← c53992, ← c53993] at e_868_15
  have hr := e_868_15
  linear_combination hr

theorem publicBatchWrapper86_f13623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 67) = a (.wire 69 11) * a (.virt 13349) := by
  have c53994 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53995 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53996 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_16
  simp only [← c53994, ← c53995, ← c53996] at e_868_16
  have hr := e_868_16
  linear_combination hr

theorem publicBatchWrapper86_f13624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 71) = a (.wire 69 11) * a (.virt 13350) := by
  have c53997 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53998 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53999 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_17
  simp only [← c53997, ← c53998, ← c53999] at e_868_17
  have hr := e_868_17
  linear_combination hr

theorem publicBatchWrapper86_f13625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 75) = a (.wire 69 11) * a (.virt 13351) := by
  have c54000 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54001 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54002 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_18
  simp only [← c54000, ← c54001, ← c54002] at e_868_18
  have hr := e_868_18
  linear_combination hr

theorem publicBatchWrapper86_f13626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 79) = a (.wire 69 11) * a (.virt 13352) := by
  have c54003 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54004 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54005 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_19
  simp only [← c54003, ← c54004, ← c54005] at e_868_19
  have hr := e_868_19
  linear_combination hr

theorem publicBatchWrapper86_f13627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 3) = a (.wire 69 11) * a (.virt 13353) := by
  have c54006 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54007 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54008 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_0
  simp only [← c54006, ← c54007, ← c54008] at e_869_0
  have hr := e_869_0
  linear_combination hr

theorem publicBatchWrapper86_f13628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 7) = a (.wire 69 11) * a (.virt 13354) := by
  have c54009 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54010 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54011 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_1
  simp only [← c54009, ← c54010, ← c54011] at e_869_1
  have hr := e_869_1
  linear_combination hr

theorem publicBatchWrapper86_f13629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 11) = a (.wire 69 11) * a (.virt 13355) := by
  have c54012 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54013 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54014 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_2
  simp only [← c54012, ← c54013, ← c54014] at e_869_2
  have hr := e_869_2
  linear_combination hr

theorem publicBatchWrapper86_f13630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 15) = a (.wire 69 11) * a (.virt 13356) := by
  have c54015 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54016 := (publicBatchWrapper86_copies1688 a h).1
  have c54017 := (publicBatchWrapper86_copies1688 a h).2.1
  have e_869_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_3
  simp only [← c54015, ← c54016, ← c54017] at e_869_3
  have hr := e_869_3
  linear_combination hr

theorem publicBatchWrapper86_f13631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 19) = a (.wire 69 11) * a (.virt 13357) := by
  have c54018 := (publicBatchWrapper86_copies1688 a h).2.2.1
  have c54019 := (publicBatchWrapper86_copies1688 a h).2.2.2.1
  have c54020 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.1
  have e_869_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_4
  simp only [← c54018, ← c54019, ← c54020] at e_869_4
  have hr := e_869_4
  linear_combination hr

theorem publicBatchWrapper86_f13632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 23) = a (.wire 69 11) * a (.virt 13358) := by
  have c54021 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.1
  have c54022 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.1
  have c54023 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.1
  have e_869_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_5
  simp only [← c54021, ← c54022, ← c54023] at e_869_5
  have hr := e_869_5
  linear_combination hr

theorem publicBatchWrapper86_f13633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 27) = a (.wire 69 11) * a (.virt 13359) := by
  have c54024 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.1
  have c54025 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.1
  have c54026 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_869_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_6
  simp only [← c54024, ← c54025, ← c54026] at e_869_6
  have hr := e_869_6
  linear_combination hr

theorem publicBatchWrapper86_f13634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 31) = a (.wire 69 11) * a (.virt 13360) := by
  have c54027 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54028 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54029 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_7
  simp only [← c54027, ← c54028, ← c54029] at e_869_7
  have hr := e_869_7
  linear_combination hr

theorem publicBatchWrapper86_f13635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 35) = a (.wire 69 11) * a (.virt 13361) := by
  have c54030 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54031 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54032 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_8
  simp only [← c54030, ← c54031, ← c54032] at e_869_8
  have hr := e_869_8
  linear_combination hr

theorem publicBatchWrapper86_f13636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 39) = a (.wire 69 11) * a (.virt 13362) := by
  have c54033 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54034 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54035 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_9
  simp only [← c54033, ← c54034, ← c54035] at e_869_9
  have hr := e_869_9
  linear_combination hr

theorem publicBatchWrapper86_f13637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 43) = a (.wire 69 11) * a (.virt 13363) := by
  have c54036 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54037 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54038 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_10
  simp only [← c54036, ← c54037, ← c54038] at e_869_10
  have hr := e_869_10
  linear_combination hr

theorem publicBatchWrapper86_f13638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 47) = a (.wire 69 11) * a (.virt 13364) := by
  have c54039 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54040 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54041 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_11
  simp only [← c54039, ← c54040, ← c54041] at e_869_11
  have hr := e_869_11
  linear_combination hr

theorem publicBatchWrapper86_f13639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 51) = a (.wire 69 11) * a (.virt 13365) := by
  have c54042 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54043 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54044 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_12
  simp only [← c54042, ← c54043, ← c54044] at e_869_12
  have hr := e_869_12
  linear_combination hr

theorem publicBatchWrapper86_f13640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 55) = a (.wire 69 11) * a (.virt 13366) := by
  have c54045 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54046 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54047 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_869_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_13
  simp only [← c54045, ← c54046, ← c54047] at e_869_13
  have hr := e_869_13
  linear_combination hr

theorem publicBatchWrapper86_f13641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 59) = a (.wire 69 11) * a (.virt 13367) := by
  have c54048 := (publicBatchWrapper86_copies1689 a h).1
  have c54049 := (publicBatchWrapper86_copies1689 a h).2.1
  have c54050 := (publicBatchWrapper86_copies1689 a h).2.2.1
  have e_869_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_14
  simp only [← c54048, ← c54049, ← c54050] at e_869_14
  have hr := e_869_14
  linear_combination hr

theorem publicBatchWrapper86_f13642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 63) = a (.wire 69 11) * a (.virt 13368) := by
  have c54051 := (publicBatchWrapper86_copies1689 a h).2.2.2.1
  have c54052 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.1
  have c54053 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.1
  have e_869_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_15
  simp only [← c54051, ← c54052, ← c54053] at e_869_15
  have hr := e_869_15
  linear_combination hr

theorem publicBatchWrapper86_f13643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 67) = a (.wire 69 11) * a (.virt 13369) := by
  have c54054 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.1
  have c54055 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.1
  have c54056 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.1
  have e_869_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_16
  simp only [← c54054, ← c54055, ← c54056] at e_869_16
  have hr := e_869_16
  linear_combination hr

theorem publicBatchWrapper86_f13644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 71) = a (.wire 69 47) * a (.virt 13410) := by
  have c54057 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.1
  have c54058 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54059 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_17
  simp only [← c54057, ← c54058, ← c54059] at e_869_17
  have hr := e_869_17
  linear_combination hr

theorem publicBatchWrapper86_f13645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 75) = a (.wire 69 47) * a (.virt 13411) := by
  have c54060 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54061 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54062 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_18
  simp only [← c54060, ← c54061, ← c54062] at e_869_18
  have hr := e_869_18
  linear_combination hr

theorem publicBatchWrapper86_f13646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 79) = a (.wire 69 47) * a (.virt 13412) := by
  have c54063 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54064 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54065 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_19
  simp only [← c54063, ← c54064, ← c54065] at e_869_19
  have hr := e_869_19
  linear_combination hr

theorem publicBatchWrapper86_f13647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 3) = a (.wire 69 47) * a (.virt 13413) := by
  have c54066 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54067 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54068 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_0
  simp only [← c54066, ← c54067, ← c54068] at e_870_0
  have hr := e_870_0
  linear_combination hr

theorem publicBatchWrapper86_f13648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 7) = a (.wire 69 47) * a (.virt 13414) := by
  have c54069 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54070 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54071 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_1
  simp only [← c54069, ← c54070, ← c54071] at e_870_1
  have hr := e_870_1
  linear_combination hr

theorem publicBatchWrapper86_f13649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 11) = a (.wire 69 47) * a (.virt 13415) := by
  have c54072 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54073 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54074 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_2
  simp only [← c54072, ← c54073, ← c54074] at e_870_2
  have hr := e_870_2
  linear_combination hr

theorem publicBatchWrapper86_f13650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 15) = a (.wire 69 47) * a (.virt 13416) := by
  have c54075 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54076 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54077 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_3
  simp only [← c54075, ← c54076, ← c54077] at e_870_3
  have hr := e_870_3
  linear_combination hr

theorem publicBatchWrapper86_f13651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 19) = a (.wire 69 47) * a (.virt 13417) := by
  have c54078 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54079 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54080 := (publicBatchWrapper86_copies1690 a h).1
  have e_870_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_4
  simp only [← c54078, ← c54079, ← c54080] at e_870_4
  have hr := e_870_4
  linear_combination hr

theorem publicBatchWrapper86_f13652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 23) = a (.wire 69 47) * a (.virt 13418) := by
  have c54081 := (publicBatchWrapper86_copies1690 a h).2.1
  have c54082 := (publicBatchWrapper86_copies1690 a h).2.2.1
  have c54083 := (publicBatchWrapper86_copies1690 a h).2.2.2.1
  have e_870_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_5
  simp only [← c54081, ← c54082, ← c54083] at e_870_5
  have hr := e_870_5
  linear_combination hr

theorem publicBatchWrapper86_f13653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 27) = a (.wire 69 47) * a (.virt 13419) := by
  have c54084 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.1
  have c54085 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.1
  have c54086 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.1
  have e_870_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_6
  simp only [← c54084, ← c54085, ← c54086] at e_870_6
  have hr := e_870_6
  linear_combination hr

theorem publicBatchWrapper86_f13654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 31) = a (.wire 69 47) * a (.virt 13420) := by
  have c54087 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.1
  have c54088 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.1
  have c54089 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.1
  have e_870_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_7
  simp only [← c54087, ← c54088, ← c54089] at e_870_7
  have hr := e_870_7
  linear_combination hr

theorem publicBatchWrapper86_f13655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 35) = a (.wire 69 47) * a (.virt 13421) := by
  have c54090 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54091 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54092 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_8
  simp only [← c54090, ← c54091, ← c54092] at e_870_8
  have hr := e_870_8
  linear_combination hr

theorem publicBatchWrapper86_f13656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 39) = a (.wire 69 47) * a (.virt 13422) := by
  have c54093 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54094 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54095 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_9
  simp only [← c54093, ← c54094, ← c54095] at e_870_9
  have hr := e_870_9
  linear_combination hr

theorem publicBatchWrapper86_f13657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 43) = a (.wire 69 47) * a (.virt 13423) := by
  have c54096 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54097 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54098 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_10
  simp only [← c54096, ← c54097, ← c54098] at e_870_10
  have hr := e_870_10
  linear_combination hr

theorem publicBatchWrapper86_f13658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 47) = a (.wire 69 47) * a (.virt 13424) := by
  have c54099 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54100 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54101 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_11
  simp only [← c54099, ← c54100, ← c54101] at e_870_11
  have hr := e_870_11
  linear_combination hr

theorem publicBatchWrapper86_f13659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 51) = a (.wire 69 47) * a (.virt 13425) := by
  have c54102 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54103 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54104 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_12
  simp only [← c54102, ← c54103, ← c54104] at e_870_12
  have hr := e_870_12
  linear_combination hr

theorem publicBatchWrapper86_f13660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 55) = a (.wire 69 47) * a (.virt 13426) := by
  have c54105 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54106 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54107 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_13
  simp only [← c54105, ← c54106, ← c54107] at e_870_13
  have hr := e_870_13
  linear_combination hr

theorem publicBatchWrapper86_f13661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 59) = a (.wire 69 47) * a (.virt 13427) := by
  have c54108 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54109 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54110 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_14
  simp only [← c54108, ← c54109, ← c54110] at e_870_14
  have hr := e_870_14
  linear_combination hr

theorem publicBatchWrapper86_f13662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 63) = a (.wire 69 47) * a (.virt 13428) := by
  have c54111 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54112 := (publicBatchWrapper86_copies1691 a h).1
  have c54113 := (publicBatchWrapper86_copies1691 a h).2.1
  have e_870_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_15
  simp only [← c54111, ← c54112, ← c54113] at e_870_15
  have hr := e_870_15
  linear_combination hr

theorem publicBatchWrapper86_f13663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 67) = a (.wire 69 47) * a (.virt 13429) := by
  have c54114 := (publicBatchWrapper86_copies1691 a h).2.2.1
  have c54115 := (publicBatchWrapper86_copies1691 a h).2.2.2.1
  have c54116 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.1
  have e_870_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_16
  simp only [← c54114, ← c54115, ← c54116] at e_870_16
  have hr := e_870_16
  linear_combination hr

theorem publicBatchWrapper86_f13664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 71) = a (.wire 69 47) * a (.virt 13430) := by
  have c54117 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.1
  have c54118 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.1
  have c54119 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.1
  have e_870_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_17
  simp only [← c54117, ← c54118, ← c54119] at e_870_17
  have hr := e_870_17
  linear_combination hr

theorem publicBatchWrapper86_f13665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 75) = a (.wire 69 47) * a (.virt 13431) := by
  have c54120 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.1
  have c54121 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.1
  have c54122 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_870_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_18
  simp only [← c54120, ← c54121, ← c54122] at e_870_18
  have hr := e_870_18
  linear_combination hr

theorem publicBatchWrapper86_f13666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 79) = a (.wire 69 47) * a (.virt 13432) := by
  have c54123 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54124 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54125 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_19
  simp only [← c54123, ← c54124, ← c54125] at e_870_19
  have hr := e_870_19
  linear_combination hr

theorem publicBatchWrapper86_f13667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 3) = a (.wire 69 47) * a (.virt 13433) := by
  have c54126 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54127 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54128 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_0
  simp only [← c54126, ← c54127, ← c54128] at e_871_0
  have hr := e_871_0
  linear_combination hr

theorem publicBatchWrapper86_f13668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 7) = a (.wire 69 47) * a (.virt 13434) := by
  have c54129 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54130 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54131 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_1
  simp only [← c54129, ← c54130, ← c54131] at e_871_1
  have hr := e_871_1
  linear_combination hr

theorem publicBatchWrapper86_f13669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 11) = a (.wire 69 47) * a (.virt 13435) := by
  have c54132 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54133 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54134 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_2
  simp only [← c54132, ← c54133, ← c54134] at e_871_2
  have hr := e_871_2
  linear_combination hr

theorem publicBatchWrapper86_f13670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 15) = a (.wire 69 47) * a (.virt 13436) := by
  have c54135 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54136 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54137 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_3
  simp only [← c54135, ← c54136, ← c54137] at e_871_3
  have hr := e_871_3
  linear_combination hr

theorem publicBatchWrapper86_f13671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 19) = a (.wire 69 47) * a (.virt 13437) := by
  have c54138 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54139 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54140 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_4
  simp only [← c54138, ← c54139, ← c54140] at e_871_4
  have hr := e_871_4
  linear_combination hr

theorem publicBatchWrapper86_f13672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 23) = a (.wire 69 47) * a (.virt 13438) := by
  have c54141 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54142 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54143 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_871_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_5
  simp only [← c54141, ← c54142, ← c54143] at e_871_5
  have hr := e_871_5
  linear_combination hr

theorem publicBatchWrapper86_f13673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 27) = a (.wire 69 47) * a (.virt 13439) := by
  have c54144 := (publicBatchWrapper86_copies1692 a h).1
  have c54145 := (publicBatchWrapper86_copies1692 a h).2.1
  have c54146 := (publicBatchWrapper86_copies1692 a h).2.2.1
  have e_871_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_6
  simp only [← c54144, ← c54145, ← c54146] at e_871_6
  have hr := e_871_6
  linear_combination hr

theorem publicBatchWrapper86_f13674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 31) = a (.wire 69 47) * a (.virt 13440) := by
  have c54147 := (publicBatchWrapper86_copies1692 a h).2.2.2.1
  have c54148 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.1
  have c54149 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.1
  have e_871_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_7
  simp only [← c54147, ← c54148, ← c54149] at e_871_7
  have hr := e_871_7
  linear_combination hr

theorem publicBatchWrapper86_f13675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 35) = a (.wire 69 47) * a (.virt 13441) := by
  have c54150 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.1
  have c54151 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.1
  have c54152 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.1
  have e_871_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_8
  simp only [← c54150, ← c54151, ← c54152] at e_871_8
  have hr := e_871_8
  linear_combination hr

theorem publicBatchWrapper86_f13676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 39) = a (.wire 69 47) * a (.virt 13442) := by
  have c54153 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.1
  have c54154 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54155 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_9
  simp only [← c54153, ← c54154, ← c54155] at e_871_9
  have hr := e_871_9
  linear_combination hr

theorem publicBatchWrapper86_f13677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 43) = a (.wire 69 47) * a (.virt 13443) := by
  have c54156 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54157 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54158 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_10
  simp only [← c54156, ← c54157, ← c54158] at e_871_10
  have hr := e_871_10
  linear_combination hr

theorem publicBatchWrapper86_f13678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 47) = a (.wire 69 47) * a (.virt 13444) := by
  have c54159 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54160 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54161 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_11
  simp only [← c54159, ← c54160, ← c54161] at e_871_11
  have hr := e_871_11
  linear_combination hr

theorem publicBatchWrapper86_f13679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 51) = a (.wire 69 47) * a (.virt 13445) := by
  have c54162 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54163 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54164 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_12
  simp only [← c54162, ← c54163, ← c54164] at e_871_12
  have hr := e_871_12
  linear_combination hr

theorem publicBatchWrapper86_f13680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 55) = a (.wire 69 47) * a (.virt 13446) := by
  have c54165 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54166 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54167 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_13
  simp only [← c54165, ← c54166, ← c54167] at e_871_13
  have hr := e_871_13
  linear_combination hr

theorem publicBatchWrapper86_f13681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 59) = a (.wire 69 47) * a (.virt 13447) := by
  have c54168 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54169 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54170 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_14
  simp only [← c54168, ← c54169, ← c54170] at e_871_14
  have hr := e_871_14
  linear_combination hr

theorem publicBatchWrapper86_f13682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 63) = a (.wire 69 47) * a (.virt 13448) := by
  have c54171 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54172 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54173 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_15
  simp only [← c54171, ← c54172, ← c54173] at e_871_15
  have hr := e_871_15
  linear_combination hr

theorem publicBatchWrapper86_f13683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 67) = a (.wire 69 47) * a (.virt 13449) := by
  have c54174 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54175 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54176 := (publicBatchWrapper86_copies1693 a h).1
  have e_871_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_16
  simp only [← c54174, ← c54175, ← c54176] at e_871_16
  have hr := e_871_16
  linear_combination hr

theorem publicBatchWrapper86_f13684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 71) = a (.wire 69 47) * a (.virt 13450) := by
  have c54177 := (publicBatchWrapper86_copies1693 a h).2.1
  have c54178 := (publicBatchWrapper86_copies1693 a h).2.2.1
  have c54179 := (publicBatchWrapper86_copies1693 a h).2.2.2.1
  have e_871_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_17
  simp only [← c54177, ← c54178, ← c54179] at e_871_17
  have hr := e_871_17
  linear_combination hr

theorem publicBatchWrapper86_f13685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 75) = a (.wire 69 47) * a (.virt 13451) := by
  have c54180 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.1
  have c54181 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.1
  have c54182 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.1
  have e_871_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_18
  simp only [← c54180, ← c54181, ← c54182] at e_871_18
  have hr := e_871_18
  linear_combination hr

theorem publicBatchWrapper86_f13686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 79) = a (.wire 69 47) * a (.virt 13452) := by
  have c54183 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.1
  have c54184 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.1
  have c54185 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.1
  have e_871_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_19
  simp only [← c54183, ← c54184, ← c54185] at e_871_19
  have hr := e_871_19
  linear_combination hr

theorem publicBatchWrapper86_f13687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 3) = a (.wire 69 47) * a (.virt 13453) := by
  have c54186 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54187 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54188 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_0
  simp only [← c54186, ← c54187, ← c54188] at e_872_0
  have hr := e_872_0
  linear_combination hr

theorem publicBatchWrapper86_f13688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 7) = a (.wire 69 47) * a (.virt 13454) := by
  have c54189 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54190 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54191 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_1
  simp only [← c54189, ← c54190, ← c54191] at e_872_1
  have hr := e_872_1
  linear_combination hr

theorem publicBatchWrapper86_f13689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 11) = a (.wire 69 47) * a (.virt 13455) := by
  have c54192 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54193 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54194 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_2
  simp only [← c54192, ← c54193, ← c54194] at e_872_2
  have hr := e_872_2
  linear_combination hr

theorem publicBatchWrapper86_f13690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 15) = a (.wire 69 47) * a (.virt 13456) := by
  have c54195 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54196 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54197 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_3
  simp only [← c54195, ← c54196, ← c54197] at e_872_3
  have hr := e_872_3
  linear_combination hr

theorem publicBatchWrapper86_f13691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 19) = a (.wire 69 47) * a (.virt 13457) := by
  have c54198 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54199 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54200 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_4
  simp only [← c54198, ← c54199, ← c54200] at e_872_4
  have hr := e_872_4
  linear_combination hr

theorem publicBatchWrapper86_f13692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 23) = a (.wire 69 47) * a (.virt 13458) := by
  have c54201 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54202 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54203 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_5
  simp only [← c54201, ← c54202, ← c54203] at e_872_5
  have hr := e_872_5
  linear_combination hr

theorem publicBatchWrapper86_f13693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 27) = a (.wire 69 47) * a (.virt 13459) := by
  have c54204 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54205 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54206 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_6
  simp only [← c54204, ← c54205, ← c54206] at e_872_6
  have hr := e_872_6
  linear_combination hr

theorem publicBatchWrapper86_f13694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 31) = a (.wire 69 47) * a (.virt 13460) := by
  have c54207 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54208 := (publicBatchWrapper86_copies1694 a h).1
  have c54209 := (publicBatchWrapper86_copies1694 a h).2.1
  have e_872_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_7
  simp only [← c54207, ← c54208, ← c54209] at e_872_7
  have hr := e_872_7
  linear_combination hr

theorem publicBatchWrapper86_f13695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 35) = a (.wire 69 47) * a (.virt 13461) := by
  have c54210 := (publicBatchWrapper86_copies1694 a h).2.2.1
  have c54211 := (publicBatchWrapper86_copies1694 a h).2.2.2.1
  have c54212 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.1
  have e_872_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_8
  simp only [← c54210, ← c54211, ← c54212] at e_872_8
  have hr := e_872_8
  linear_combination hr

theorem publicBatchWrapper86_f13696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 39) = a (.wire 69 47) * a (.virt 13462) := by
  have c54213 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.1
  have c54214 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.1
  have c54215 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.1
  have e_872_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_9
  simp only [← c54213, ← c54214, ← c54215] at e_872_9
  have hr := e_872_9
  linear_combination hr

theorem publicBatchWrapper86_f13697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 43) = a (.wire 69 47) * a (.virt 13463) := by
  have c54216 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.1
  have c54217 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.1
  have c54218 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_872_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_10
  simp only [← c54216, ← c54217, ← c54218] at e_872_10
  have hr := e_872_10
  linear_combination hr

theorem publicBatchWrapper86_f13698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 47) = a (.wire 69 47) * a (.virt 13464) := by
  have c54219 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54220 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54221 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_11
  simp only [← c54219, ← c54220, ← c54221] at e_872_11
  have hr := e_872_11
  linear_combination hr

theorem publicBatchWrapper86_f13699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 51) = a (.wire 69 47) * a (.virt 13465) := by
  have c54222 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54223 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54224 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_12
  simp only [← c54222, ← c54223, ← c54224] at e_872_12
  have hr := e_872_12
  linear_combination hr

theorem publicBatchWrapper86_f13700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 55) = a (.wire 69 47) * a (.virt 13466) := by
  have c54225 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54226 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54227 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_13
  simp only [← c54225, ← c54226, ← c54227] at e_872_13
  have hr := e_872_13
  linear_combination hr

theorem publicBatchWrapper86_f13701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 59) = a (.wire 69 47) * a (.virt 13467) := by
  have c54228 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54229 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54230 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_14
  simp only [← c54228, ← c54229, ← c54230] at e_872_14
  have hr := e_872_14
  linear_combination hr

theorem publicBatchWrapper86_f13702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 63) = a (.wire 69 47) * a (.virt 13468) := by
  have c54231 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54232 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54233 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_15
  simp only [← c54231, ← c54232, ← c54233] at e_872_15
  have hr := e_872_15
  linear_combination hr

theorem publicBatchWrapper86_f13703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 67) = a (.wire 69 47) * a (.virt 13469) := by
  have c54234 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54235 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54236 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_16
  simp only [← c54234, ← c54235, ← c54236] at e_872_16
  have hr := e_872_16
  linear_combination hr

theorem publicBatchWrapper86_f13704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 71) = a (.wire 69 47) * a (.virt 13470) := by
  have c54237 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54238 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54239 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_872_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_17
  simp only [← c54237, ← c54238, ← c54239] at e_872_17
  have hr := e_872_17
  linear_combination hr

theorem publicBatchWrapper86_f13705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 75) = a (.wire 69 47) * a (.virt 13471) := by
  have c54240 := (publicBatchWrapper86_copies1695 a h).1
  have c54241 := (publicBatchWrapper86_copies1695 a h).2.1
  have c54242 := (publicBatchWrapper86_copies1695 a h).2.2.1
  have e_872_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_18
  simp only [← c54240, ← c54241, ← c54242] at e_872_18
  have hr := e_872_18
  linear_combination hr

theorem publicBatchWrapper86_f13706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 79) = a (.wire 69 47) * a (.virt 13472) := by
  have c54243 := (publicBatchWrapper86_copies1695 a h).2.2.2.1
  have c54244 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.1
  have c54245 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.1
  have e_872_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_19
  simp only [← c54243, ← c54244, ← c54245] at e_872_19
  have hr := e_872_19
  linear_combination hr

theorem publicBatchWrapper86_f13707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 3) = a (.wire 69 47) * a (.virt 13473) := by
  have c54246 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.1
  have c54247 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.1
  have c54248 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.1
  have e_873_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_0
  simp only [← c54246, ← c54247, ← c54248] at e_873_0
  have hr := e_873_0
  linear_combination hr

theorem publicBatchWrapper86_f13708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 7) = a (.wire 69 47) * a (.virt 13474) := by
  have c54249 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.1
  have c54250 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54251 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_1
  simp only [← c54249, ← c54250, ← c54251] at e_873_1
  have hr := e_873_1
  linear_combination hr

theorem publicBatchWrapper86_f13709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 11) = a (.wire 69 47) * a (.virt 13475) := by
  have c54252 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54253 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54254 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_2
  simp only [← c54252, ← c54253, ← c54254] at e_873_2
  have hr := e_873_2
  linear_combination hr

theorem publicBatchWrapper86_f13710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 15) = a (.wire 69 47) * a (.virt 13476) := by
  have c54255 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54256 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54257 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_3
  simp only [← c54255, ← c54256, ← c54257] at e_873_3
  have hr := e_873_3
  linear_combination hr

theorem publicBatchWrapper86_f13711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 19) = a (.wire 69 47) * a (.virt 13477) := by
  have c54258 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54259 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54260 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_4
  simp only [← c54258, ← c54259, ← c54260] at e_873_4
  have hr := e_873_4
  linear_combination hr

theorem publicBatchWrapper86_f13712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 23) = a (.wire 69 47) * a (.virt 13478) := by
  have c54261 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54262 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54263 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_5
  simp only [← c54261, ← c54262, ← c54263] at e_873_5
  have hr := e_873_5
  linear_combination hr

theorem publicBatchWrapper86_f13713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 27) = a (.wire 69 47) * a (.virt 13479) := by
  have c54264 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54265 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54266 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_6
  simp only [← c54264, ← c54265, ← c54266] at e_873_6
  have hr := e_873_6
  linear_combination hr

theorem publicBatchWrapper86_f13714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 31) = a (.wire 69 47) * a (.virt 13480) := by
  have c54267 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54268 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54269 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_7
  simp only [← c54267, ← c54268, ← c54269] at e_873_7
  have hr := e_873_7
  linear_combination hr

theorem publicBatchWrapper86_f13715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 35) = a (.wire 69 47) * a (.virt 13481) := by
  have c54270 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54271 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54272 := (publicBatchWrapper86_copies1696 a h).1
  have e_873_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_8
  simp only [← c54270, ← c54271, ← c54272] at e_873_8
  have hr := e_873_8
  linear_combination hr

theorem publicBatchWrapper86_f13716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 39) = a (.wire 69 47) * a (.virt 13482) := by
  have c54273 := (publicBatchWrapper86_copies1696 a h).2.1
  have c54274 := (publicBatchWrapper86_copies1696 a h).2.2.1
  have c54275 := (publicBatchWrapper86_copies1696 a h).2.2.2.1
  have e_873_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_9
  simp only [← c54273, ← c54274, ← c54275] at e_873_9
  have hr := e_873_9
  linear_combination hr

theorem publicBatchWrapper86_f13717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 43) = a (.wire 69 47) * a (.virt 13483) := by
  have c54276 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.1
  have c54277 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.1
  have c54278 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.1
  have e_873_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_10
  simp only [← c54276, ← c54277, ← c54278] at e_873_10
  have hr := e_873_10
  linear_combination hr

theorem publicBatchWrapper86_f13718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 47) = a (.wire 69 47) * a (.virt 13484) := by
  have c54279 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.1
  have c54280 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.1
  have c54281 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.1
  have e_873_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_11
  simp only [← c54279, ← c54280, ← c54281] at e_873_11
  have hr := e_873_11
  linear_combination hr

theorem publicBatchWrapper86_f13719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 51) = a (.wire 69 47) * a (.virt 13485) := by
  have c54282 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54283 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54284 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_12
  simp only [← c54282, ← c54283, ← c54284] at e_873_12
  have hr := e_873_12
  linear_combination hr

theorem publicBatchWrapper86_f13720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 55) = a (.wire 69 47) * a (.virt 13486) := by
  have c54285 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54286 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54287 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_13
  simp only [← c54285, ← c54286, ← c54287] at e_873_13
  have hr := e_873_13
  linear_combination hr

theorem publicBatchWrapper86_f13721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 59) = a (.wire 69 47) * a (.virt 13487) := by
  have c54288 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54289 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54290 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_14
  simp only [← c54288, ← c54289, ← c54290] at e_873_14
  have hr := e_873_14
  linear_combination hr

theorem publicBatchWrapper86_f13722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 63) = a (.wire 69 47) * a (.virt 13488) := by
  have c54291 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54292 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54293 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_15
  simp only [← c54291, ← c54292, ← c54293] at e_873_15
  have hr := e_873_15
  linear_combination hr

theorem publicBatchWrapper86_f13723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 67) = a (.wire 69 47) * a (.virt 13489) := by
  have c54294 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54295 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54296 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_16
  simp only [← c54294, ← c54295, ← c54296] at e_873_16
  have hr := e_873_16
  linear_combination hr

theorem publicBatchWrapper86_f13724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 71) = a (.wire 69 47) * a (.virt 13490) := by
  have c54297 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54298 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54299 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_17
  simp only [← c54297, ← c54298, ← c54299] at e_873_17
  have hr := e_873_17
  linear_combination hr

theorem publicBatchWrapper86_f13725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 75) = a (.wire 69 47) * a (.virt 13491) := by
  have c54300 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54301 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54302 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_18
  simp only [← c54300, ← c54301, ← c54302] at e_873_18
  have hr := e_873_18
  linear_combination hr

theorem publicBatchWrapper86_f13726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 79) = a (.wire 69 47) * a (.virt 13492) := by
  have c54303 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54304 := (publicBatchWrapper86_copies1697 a h).1
  have c54305 := (publicBatchWrapper86_copies1697 a h).2.1
  have e_873_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_19
  simp only [← c54303, ← c54304, ← c54305] at e_873_19
  have hr := e_873_19
  linear_combination hr

theorem publicBatchWrapper86_f13727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 3) = a (.wire 69 47) * a (.virt 13493) := by
  have c54306 := (publicBatchWrapper86_copies1697 a h).2.2.1
  have c54307 := (publicBatchWrapper86_copies1697 a h).2.2.2.1
  have c54308 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.1
  have e_874_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_0
  simp only [← c54306, ← c54307, ← c54308] at e_874_0
  have hr := e_874_0
  linear_combination hr

theorem publicBatchWrapper86_f13728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 7) = a (.wire 69 47) * a (.virt 13494) := by
  have c54309 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.1
  have c54310 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.1
  have c54311 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.1
  have e_874_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_1
  simp only [← c54309, ← c54310, ← c54311] at e_874_1
  have hr := e_874_1
  linear_combination hr

theorem publicBatchWrapper86_f13729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 11) = a (.wire 69 47) * a (.virt 13495) := by
  have c54312 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.1
  have c54313 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.1
  have c54314 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_874_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_2
  simp only [← c54312, ← c54313, ← c54314] at e_874_2
  have hr := e_874_2
  linear_combination hr

theorem publicBatchWrapper86_f13730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 15) = a (.wire 69 47) * a (.virt 13496) := by
  have c54315 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54316 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54317 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_3
  simp only [← c54315, ← c54316, ← c54317] at e_874_3
  have hr := e_874_3
  linear_combination hr

theorem publicBatchWrapper86_f13731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 19) = a (.wire 69 47) * a (.virt 13497) := by
  have c54318 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54319 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54320 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_4
  simp only [← c54318, ← c54319, ← c54320] at e_874_4
  have hr := e_874_4
  linear_combination hr

theorem publicBatchWrapper86_f13732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 23) = a (.wire 69 47) * a (.virt 13498) := by
  have c54321 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54322 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54323 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_5
  simp only [← c54321, ← c54322, ← c54323] at e_874_5
  have hr := e_874_5
  linear_combination hr

theorem publicBatchWrapper86_f13733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 27) = a (.wire 69 47) * a (.virt 13499) := by
  have c54324 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54325 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54326 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_6
  simp only [← c54324, ← c54325, ← c54326] at e_874_6
  have hr := e_874_6
  linear_combination hr

theorem publicBatchWrapper86_f13734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 31) = a (.wire 69 47) * a (.virt 13500) := by
  have c54327 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54328 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54329 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_7
  simp only [← c54327, ← c54328, ← c54329] at e_874_7
  have hr := e_874_7
  linear_combination hr

theorem publicBatchWrapper86_f13735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 35) = a (.wire 69 47) * a (.virt 13501) := by
  have c54330 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54331 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54332 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_8
  simp only [← c54330, ← c54331, ← c54332] at e_874_8
  have hr := e_874_8
  linear_combination hr

theorem publicBatchWrapper86_f13736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 39) = a (.wire 69 47) * a (.virt 13502) := by
  have c54333 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54334 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54335 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_874_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_9
  simp only [← c54333, ← c54334, ← c54335] at e_874_9
  have hr := e_874_9
  linear_combination hr

theorem publicBatchWrapper86_f13737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 43) = a (.wire 69 47) * a (.virt 13503) := by
  have c54336 := (publicBatchWrapper86_copies1698 a h).1
  have c54337 := (publicBatchWrapper86_copies1698 a h).2.1
  have c54338 := (publicBatchWrapper86_copies1698 a h).2.2.1
  have e_874_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_10
  simp only [← c54336, ← c54337, ← c54338] at e_874_10
  have hr := e_874_10
  linear_combination hr

theorem publicBatchWrapper86_f13738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 47) = a (.wire 69 47) * a (.virt 13504) := by
  have c54339 := (publicBatchWrapper86_copies1698 a h).2.2.2.1
  have c54340 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.1
  have c54341 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.1
  have e_874_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_11
  simp only [← c54339, ← c54340, ← c54341] at e_874_11
  have hr := e_874_11
  linear_combination hr

theorem publicBatchWrapper86_f13739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 51) = a (.wire 69 47) * a (.virt 13505) := by
  have c54342 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.1
  have c54343 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.1
  have c54344 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.1
  have e_874_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_12
  simp only [← c54342, ← c54343, ← c54344] at e_874_12
  have hr := e_874_12
  linear_combination hr

theorem publicBatchWrapper86_f13740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 55) = a (.wire 69 47) * a (.virt 13506) := by
  have c54345 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.1
  have c54346 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54347 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_13
  simp only [← c54345, ← c54346, ← c54347] at e_874_13
  have hr := e_874_13
  linear_combination hr

theorem publicBatchWrapper86_f13741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 59) = a (.wire 69 47) * a (.virt 13507) := by
  have c54348 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54349 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54350 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_14
  simp only [← c54348, ← c54349, ← c54350] at e_874_14
  have hr := e_874_14
  linear_combination hr

theorem publicBatchWrapper86_f13742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 63) = a (.wire 69 47) * a (.virt 13508) := by
  have c54351 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54352 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54353 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_15
  simp only [← c54351, ← c54352, ← c54353] at e_874_15
  have hr := e_874_15
  linear_combination hr

theorem publicBatchWrapper86_f13743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 67) = a (.wire 69 47) * a (.virt 13509) := by
  have c54354 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54355 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54356 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_16
  simp only [← c54354, ← c54355, ← c54356] at e_874_16
  have hr := e_874_16
  linear_combination hr

theorem publicBatchWrapper86_f13744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 71) = a (.wire 69 47) * a (.virt 13510) := by
  have c54357 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54358 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54359 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_17
  simp only [← c54357, ← c54358, ← c54359] at e_874_17
  have hr := e_874_17
  linear_combination hr

theorem publicBatchWrapper86_f13745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 75) = a (.wire 69 47) * a (.virt 13511) := by
  have c54360 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54361 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54362 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_18
  simp only [← c54360, ← c54361, ← c54362] at e_874_18
  have hr := e_874_18
  linear_combination hr

theorem publicBatchWrapper86_f13746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 79) = a (.wire 69 47) * a (.virt 13512) := by
  have c54363 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54364 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54365 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_19
  simp only [← c54363, ← c54364, ← c54365] at e_874_19
  have hr := e_874_19
  linear_combination hr

theorem publicBatchWrapper86_f13747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 3) = a (.wire 69 47) * a (.virt 13513) := by
  have c54366 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54367 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54368 := (publicBatchWrapper86_copies1699 a h).1
  have e_875_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_0
  simp only [← c54366, ← c54367, ← c54368] at e_875_0
  have hr := e_875_0
  linear_combination hr

theorem publicBatchWrapper86_f13748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 7) = a (.wire 69 47) * a (.virt 13514) := by
  have c54369 := (publicBatchWrapper86_copies1699 a h).2.1
  have c54370 := (publicBatchWrapper86_copies1699 a h).2.2.1
  have c54371 := (publicBatchWrapper86_copies1699 a h).2.2.2.1
  have e_875_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_1
  simp only [← c54369, ← c54370, ← c54371] at e_875_1
  have hr := e_875_1
  linear_combination hr

theorem publicBatchWrapper86_f13749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 11) = a (.wire 69 47) * a (.virt 13515) := by
  have c54372 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.1
  have c54373 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.1
  have c54374 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.1
  have e_875_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_2
  simp only [← c54372, ← c54373, ← c54374] at e_875_2
  have hr := e_875_2
  linear_combination hr

theorem publicBatchWrapper86_f13750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 15) = a (.wire 69 47) * a (.virt 13516) := by
  have c54375 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.1
  have c54376 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.1
  have c54377 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.1
  have e_875_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_3
  simp only [← c54375, ← c54376, ← c54377] at e_875_3
  have hr := e_875_3
  linear_combination hr

theorem publicBatchWrapper86_f13751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 19) = a (.wire 69 47) * a (.virt 13517) := by
  have c54378 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54379 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54380 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_4
  simp only [← c54378, ← c54379, ← c54380] at e_875_4
  have hr := e_875_4
  linear_combination hr

theorem publicBatchWrapper86_f13752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 23) = a (.wire 69 47) * a (.virt 13518) := by
  have c54381 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54382 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54383 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_5
  simp only [← c54381, ← c54382, ← c54383] at e_875_5
  have hr := e_875_5
  linear_combination hr

theorem publicBatchWrapper86_f13753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 27) = a (.wire 69 47) * a (.virt 13519) := by
  have c54384 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54385 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54386 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_6
  simp only [← c54384, ← c54385, ← c54386] at e_875_6
  have hr := e_875_6
  linear_combination hr

theorem publicBatchWrapper86_f13754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 31) = a (.wire 69 47) * a (.virt 13520) := by
  have c54387 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54388 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54389 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_7
  simp only [← c54387, ← c54388, ← c54389] at e_875_7
  have hr := e_875_7
  linear_combination hr

theorem publicBatchWrapper86_f13755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 35) = a (.wire 69 47) * a (.virt 13521) := by
  have c54390 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54391 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54392 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_8
  simp only [← c54390, ← c54391, ← c54392] at e_875_8
  have hr := e_875_8
  linear_combination hr

theorem publicBatchWrapper86_f13756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 39) = a (.wire 69 47) * a (.virt 13522) := by
  have c54393 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54394 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54395 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_9
  simp only [← c54393, ← c54394, ← c54395] at e_875_9
  have hr := e_875_9
  linear_combination hr

theorem publicBatchWrapper86_f13757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 43) = a (.wire 69 47) * a (.virt 13523) := by
  have c54396 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54397 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54398 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_10
  simp only [← c54396, ← c54397, ← c54398] at e_875_10
  have hr := e_875_10
  linear_combination hr

theorem publicBatchWrapper86_f13758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 47) = a (.wire 69 47) * a (.virt 13524) := by
  have c54399 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54400 := (publicBatchWrapper86_copies1700 a h).1
  have c54401 := (publicBatchWrapper86_copies1700 a h).2.1
  have e_875_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_11
  simp only [← c54399, ← c54400, ← c54401] at e_875_11
  have hr := e_875_11
  linear_combination hr

theorem publicBatchWrapper86_f13759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 51) = a (.wire 69 47) * a (.virt 13525) := by
  have c54402 := (publicBatchWrapper86_copies1700 a h).2.2.1
  have c54403 := (publicBatchWrapper86_copies1700 a h).2.2.2.1
  have c54404 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.1
  have e_875_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_12
  simp only [← c54402, ← c54403, ← c54404] at e_875_12
  have hr := e_875_12
  linear_combination hr

theorem publicBatchWrapper86_f13760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 55) = a (.wire 69 47) * a (.virt 13526) := by
  have c54405 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.1
  have c54406 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.1
  have c54407 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.1
  have e_875_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_13
  simp only [← c54405, ← c54406, ← c54407] at e_875_13
  have hr := e_875_13
  linear_combination hr

theorem publicBatchWrapper86_f13761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 59) = a (.wire 69 47) * a (.virt 13527) := by
  have c54408 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.1
  have c54409 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.1
  have c54410 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_875_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_14
  simp only [← c54408, ← c54409, ← c54410] at e_875_14
  have hr := e_875_14
  linear_combination hr

theorem publicBatchWrapper86_f13762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 63) = a (.wire 69 47) * a (.virt 13528) := by
  have c54411 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54412 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54413 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_15
  simp only [← c54411, ← c54412, ← c54413] at e_875_15
  have hr := e_875_15
  linear_combination hr

theorem publicBatchWrapper86_f13763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 67) = a (.wire 69 47) * a (.virt 13529) := by
  have c54414 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54415 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54416 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_16
  simp only [← c54414, ← c54415, ← c54416] at e_875_16
  have hr := e_875_16
  linear_combination hr

theorem publicBatchWrapper86_f13764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 71) = a (.wire 69 47) * a (.virt 13530) := by
  have c54417 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54418 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54419 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_17
  simp only [← c54417, ← c54418, ← c54419] at e_875_17
  have hr := e_875_17
  linear_combination hr

theorem publicBatchWrapper86_f13765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 75) = a (.wire 69 47) * a (.virt 13531) := by
  have c54420 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54421 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54422 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_18
  simp only [← c54420, ← c54421, ← c54422] at e_875_18
  have hr := e_875_18
  linear_combination hr

theorem publicBatchWrapper86_f13766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 79) = a (.wire 69 47) * a (.virt 13532) := by
  have c54423 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54424 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54425 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_19
  simp only [← c54423, ← c54424, ← c54425] at e_875_19
  have hr := e_875_19
  linear_combination hr

theorem publicBatchWrapper86_f13767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 3) = a (.wire 69 47) * a (.virt 13533) := by
  have c54426 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54427 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54428 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_0
  simp only [← c54426, ← c54427, ← c54428] at e_876_0
  have hr := e_876_0
  linear_combination hr

theorem publicBatchWrapper86_f13768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 7) = a (.wire 69 47) * a (.virt 13534) := by
  have c54429 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54430 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54431 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_876_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_1
  simp only [← c54429, ← c54430, ← c54431] at e_876_1
  have hr := e_876_1
  linear_combination hr

theorem publicBatchWrapper86_f13769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 11) = a (.wire 69 47) * a (.virt 13535) := by
  have c54432 := (publicBatchWrapper86_copies1701 a h).1
  have c54433 := (publicBatchWrapper86_copies1701 a h).2.1
  have c54434 := (publicBatchWrapper86_copies1701 a h).2.2.1
  have e_876_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_2
  simp only [← c54432, ← c54433, ← c54434] at e_876_2
  have hr := e_876_2
  linear_combination hr

theorem publicBatchWrapper86_f13770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 15) = a (.wire 69 47) * a (.virt 13536) := by
  have c54435 := (publicBatchWrapper86_copies1701 a h).2.2.2.1
  have c54436 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.1
  have c54437 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.1
  have e_876_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_3
  simp only [← c54435, ← c54436, ← c54437] at e_876_3
  have hr := e_876_3
  linear_combination hr

theorem publicBatchWrapper86_f13771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 19) = a (.wire 69 47) * a (.virt 13537) := by
  have c54438 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.1
  have c54439 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.1
  have c54440 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.1
  have e_876_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_4
  simp only [← c54438, ← c54439, ← c54440] at e_876_4
  have hr := e_876_4
  linear_combination hr

theorem publicBatchWrapper86_f13772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 23) = a (.wire 69 47) * a (.virt 13538) := by
  have c54441 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.1
  have c54442 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54443 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_5
  simp only [← c54441, ← c54442, ← c54443] at e_876_5
  have hr := e_876_5
  linear_combination hr

theorem publicBatchWrapper86_f13773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 27) = a (.wire 69 47) * a (.virt 13539) := by
  have c54444 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54445 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54446 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_6
  simp only [← c54444, ← c54445, ← c54446] at e_876_6
  have hr := e_876_6
  linear_combination hr

theorem publicBatchWrapper86_f13774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 31) = a (.wire 69 47) * a (.virt 13540) := by
  have c54447 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54448 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54449 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_7
  simp only [← c54447, ← c54448, ← c54449] at e_876_7
  have hr := e_876_7
  linear_combination hr

theorem publicBatchWrapper86_f13775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 35) = a (.wire 69 47) * a (.virt 13541) := by
  have c54450 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54451 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54452 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_8
  simp only [← c54450, ← c54451, ← c54452] at e_876_8
  have hr := e_876_8
  linear_combination hr

theorem publicBatchWrapper86_f13776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 39) = a (.wire 69 47) * a (.virt 13542) := by
  have c54453 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54454 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54455 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_9
  simp only [← c54453, ← c54454, ← c54455] at e_876_9
  have hr := e_876_9
  linear_combination hr

theorem publicBatchWrapper86_f13777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 43) = a (.wire 69 47) * a (.virt 13543) := by
  have c54456 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54457 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54458 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_10
  simp only [← c54456, ← c54457, ← c54458] at e_876_10
  have hr := e_876_10
  linear_combination hr

theorem publicBatchWrapper86_f13778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 47) = a (.wire 69 47) * a (.virt 13544) := by
  have c54459 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54460 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54461 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_11
  simp only [← c54459, ← c54460, ← c54461] at e_876_11
  have hr := e_876_11
  linear_combination hr

theorem publicBatchWrapper86_f13779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 51) = a (.wire 69 47) * a (.virt 13545) := by
  have c54462 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54463 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54464 := (publicBatchWrapper86_copies1702 a h).1
  have e_876_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_12
  simp only [← c54462, ← c54463, ← c54464] at e_876_12
  have hr := e_876_12
  linear_combination hr

theorem publicBatchWrapper86_f13780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 55) = a (.wire 69 47) * a (.virt 13546) := by
  have c54465 := (publicBatchWrapper86_copies1702 a h).2.1
  have c54466 := (publicBatchWrapper86_copies1702 a h).2.2.1
  have c54467 := (publicBatchWrapper86_copies1702 a h).2.2.2.1
  have e_876_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_13
  simp only [← c54465, ← c54466, ← c54467] at e_876_13
  have hr := e_876_13
  linear_combination hr

theorem publicBatchWrapper86_f13781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 59) = a (.wire 69 47) * a (.virt 13547) := by
  have c54468 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.1
  have c54469 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.1
  have c54470 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.1
  have e_876_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_14
  simp only [← c54468, ← c54469, ← c54470] at e_876_14
  have hr := e_876_14
  linear_combination hr

theorem publicBatchWrapper86_f13782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 63) = a (.wire 69 47) * a (.virt 13548) := by
  have c54471 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.1
  have c54472 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.1
  have c54473 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.1
  have e_876_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_15
  simp only [← c54471, ← c54472, ← c54473] at e_876_15
  have hr := e_876_15
  linear_combination hr

theorem publicBatchWrapper86_f13783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 67) = a (.wire 69 47) * a (.virt 13549) := by
  have c54474 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54475 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54476 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_16
  simp only [← c54474, ← c54475, ← c54476] at e_876_16
  have hr := e_876_16
  linear_combination hr

theorem publicBatchWrapper86_f13784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 71) = a (.wire 69 47) * a (.virt 13550) := by
  have c54477 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54478 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54479 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_17
  simp only [← c54477, ← c54478, ← c54479] at e_876_17
  have hr := e_876_17
  linear_combination hr

theorem publicBatchWrapper86_f13785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 75) = a (.wire 69 47) * a (.virt 13551) := by
  have c54480 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54481 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54482 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_18
  simp only [← c54480, ← c54481, ← c54482] at e_876_18
  have hr := e_876_18
  linear_combination hr

theorem publicBatchWrapper86_f13786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 79) = a (.wire 69 47) * a (.virt 13552) := by
  have c54483 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54484 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54485 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_19
  simp only [← c54483, ← c54484, ← c54485] at e_876_19
  have hr := e_876_19
  linear_combination hr

theorem publicBatchWrapper86_f13787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 3) = a (.wire 69 47) * a (.virt 13553) := by
  have c54486 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54487 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54488 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_0
  simp only [← c54486, ← c54487, ← c54488] at e_877_0
  have hr := e_877_0
  linear_combination hr

theorem publicBatchWrapper86_f13788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 7) = a (.wire 69 47) * a (.virt 13554) := by
  have c54489 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54490 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54491 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_1
  simp only [← c54489, ← c54490, ← c54491] at e_877_1
  have hr := e_877_1
  linear_combination hr

theorem publicBatchWrapper86_f13789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 11) = a (.wire 69 47) * a (.virt 13555) := by
  have c54492 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54493 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54494 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_2
  simp only [← c54492, ← c54493, ← c54494] at e_877_2
  have hr := e_877_2
  linear_combination hr

theorem publicBatchWrapper86_f13790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 15) = a (.wire 69 47) * a (.virt 13556) := by
  have c54495 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54496 := (publicBatchWrapper86_copies1703 a h).1
  have c54497 := (publicBatchWrapper86_copies1703 a h).2.1
  have e_877_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_3
  simp only [← c54495, ← c54496, ← c54497] at e_877_3
  have hr := e_877_3
  linear_combination hr

theorem publicBatchWrapper86_f13791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 19) = a (.wire 69 47) * a (.virt 13557) := by
  have c54498 := (publicBatchWrapper86_copies1703 a h).2.2.1
  have c54499 := (publicBatchWrapper86_copies1703 a h).2.2.2.1
  have c54500 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.1
  have e_877_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_4
  simp only [← c54498, ← c54499, ← c54500] at e_877_4
  have hr := e_877_4
  linear_combination hr

theorem publicBatchWrapper86_f13792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 23) = a (.wire 69 47) * a (.virt 13558) := by
  have c54501 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.1
  have c54502 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.1
  have c54503 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.1
  have e_877_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_5
  simp only [← c54501, ← c54502, ← c54503] at e_877_5
  have hr := e_877_5
  linear_combination hr

theorem publicBatchWrapper86_f13793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 27) = a (.wire 69 47) * a (.virt 13559) := by
  have c54504 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.1
  have c54505 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.1
  have c54506 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_877_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_6
  simp only [← c54504, ← c54505, ← c54506] at e_877_6
  have hr := e_877_6
  linear_combination hr

theorem publicBatchWrapper86_f13794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 31) = a (.wire 69 47) * a (.virt 13560) := by
  have c54507 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54508 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54509 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_7
  simp only [← c54507, ← c54508, ← c54509] at e_877_7
  have hr := e_877_7
  linear_combination hr

theorem publicBatchWrapper86_f13795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 35) = a (.wire 69 47) * a (.virt 13561) := by
  have c54510 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54511 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54512 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_8
  simp only [← c54510, ← c54511, ← c54512] at e_877_8
  have hr := e_877_8
  linear_combination hr

theorem publicBatchWrapper86_f13796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 39) = a (.wire 69 47) * a (.virt 13562) := by
  have c54513 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54514 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54515 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_9
  simp only [← c54513, ← c54514, ← c54515] at e_877_9
  have hr := e_877_9
  linear_combination hr

theorem publicBatchWrapper86_f13797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 43) = a (.wire 69 47) * a (.virt 13563) := by
  have c54516 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54517 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54518 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_10
  simp only [← c54516, ← c54517, ← c54518] at e_877_10
  have hr := e_877_10
  linear_combination hr

theorem publicBatchWrapper86_f13798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 47) = a (.wire 69 47) * a (.virt 13564) := by
  have c54519 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54520 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54521 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_11
  simp only [← c54519, ← c54520, ← c54521] at e_877_11
  have hr := e_877_11
  linear_combination hr

theorem publicBatchWrapper86_f13799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 51) = a (.wire 69 47) * a (.virt 13565) := by
  have c54522 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54523 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54524 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_12
  simp only [← c54522, ← c54523, ← c54524] at e_877_12
  have hr := e_877_12
  linear_combination hr

theorem publicBatchWrapper86_f13800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 55) = a (.wire 69 47) * a (.virt 13566) := by
  have c54525 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54526 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54527 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_877_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_13
  simp only [← c54525, ← c54526, ← c54527] at e_877_13
  have hr := e_877_13
  linear_combination hr

theorem publicBatchWrapper86_f13801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 59) = a (.wire 69 47) * a (.virt 13567) := by
  have c54528 := (publicBatchWrapper86_copies1704 a h).1
  have c54529 := (publicBatchWrapper86_copies1704 a h).2.1
  have c54530 := (publicBatchWrapper86_copies1704 a h).2.2.1
  have e_877_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_14
  simp only [← c54528, ← c54529, ← c54530] at e_877_14
  have hr := e_877_14
  linear_combination hr

theorem publicBatchWrapper86_f13802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 63) = a (.wire 69 47) * a (.virt 13568) := by
  have c54531 := (publicBatchWrapper86_copies1704 a h).2.2.2.1
  have c54532 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.1
  have c54533 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.1
  have e_877_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_15
  simp only [← c54531, ← c54532, ← c54533] at e_877_15
  have hr := e_877_15
  linear_combination hr

theorem publicBatchWrapper86_f13803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 67) = a (.wire 69 47) * a (.virt 13569) := by
  have c54534 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.1
  have c54535 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.1
  have c54536 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.1
  have e_877_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_16
  simp only [← c54534, ← c54535, ← c54536] at e_877_16
  have hr := e_877_16
  linear_combination hr

theorem publicBatchWrapper86_f13804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 71) = a (.wire 71 3) * a (.virt 13610) := by
  have c54537 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.1
  have c54538 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54539 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_17
  simp only [← c54537, ← c54538, ← c54539] at e_877_17
  have hr := e_877_17
  linear_combination hr

theorem publicBatchWrapper86_f13805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 75) = a (.wire 71 3) * a (.virt 13611) := by
  have c54540 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54541 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54542 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_18
  simp only [← c54540, ← c54541, ← c54542] at e_877_18
  have hr := e_877_18
  linear_combination hr

theorem publicBatchWrapper86_f13806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 79) = a (.wire 71 3) * a (.virt 13612) := by
  have c54543 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54544 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54545 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_19
  simp only [← c54543, ← c54544, ← c54545] at e_877_19
  have hr := e_877_19
  linear_combination hr

theorem publicBatchWrapper86_f13807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 3) = a (.wire 71 3) * a (.virt 13613) := by
  have c54546 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54547 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54548 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_0
  simp only [← c54546, ← c54547, ← c54548] at e_878_0
  have hr := e_878_0
  linear_combination hr

theorem publicBatchWrapper86_f13808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 7) = a (.wire 71 3) * a (.virt 13614) := by
  have c54549 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54550 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54551 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_1
  simp only [← c54549, ← c54550, ← c54551] at e_878_1
  have hr := e_878_1
  linear_combination hr

theorem publicBatchWrapper86_f13809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 11) = a (.wire 71 3) * a (.virt 13615) := by
  have c54552 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54553 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54554 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_2
  simp only [← c54552, ← c54553, ← c54554] at e_878_2
  have hr := e_878_2
  linear_combination hr

theorem publicBatchWrapper86_f13810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 15) = a (.wire 71 3) * a (.virt 13616) := by
  have c54555 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54556 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54557 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_3
  simp only [← c54555, ← c54556, ← c54557] at e_878_3
  have hr := e_878_3
  linear_combination hr

theorem publicBatchWrapper86_f13811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 19) = a (.wire 71 3) * a (.virt 13617) := by
  have c54558 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54559 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54560 := (publicBatchWrapper86_copies1705 a h).1
  have e_878_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_4
  simp only [← c54558, ← c54559, ← c54560] at e_878_4
  have hr := e_878_4
  linear_combination hr

theorem publicBatchWrapper86_f13812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 23) = a (.wire 71 3) * a (.virt 13618) := by
  have c54561 := (publicBatchWrapper86_copies1705 a h).2.1
  have c54562 := (publicBatchWrapper86_copies1705 a h).2.2.1
  have c54563 := (publicBatchWrapper86_copies1705 a h).2.2.2.1
  have e_878_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_5
  simp only [← c54561, ← c54562, ← c54563] at e_878_5
  have hr := e_878_5
  linear_combination hr

theorem publicBatchWrapper86_f13813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 27) = a (.wire 71 3) * a (.virt 13619) := by
  have c54564 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.1
  have c54565 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.1
  have c54566 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.1
  have e_878_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_6
  simp only [← c54564, ← c54565, ← c54566] at e_878_6
  have hr := e_878_6
  linear_combination hr

theorem publicBatchWrapper86_f13814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 31) = a (.wire 71 3) * a (.virt 13620) := by
  have c54567 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.1
  have c54568 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.1
  have c54569 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.1
  have e_878_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_7
  simp only [← c54567, ← c54568, ← c54569] at e_878_7
  have hr := e_878_7
  linear_combination hr

theorem publicBatchWrapper86_f13815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 35) = a (.wire 71 3) * a (.virt 13621) := by
  have c54570 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54571 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54572 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_8
  simp only [← c54570, ← c54571, ← c54572] at e_878_8
  have hr := e_878_8
  linear_combination hr

theorem publicBatchWrapper86_f13816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 39) = a (.wire 71 3) * a (.virt 13622) := by
  have c54573 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54574 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54575 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_9
  simp only [← c54573, ← c54574, ← c54575] at e_878_9
  have hr := e_878_9
  linear_combination hr

theorem publicBatchWrapper86_f13817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 43) = a (.wire 71 3) * a (.virt 13623) := by
  have c54576 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54577 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54578 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_10
  simp only [← c54576, ← c54577, ← c54578] at e_878_10
  have hr := e_878_10
  linear_combination hr

theorem publicBatchWrapper86_f13818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 47) = a (.wire 71 3) * a (.virt 13624) := by
  have c54579 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54580 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54581 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_11
  simp only [← c54579, ← c54580, ← c54581] at e_878_11
  have hr := e_878_11
  linear_combination hr

theorem publicBatchWrapper86_f13819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 51) = a (.wire 71 3) * a (.virt 13625) := by
  have c54582 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54583 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54584 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_12
  simp only [← c54582, ← c54583, ← c54584] at e_878_12
  have hr := e_878_12
  linear_combination hr

theorem publicBatchWrapper86_f13820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 55) = a (.wire 71 3) * a (.virt 13626) := by
  have c54585 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54586 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54587 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_13
  simp only [← c54585, ← c54586, ← c54587] at e_878_13
  have hr := e_878_13
  linear_combination hr

theorem publicBatchWrapper86_f13821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 59) = a (.wire 71 3) * a (.virt 13627) := by
  have c54588 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54589 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54590 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_14
  simp only [← c54588, ← c54589, ← c54590] at e_878_14
  have hr := e_878_14
  linear_combination hr

theorem publicBatchWrapper86_f13822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 63) = a (.wire 71 3) * a (.virt 13628) := by
  have c54591 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54592 := (publicBatchWrapper86_copies1706 a h).1
  have c54593 := (publicBatchWrapper86_copies1706 a h).2.1
  have e_878_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_15
  simp only [← c54591, ← c54592, ← c54593] at e_878_15
  have hr := e_878_15
  linear_combination hr

theorem publicBatchWrapper86_f13823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 67) = a (.wire 71 3) * a (.virt 13629) := by
  have c54594 := (publicBatchWrapper86_copies1706 a h).2.2.1
  have c54595 := (publicBatchWrapper86_copies1706 a h).2.2.2.1
  have c54596 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.1
  have e_878_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_16
  simp only [← c54594, ← c54595, ← c54596] at e_878_16
  have hr := e_878_16
  linear_combination hr

theorem publicBatchWrapper86_f13824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 71) = a (.wire 71 3) * a (.virt 13630) := by
  have c54597 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.1
  have c54598 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.1
  have c54599 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.1
  have e_878_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_17
  simp only [← c54597, ← c54598, ← c54599] at e_878_17
  have hr := e_878_17
  linear_combination hr

theorem publicBatchWrapper86_f13825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 75) = a (.wire 71 3) * a (.virt 13631) := by
  have c54600 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.1
  have c54601 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.1
  have c54602 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_878_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_18
  simp only [← c54600, ← c54601, ← c54602] at e_878_18
  have hr := e_878_18
  linear_combination hr

end Plonky2Spec.Generated
