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

theorem publicBatchWrapper86_f17826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 79) = a (.wire 38 15) * a (.virt 7192) := by
  have c66603 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66604 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66605 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_19
  simp only [← c66603, ← c66604, ← c66605] at e_1078_19
  have hr := e_1078_19
  linear_combination hr

theorem publicBatchWrapper86_f17827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 3) = a (.wire 38 15) * a (.virt 7193) := by
  have c66606 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66607 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66608 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_0
  simp only [← c66606, ← c66607, ← c66608] at e_1079_0
  have hr := e_1079_0
  linear_combination hr

theorem publicBatchWrapper86_f17828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 7) = a (.wire 38 15) * a (.virt 7194) := by
  have c66609 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66610 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66611 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_1
  simp only [← c66609, ← c66610, ← c66611] at e_1079_1
  have hr := e_1079_1
  linear_combination hr

theorem publicBatchWrapper86_f17829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 11) = a (.wire 38 15) * a (.virt 7195) := by
  have c66612 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66613 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66614 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_2
  simp only [← c66612, ← c66613, ← c66614] at e_1079_2
  have hr := e_1079_2
  linear_combination hr

theorem publicBatchWrapper86_f17830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 15) = a (.wire 38 15) * a (.virt 7196) := by
  have c66615 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66616 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66617 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_3
  simp only [← c66615, ← c66616, ← c66617] at e_1079_3
  have hr := e_1079_3
  linear_combination hr

theorem publicBatchWrapper86_f17831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 19) = a (.wire 38 15) * a (.virt 7197) := by
  have c66618 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66619 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66620 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_4
  simp only [← c66618, ← c66619, ← c66620] at e_1079_4
  have hr := e_1079_4
  linear_combination hr

theorem publicBatchWrapper86_f17832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 23) = a (.wire 38 15) * a (.virt 7198) := by
  have c66621 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66622 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66623 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1079_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_5
  simp only [← c66621, ← c66622, ← c66623] at e_1079_5
  have hr := e_1079_5
  linear_combination hr

theorem publicBatchWrapper86_f17833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 27) = a (.wire 38 15) * a (.virt 7199) := by
  have c66624 := (publicBatchWrapper86_copies2082 a h).1
  have c66625 := (publicBatchWrapper86_copies2082 a h).2.1
  have c66626 := (publicBatchWrapper86_copies2082 a h).2.2.1
  have e_1079_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_6
  simp only [← c66624, ← c66625, ← c66626] at e_1079_6
  have hr := e_1079_6
  linear_combination hr

theorem publicBatchWrapper86_f17834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 31) = a (.wire 38 15) * a (.virt 7200) := by
  have c66627 := (publicBatchWrapper86_copies2082 a h).2.2.2.1
  have c66628 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.1
  have c66629 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.1
  have e_1079_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_7
  simp only [← c66627, ← c66628, ← c66629] at e_1079_7
  have hr := e_1079_7
  linear_combination hr

theorem publicBatchWrapper86_f17835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 35) = a (.wire 38 15) * a (.virt 7201) := by
  have c66630 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.1
  have c66631 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.1
  have c66632 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.1
  have e_1079_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_8
  simp only [← c66630, ← c66631, ← c66632] at e_1079_8
  have hr := e_1079_8
  linear_combination hr

theorem publicBatchWrapper86_f17836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 39) = a (.wire 38 51) * a (.virt 7370) := by
  have c66633 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.1
  have c66634 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66635 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_9
  simp only [← c66633, ← c66634, ← c66635] at e_1079_9
  have hr := e_1079_9
  linear_combination hr

theorem publicBatchWrapper86_f17837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 43) = a (.wire 38 51) * a (.virt 7371) := by
  have c66636 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66637 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66638 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_10
  simp only [← c66636, ← c66637, ← c66638] at e_1079_10
  have hr := e_1079_10
  linear_combination hr

theorem publicBatchWrapper86_f17838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 47) = a (.wire 38 51) * a (.virt 7372) := by
  have c66639 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66640 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66641 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_11
  simp only [← c66639, ← c66640, ← c66641] at e_1079_11
  have hr := e_1079_11
  linear_combination hr

theorem publicBatchWrapper86_f17839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 51) = a (.wire 38 51) * a (.virt 7373) := by
  have c66642 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66643 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66644 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_12
  simp only [← c66642, ← c66643, ← c66644] at e_1079_12
  have hr := e_1079_12
  linear_combination hr

theorem publicBatchWrapper86_f17840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 55) = a (.wire 38 51) * a (.virt 7374) := by
  have c66645 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66646 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66647 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_13
  simp only [← c66645, ← c66646, ← c66647] at e_1079_13
  have hr := e_1079_13
  linear_combination hr

theorem publicBatchWrapper86_f17841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 59) = a (.wire 38 51) * a (.virt 7375) := by
  have c66648 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66649 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66650 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_14
  simp only [← c66648, ← c66649, ← c66650] at e_1079_14
  have hr := e_1079_14
  linear_combination hr

theorem publicBatchWrapper86_f17842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 63) = a (.wire 38 51) * a (.virt 7376) := by
  have c66651 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66652 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66653 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1079_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_15
  simp only [← c66651, ← c66652, ← c66653] at e_1079_15
  have hr := e_1079_15
  linear_combination hr

theorem publicBatchWrapper86_f17843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 67) = a (.wire 38 51) * a (.virt 7377) := by
  have c66654 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66655 := (publicBatchWrapper86_copies2082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66656 := (publicBatchWrapper86_copies2083 a h).1
  have e_1079_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_16
  simp only [← c66654, ← c66655, ← c66656] at e_1079_16
  have hr := e_1079_16
  linear_combination hr

theorem publicBatchWrapper86_f17844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 71) = a (.wire 38 51) * a (.virt 7378) := by
  have c66657 := (publicBatchWrapper86_copies2083 a h).2.1
  have c66658 := (publicBatchWrapper86_copies2083 a h).2.2.1
  have c66659 := (publicBatchWrapper86_copies2083 a h).2.2.2.1
  have e_1079_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_17
  simp only [← c66657, ← c66658, ← c66659] at e_1079_17
  have hr := e_1079_17
  linear_combination hr

theorem publicBatchWrapper86_f17845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 75) = a (.wire 38 51) * a (.virt 7379) := by
  have c66660 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.1
  have c66661 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.1
  have c66662 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.1
  have e_1079_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_18
  simp only [← c66660, ← c66661, ← c66662] at e_1079_18
  have hr := e_1079_18
  linear_combination hr

theorem publicBatchWrapper86_f17846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1079 79) = a (.wire 38 51) * a (.virt 7380) := by
  have c66663 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.1
  have c66664 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.1
  have c66665 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.1
  have e_1079_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1079 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1079_19
  simp only [← c66663, ← c66664, ← c66665] at e_1079_19
  have hr := e_1079_19
  linear_combination hr

theorem publicBatchWrapper86_f17847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 3) = a (.wire 38 51) * a (.virt 7381) := by
  have c66666 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66667 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66668 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_0
  simp only [← c66666, ← c66667, ← c66668] at e_1080_0
  have hr := e_1080_0
  linear_combination hr

theorem publicBatchWrapper86_f17848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 7) = a (.wire 38 51) * a (.virt 7382) := by
  have c66669 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66670 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66671 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_1
  simp only [← c66669, ← c66670, ← c66671] at e_1080_1
  have hr := e_1080_1
  linear_combination hr

theorem publicBatchWrapper86_f17849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 11) = a (.wire 38 51) * a (.virt 7383) := by
  have c66672 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66673 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66674 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_2
  simp only [← c66672, ← c66673, ← c66674] at e_1080_2
  have hr := e_1080_2
  linear_combination hr

theorem publicBatchWrapper86_f17850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 15) = a (.wire 38 51) * a (.virt 7384) := by
  have c66675 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66676 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66677 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_3
  simp only [← c66675, ← c66676, ← c66677] at e_1080_3
  have hr := e_1080_3
  linear_combination hr

theorem publicBatchWrapper86_f17851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 19) = a (.wire 38 51) * a (.virt 7385) := by
  have c66678 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66679 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66680 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_4
  simp only [← c66678, ← c66679, ← c66680] at e_1080_4
  have hr := e_1080_4
  linear_combination hr

theorem publicBatchWrapper86_f17852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 23) = a (.wire 38 51) * a (.virt 7386) := by
  have c66681 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66682 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66683 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_5
  simp only [← c66681, ← c66682, ← c66683] at e_1080_5
  have hr := e_1080_5
  linear_combination hr

theorem publicBatchWrapper86_f17853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 27) = a (.wire 38 51) * a (.virt 7387) := by
  have c66684 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66685 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66686 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_6
  simp only [← c66684, ← c66685, ← c66686] at e_1080_6
  have hr := e_1080_6
  linear_combination hr

theorem publicBatchWrapper86_f17854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 31) = a (.wire 38 51) * a (.virt 7388) := by
  have c66687 := (publicBatchWrapper86_copies2083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66688 := (publicBatchWrapper86_copies2084 a h).1
  have c66689 := (publicBatchWrapper86_copies2084 a h).2.1
  have e_1080_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_7
  simp only [← c66687, ← c66688, ← c66689] at e_1080_7
  have hr := e_1080_7
  linear_combination hr

theorem publicBatchWrapper86_f17855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 35) = a (.wire 38 51) * a (.virt 7389) := by
  have c66690 := (publicBatchWrapper86_copies2084 a h).2.2.1
  have c66691 := (publicBatchWrapper86_copies2084 a h).2.2.2.1
  have c66692 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.1
  have e_1080_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_8
  simp only [← c66690, ← c66691, ← c66692] at e_1080_8
  have hr := e_1080_8
  linear_combination hr

theorem publicBatchWrapper86_f17856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 39) = a (.wire 38 51) * a (.virt 7390) := by
  have c66693 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.1
  have c66694 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.1
  have c66695 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.1
  have e_1080_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_9
  simp only [← c66693, ← c66694, ← c66695] at e_1080_9
  have hr := e_1080_9
  linear_combination hr

theorem publicBatchWrapper86_f17857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 43) = a (.wire 38 51) * a (.virt 7391) := by
  have c66696 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.1
  have c66697 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.1
  have c66698 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1080_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_10
  simp only [← c66696, ← c66697, ← c66698] at e_1080_10
  have hr := e_1080_10
  linear_combination hr

theorem publicBatchWrapper86_f17858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 47) = a (.wire 38 51) * a (.virt 7392) := by
  have c66699 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66700 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66701 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_11
  simp only [← c66699, ← c66700, ← c66701] at e_1080_11
  have hr := e_1080_11
  linear_combination hr

theorem publicBatchWrapper86_f17859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 51) = a (.wire 38 51) * a (.virt 7393) := by
  have c66702 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66703 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66704 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_12
  simp only [← c66702, ← c66703, ← c66704] at e_1080_12
  have hr := e_1080_12
  linear_combination hr

theorem publicBatchWrapper86_f17860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 55) = a (.wire 38 51) * a (.virt 7394) := by
  have c66705 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66706 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66707 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_13
  simp only [← c66705, ← c66706, ← c66707] at e_1080_13
  have hr := e_1080_13
  linear_combination hr

theorem publicBatchWrapper86_f17861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 59) = a (.wire 38 51) * a (.virt 7395) := by
  have c66708 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66709 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66710 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_14
  simp only [← c66708, ← c66709, ← c66710] at e_1080_14
  have hr := e_1080_14
  linear_combination hr

theorem publicBatchWrapper86_f17862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 63) = a (.wire 38 51) * a (.virt 7396) := by
  have c66711 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66712 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66713 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_15
  simp only [← c66711, ← c66712, ← c66713] at e_1080_15
  have hr := e_1080_15
  linear_combination hr

theorem publicBatchWrapper86_f17863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 67) = a (.wire 38 51) * a (.virt 7397) := by
  have c66714 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66715 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66716 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1080_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_16
  simp only [← c66714, ← c66715, ← c66716] at e_1080_16
  have hr := e_1080_16
  linear_combination hr

theorem publicBatchWrapper86_f17864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 71) = a (.wire 38 51) * a (.virt 7398) := by
  have c66717 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66718 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66719 := (publicBatchWrapper86_copies2084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1080_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_17
  simp only [← c66717, ← c66718, ← c66719] at e_1080_17
  have hr := e_1080_17
  linear_combination hr

theorem publicBatchWrapper86_f17865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 75) = a (.wire 38 51) * a (.virt 7399) := by
  have c66720 := (publicBatchWrapper86_copies2085 a h).1
  have c66721 := (publicBatchWrapper86_copies2085 a h).2.1
  have c66722 := (publicBatchWrapper86_copies2085 a h).2.2.1
  have e_1080_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_18
  simp only [← c66720, ← c66721, ← c66722] at e_1080_18
  have hr := e_1080_18
  linear_combination hr

theorem publicBatchWrapper86_f17866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1080 79) = a (.wire 38 51) * a (.virt 7400) := by
  have c66723 := (publicBatchWrapper86_copies2085 a h).2.2.2.1
  have c66724 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.1
  have c66725 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.1
  have e_1080_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1080 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1080_19
  simp only [← c66723, ← c66724, ← c66725] at e_1080_19
  have hr := e_1080_19
  linear_combination hr

theorem publicBatchWrapper86_f17867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 3) = a (.wire 38 51) * a (.virt 7401) := by
  have c66726 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.1
  have c66727 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.1
  have c66728 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.1
  have e_1081_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_0
  simp only [← c66726, ← c66727, ← c66728] at e_1081_0
  have hr := e_1081_0
  linear_combination hr

theorem publicBatchWrapper86_f17868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 7) = a (.wire 40 7) * a (.virt 7570) := by
  have c66729 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.1
  have c66730 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66731 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_1
  simp only [← c66729, ← c66730, ← c66731] at e_1081_1
  have hr := e_1081_1
  linear_combination hr

theorem publicBatchWrapper86_f17869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 11) = a (.wire 40 7) * a (.virt 7571) := by
  have c66732 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66733 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66734 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_2
  simp only [← c66732, ← c66733, ← c66734] at e_1081_2
  have hr := e_1081_2
  linear_combination hr

theorem publicBatchWrapper86_f17870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 15) = a (.wire 40 7) * a (.virt 7572) := by
  have c66735 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66736 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66737 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_3
  simp only [← c66735, ← c66736, ← c66737] at e_1081_3
  have hr := e_1081_3
  linear_combination hr

theorem publicBatchWrapper86_f17871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 19) = a (.wire 40 7) * a (.virt 7573) := by
  have c66738 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66739 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66740 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_4
  simp only [← c66738, ← c66739, ← c66740] at e_1081_4
  have hr := e_1081_4
  linear_combination hr

theorem publicBatchWrapper86_f17872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 23) = a (.wire 40 7) * a (.virt 7574) := by
  have c66741 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66742 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66743 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_5
  simp only [← c66741, ← c66742, ← c66743] at e_1081_5
  have hr := e_1081_5
  linear_combination hr

theorem publicBatchWrapper86_f17873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 27) = a (.wire 40 7) * a (.virt 7575) := by
  have c66744 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66745 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66746 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_6
  simp only [← c66744, ← c66745, ← c66746] at e_1081_6
  have hr := e_1081_6
  linear_combination hr

theorem publicBatchWrapper86_f17874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 31) = a (.wire 40 7) * a (.virt 7576) := by
  have c66747 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66748 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66749 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_7
  simp only [← c66747, ← c66748, ← c66749] at e_1081_7
  have hr := e_1081_7
  linear_combination hr

theorem publicBatchWrapper86_f17875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 35) = a (.wire 40 7) * a (.virt 7577) := by
  have c66750 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66751 := (publicBatchWrapper86_copies2085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66752 := (publicBatchWrapper86_copies2086 a h).1
  have e_1081_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_8
  simp only [← c66750, ← c66751, ← c66752] at e_1081_8
  have hr := e_1081_8
  linear_combination hr

theorem publicBatchWrapper86_f17876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 39) = a (.wire 40 7) * a (.virt 7578) := by
  have c66753 := (publicBatchWrapper86_copies2086 a h).2.1
  have c66754 := (publicBatchWrapper86_copies2086 a h).2.2.1
  have c66755 := (publicBatchWrapper86_copies2086 a h).2.2.2.1
  have e_1081_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_9
  simp only [← c66753, ← c66754, ← c66755] at e_1081_9
  have hr := e_1081_9
  linear_combination hr

theorem publicBatchWrapper86_f17877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 43) = a (.wire 40 7) * a (.virt 7579) := by
  have c66756 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.1
  have c66757 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.1
  have c66758 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.1
  have e_1081_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_10
  simp only [← c66756, ← c66757, ← c66758] at e_1081_10
  have hr := e_1081_10
  linear_combination hr

theorem publicBatchWrapper86_f17878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 47) = a (.wire 40 7) * a (.virt 7580) := by
  have c66759 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.1
  have c66760 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.1
  have c66761 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.1
  have e_1081_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_11
  simp only [← c66759, ← c66760, ← c66761] at e_1081_11
  have hr := e_1081_11
  linear_combination hr

theorem publicBatchWrapper86_f17879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 51) = a (.wire 40 7) * a (.virt 7581) := by
  have c66762 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66763 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66764 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_12
  simp only [← c66762, ← c66763, ← c66764] at e_1081_12
  have hr := e_1081_12
  linear_combination hr

theorem publicBatchWrapper86_f17880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 55) = a (.wire 40 7) * a (.virt 7582) := by
  have c66765 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66766 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66767 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_13
  simp only [← c66765, ← c66766, ← c66767] at e_1081_13
  have hr := e_1081_13
  linear_combination hr

theorem publicBatchWrapper86_f17881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 59) = a (.wire 40 7) * a (.virt 7583) := by
  have c66768 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66769 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66770 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_14
  simp only [← c66768, ← c66769, ← c66770] at e_1081_14
  have hr := e_1081_14
  linear_combination hr

theorem publicBatchWrapper86_f17882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 63) = a (.wire 40 7) * a (.virt 7584) := by
  have c66771 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66772 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66773 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_15
  simp only [← c66771, ← c66772, ← c66773] at e_1081_15
  have hr := e_1081_15
  linear_combination hr

theorem publicBatchWrapper86_f17883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 67) = a (.wire 40 7) * a (.virt 7585) := by
  have c66774 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66775 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66776 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_16
  simp only [← c66774, ← c66775, ← c66776] at e_1081_16
  have hr := e_1081_16
  linear_combination hr

theorem publicBatchWrapper86_f17884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 71) = a (.wire 40 7) * a (.virt 7586) := by
  have c66777 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66778 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66779 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_17
  simp only [← c66777, ← c66778, ← c66779] at e_1081_17
  have hr := e_1081_17
  linear_combination hr

theorem publicBatchWrapper86_f17885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 75) = a (.wire 40 7) * a (.virt 7587) := by
  have c66780 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66781 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66782 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1081_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_18
  simp only [← c66780, ← c66781, ← c66782] at e_1081_18
  have hr := e_1081_18
  linear_combination hr

theorem publicBatchWrapper86_f17886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1081 79) = a (.wire 40 7) * a (.virt 7588) := by
  have c66783 := (publicBatchWrapper86_copies2086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66784 := (publicBatchWrapper86_copies2087 a h).1
  have c66785 := (publicBatchWrapper86_copies2087 a h).2.1
  have e_1081_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1081 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1081_19
  simp only [← c66783, ← c66784, ← c66785] at e_1081_19
  have hr := e_1081_19
  linear_combination hr

theorem publicBatchWrapper86_f17887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 3) = a (.wire 40 7) * a (.virt 7589) := by
  have c66786 := (publicBatchWrapper86_copies2087 a h).2.2.1
  have c66787 := (publicBatchWrapper86_copies2087 a h).2.2.2.1
  have c66788 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.1
  have e_1082_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_0
  simp only [← c66786, ← c66787, ← c66788] at e_1082_0
  have hr := e_1082_0
  linear_combination hr

theorem publicBatchWrapper86_f17888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 7) = a (.wire 40 7) * a (.virt 7590) := by
  have c66789 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.1
  have c66790 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.1
  have c66791 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.1
  have e_1082_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_1
  simp only [← c66789, ← c66790, ← c66791] at e_1082_1
  have hr := e_1082_1
  linear_combination hr

theorem publicBatchWrapper86_f17889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 11) = a (.wire 40 7) * a (.virt 7591) := by
  have c66792 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.1
  have c66793 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.1
  have c66794 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1082_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_2
  simp only [← c66792, ← c66793, ← c66794] at e_1082_2
  have hr := e_1082_2
  linear_combination hr

theorem publicBatchWrapper86_f17890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 15) = a (.wire 40 7) * a (.virt 7592) := by
  have c66795 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66796 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66797 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_3
  simp only [← c66795, ← c66796, ← c66797] at e_1082_3
  have hr := e_1082_3
  linear_combination hr

theorem publicBatchWrapper86_f17891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 19) = a (.wire 40 7) * a (.virt 7593) := by
  have c66798 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66799 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66800 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_4
  simp only [← c66798, ← c66799, ← c66800] at e_1082_4
  have hr := e_1082_4
  linear_combination hr

theorem publicBatchWrapper86_f17892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 23) = a (.wire 40 7) * a (.virt 7594) := by
  have c66801 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66802 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66803 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_5
  simp only [← c66801, ← c66802, ← c66803] at e_1082_5
  have hr := e_1082_5
  linear_combination hr

theorem publicBatchWrapper86_f17893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 27) = a (.wire 40 7) * a (.virt 7595) := by
  have c66804 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66805 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66806 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_6
  simp only [← c66804, ← c66805, ← c66806] at e_1082_6
  have hr := e_1082_6
  linear_combination hr

theorem publicBatchWrapper86_f17894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 31) = a (.wire 40 7) * a (.virt 7596) := by
  have c66807 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66808 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66809 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_7
  simp only [← c66807, ← c66808, ← c66809] at e_1082_7
  have hr := e_1082_7
  linear_combination hr

theorem publicBatchWrapper86_f17895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 35) = a (.wire 40 7) * a (.virt 7597) := by
  have c66810 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66811 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66812 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_8
  simp only [← c66810, ← c66811, ← c66812] at e_1082_8
  have hr := e_1082_8
  linear_combination hr

theorem publicBatchWrapper86_f17896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 39) = a (.wire 40 7) * a (.virt 7598) := by
  have c66813 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66814 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66815 := (publicBatchWrapper86_copies2087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1082_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_9
  simp only [← c66813, ← c66814, ← c66815] at e_1082_9
  have hr := e_1082_9
  linear_combination hr

theorem publicBatchWrapper86_f17897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 43) = a (.wire 40 7) * a (.virt 7599) := by
  have c66816 := (publicBatchWrapper86_copies2088 a h).1
  have c66817 := (publicBatchWrapper86_copies2088 a h).2.1
  have c66818 := (publicBatchWrapper86_copies2088 a h).2.2.1
  have e_1082_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_10
  simp only [← c66816, ← c66817, ← c66818] at e_1082_10
  have hr := e_1082_10
  linear_combination hr

theorem publicBatchWrapper86_f17898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 47) = a (.wire 40 7) * a (.virt 7600) := by
  have c66819 := (publicBatchWrapper86_copies2088 a h).2.2.2.1
  have c66820 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.1
  have c66821 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.1
  have e_1082_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_11
  simp only [← c66819, ← c66820, ← c66821] at e_1082_11
  have hr := e_1082_11
  linear_combination hr

theorem publicBatchWrapper86_f17899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 51) = a (.wire 40 7) * a (.virt 7601) := by
  have c66822 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.1
  have c66823 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.1
  have c66824 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.1
  have e_1082_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_12
  simp only [← c66822, ← c66823, ← c66824] at e_1082_12
  have hr := e_1082_12
  linear_combination hr

theorem publicBatchWrapper86_f17900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 55) = a (.wire 40 43) * a (.virt 7770) := by
  have c66825 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.1
  have c66826 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66827 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_13
  simp only [← c66825, ← c66826, ← c66827] at e_1082_13
  have hr := e_1082_13
  linear_combination hr

theorem publicBatchWrapper86_f17901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 59) = a (.wire 40 43) * a (.virt 7771) := by
  have c66828 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66829 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66830 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_14
  simp only [← c66828, ← c66829, ← c66830] at e_1082_14
  have hr := e_1082_14
  linear_combination hr

theorem publicBatchWrapper86_f17902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 63) = a (.wire 40 43) * a (.virt 7772) := by
  have c66831 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66832 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66833 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_15
  simp only [← c66831, ← c66832, ← c66833] at e_1082_15
  have hr := e_1082_15
  linear_combination hr

theorem publicBatchWrapper86_f17903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 67) = a (.wire 40 43) * a (.virt 7773) := by
  have c66834 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66835 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66836 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_16
  simp only [← c66834, ← c66835, ← c66836] at e_1082_16
  have hr := e_1082_16
  linear_combination hr

theorem publicBatchWrapper86_f17904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 71) = a (.wire 40 43) * a (.virt 7774) := by
  have c66837 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66838 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66839 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_17
  simp only [← c66837, ← c66838, ← c66839] at e_1082_17
  have hr := e_1082_17
  linear_combination hr

theorem publicBatchWrapper86_f17905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 75) = a (.wire 40 43) * a (.virt 7775) := by
  have c66840 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66841 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66842 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_18
  simp only [← c66840, ← c66841, ← c66842] at e_1082_18
  have hr := e_1082_18
  linear_combination hr

theorem publicBatchWrapper86_f17906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1082 79) = a (.wire 40 43) * a (.virt 7776) := by
  have c66843 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66844 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66845 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1082_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1082 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1082_19
  simp only [← c66843, ← c66844, ← c66845] at e_1082_19
  have hr := e_1082_19
  linear_combination hr

theorem publicBatchWrapper86_f17907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 3) = a (.wire 40 43) * a (.virt 7777) := by
  have c66846 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66847 := (publicBatchWrapper86_copies2088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66848 := (publicBatchWrapper86_copies2089 a h).1
  have e_1083_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_0
  simp only [← c66846, ← c66847, ← c66848] at e_1083_0
  have hr := e_1083_0
  linear_combination hr

theorem publicBatchWrapper86_f17908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 7) = a (.wire 40 43) * a (.virt 7778) := by
  have c66849 := (publicBatchWrapper86_copies2089 a h).2.1
  have c66850 := (publicBatchWrapper86_copies2089 a h).2.2.1
  have c66851 := (publicBatchWrapper86_copies2089 a h).2.2.2.1
  have e_1083_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_1
  simp only [← c66849, ← c66850, ← c66851] at e_1083_1
  have hr := e_1083_1
  linear_combination hr

theorem publicBatchWrapper86_f17909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 11) = a (.wire 40 43) * a (.virt 7779) := by
  have c66852 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.1
  have c66853 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.1
  have c66854 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.1
  have e_1083_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_2
  simp only [← c66852, ← c66853, ← c66854] at e_1083_2
  have hr := e_1083_2
  linear_combination hr

theorem publicBatchWrapper86_f17910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 15) = a (.wire 40 43) * a (.virt 7780) := by
  have c66855 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.1
  have c66856 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.1
  have c66857 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.1
  have e_1083_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_3
  simp only [← c66855, ← c66856, ← c66857] at e_1083_3
  have hr := e_1083_3
  linear_combination hr

theorem publicBatchWrapper86_f17911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 19) = a (.wire 40 43) * a (.virt 7781) := by
  have c66858 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66859 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66860 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_4
  simp only [← c66858, ← c66859, ← c66860] at e_1083_4
  have hr := e_1083_4
  linear_combination hr

theorem publicBatchWrapper86_f17912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 23) = a (.wire 40 43) * a (.virt 7782) := by
  have c66861 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66862 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66863 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_5
  simp only [← c66861, ← c66862, ← c66863] at e_1083_5
  have hr := e_1083_5
  linear_combination hr

theorem publicBatchWrapper86_f17913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 27) = a (.wire 40 43) * a (.virt 7783) := by
  have c66864 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66865 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66866 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_6
  simp only [← c66864, ← c66865, ← c66866] at e_1083_6
  have hr := e_1083_6
  linear_combination hr

theorem publicBatchWrapper86_f17914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 31) = a (.wire 40 43) * a (.virt 7784) := by
  have c66867 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66868 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66869 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_7
  simp only [← c66867, ← c66868, ← c66869] at e_1083_7
  have hr := e_1083_7
  linear_combination hr

theorem publicBatchWrapper86_f17915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 35) = a (.wire 40 43) * a (.virt 7785) := by
  have c66870 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66871 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66872 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_8
  simp only [← c66870, ← c66871, ← c66872] at e_1083_8
  have hr := e_1083_8
  linear_combination hr

theorem publicBatchWrapper86_f17916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 39) = a (.wire 40 43) * a (.virt 7786) := by
  have c66873 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66874 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66875 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_9
  simp only [← c66873, ← c66874, ← c66875] at e_1083_9
  have hr := e_1083_9
  linear_combination hr

theorem publicBatchWrapper86_f17917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 43) = a (.wire 40 43) * a (.virt 7787) := by
  have c66876 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66877 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66878 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_10
  simp only [← c66876, ← c66877, ← c66878] at e_1083_10
  have hr := e_1083_10
  linear_combination hr

theorem publicBatchWrapper86_f17918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 47) = a (.wire 40 43) * a (.virt 7788) := by
  have c66879 := (publicBatchWrapper86_copies2089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66880 := (publicBatchWrapper86_copies2090 a h).1
  have c66881 := (publicBatchWrapper86_copies2090 a h).2.1
  have e_1083_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_11
  simp only [← c66879, ← c66880, ← c66881] at e_1083_11
  have hr := e_1083_11
  linear_combination hr

theorem publicBatchWrapper86_f17919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 51) = a (.wire 40 43) * a (.virt 7789) := by
  have c66882 := (publicBatchWrapper86_copies2090 a h).2.2.1
  have c66883 := (publicBatchWrapper86_copies2090 a h).2.2.2.1
  have c66884 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.1
  have e_1083_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_12
  simp only [← c66882, ← c66883, ← c66884] at e_1083_12
  have hr := e_1083_12
  linear_combination hr

theorem publicBatchWrapper86_f17920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 55) = a (.wire 40 43) * a (.virt 7790) := by
  have c66885 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.1
  have c66886 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.1
  have c66887 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.1
  have e_1083_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_13
  simp only [← c66885, ← c66886, ← c66887] at e_1083_13
  have hr := e_1083_13
  linear_combination hr

theorem publicBatchWrapper86_f17921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 59) = a (.wire 40 43) * a (.virt 7791) := by
  have c66888 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.1
  have c66889 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.1
  have c66890 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1083_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_14
  simp only [← c66888, ← c66889, ← c66890] at e_1083_14
  have hr := e_1083_14
  linear_combination hr

theorem publicBatchWrapper86_f17922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 63) = a (.wire 40 43) * a (.virt 7792) := by
  have c66891 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66892 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66893 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_15
  simp only [← c66891, ← c66892, ← c66893] at e_1083_15
  have hr := e_1083_15
  linear_combination hr

theorem publicBatchWrapper86_f17923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 67) = a (.wire 40 43) * a (.virt 7793) := by
  have c66894 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66895 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66896 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_16
  simp only [← c66894, ← c66895, ← c66896] at e_1083_16
  have hr := e_1083_16
  linear_combination hr

theorem publicBatchWrapper86_f17924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 71) = a (.wire 40 43) * a (.virt 7794) := by
  have c66897 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66898 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66899 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_17
  simp only [← c66897, ← c66898, ← c66899] at e_1083_17
  have hr := e_1083_17
  linear_combination hr

theorem publicBatchWrapper86_f17925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 75) = a (.wire 40 43) * a (.virt 7795) := by
  have c66900 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66901 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66902 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_18
  simp only [← c66900, ← c66901, ← c66902] at e_1083_18
  have hr := e_1083_18
  linear_combination hr

theorem publicBatchWrapper86_f17926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1083 79) = a (.wire 40 43) * a (.virt 7796) := by
  have c66903 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66904 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66905 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1083_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1083 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1083_19
  simp only [← c66903, ← c66904, ← c66905] at e_1083_19
  have hr := e_1083_19
  linear_combination hr

theorem publicBatchWrapper86_f17927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 3) = a (.wire 40 43) * a (.virt 7797) := by
  have c66906 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66907 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66908 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_0
  simp only [← c66906, ← c66907, ← c66908] at e_1084_0
  have hr := e_1084_0
  linear_combination hr

theorem publicBatchWrapper86_f17928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 7) = a (.wire 40 43) * a (.virt 7798) := by
  have c66909 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66910 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66911 := (publicBatchWrapper86_copies2090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1084_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_1
  simp only [← c66909, ← c66910, ← c66911] at e_1084_1
  have hr := e_1084_1
  linear_combination hr

theorem publicBatchWrapper86_f17929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 11) = a (.wire 40 43) * a (.virt 7799) := by
  have c66912 := (publicBatchWrapper86_copies2091 a h).1
  have c66913 := (publicBatchWrapper86_copies2091 a h).2.1
  have c66914 := (publicBatchWrapper86_copies2091 a h).2.2.1
  have e_1084_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_2
  simp only [← c66912, ← c66913, ← c66914] at e_1084_2
  have hr := e_1084_2
  linear_combination hr

theorem publicBatchWrapper86_f17930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 15) = a (.wire 40 43) * a (.virt 7800) := by
  have c66915 := (publicBatchWrapper86_copies2091 a h).2.2.2.1
  have c66916 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.1
  have c66917 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.1
  have e_1084_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_3
  simp only [← c66915, ← c66916, ← c66917] at e_1084_3
  have hr := e_1084_3
  linear_combination hr

theorem publicBatchWrapper86_f17931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 19) = a (.wire 40 43) * a (.virt 7801) := by
  have c66918 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.1
  have c66919 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.1
  have c66920 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.1
  have e_1084_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_4
  simp only [← c66918, ← c66919, ← c66920] at e_1084_4
  have hr := e_1084_4
  linear_combination hr

theorem publicBatchWrapper86_f17932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 23) = a (.wire 40 79) * a (.virt 7970) := by
  have c66921 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.1
  have c66922 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66923 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_5
  simp only [← c66921, ← c66922, ← c66923] at e_1084_5
  have hr := e_1084_5
  linear_combination hr

theorem publicBatchWrapper86_f17933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 27) = a (.wire 40 79) * a (.virt 7971) := by
  have c66924 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66925 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66926 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_6
  simp only [← c66924, ← c66925, ← c66926] at e_1084_6
  have hr := e_1084_6
  linear_combination hr

theorem publicBatchWrapper86_f17934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 31) = a (.wire 40 79) * a (.virt 7972) := by
  have c66927 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66928 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66929 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_7
  simp only [← c66927, ← c66928, ← c66929] at e_1084_7
  have hr := e_1084_7
  linear_combination hr

theorem publicBatchWrapper86_f17935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 35) = a (.wire 40 79) * a (.virt 7973) := by
  have c66930 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66931 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66932 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_8
  simp only [← c66930, ← c66931, ← c66932] at e_1084_8
  have hr := e_1084_8
  linear_combination hr

theorem publicBatchWrapper86_f17936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 39) = a (.wire 40 79) * a (.virt 7974) := by
  have c66933 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66934 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66935 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_9
  simp only [← c66933, ← c66934, ← c66935] at e_1084_9
  have hr := e_1084_9
  linear_combination hr

theorem publicBatchWrapper86_f17937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 43) = a (.wire 40 79) * a (.virt 7975) := by
  have c66936 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66937 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66938 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_10
  simp only [← c66936, ← c66937, ← c66938] at e_1084_10
  have hr := e_1084_10
  linear_combination hr

theorem publicBatchWrapper86_f17938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 47) = a (.wire 40 79) * a (.virt 7976) := by
  have c66939 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66940 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66941 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_11
  simp only [← c66939, ← c66940, ← c66941] at e_1084_11
  have hr := e_1084_11
  linear_combination hr

theorem publicBatchWrapper86_f17939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 51) = a (.wire 40 79) * a (.virt 7977) := by
  have c66942 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66943 := (publicBatchWrapper86_copies2091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66944 := (publicBatchWrapper86_copies2092 a h).1
  have e_1084_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_12
  simp only [← c66942, ← c66943, ← c66944] at e_1084_12
  have hr := e_1084_12
  linear_combination hr

theorem publicBatchWrapper86_f17940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 55) = a (.wire 40 79) * a (.virt 7978) := by
  have c66945 := (publicBatchWrapper86_copies2092 a h).2.1
  have c66946 := (publicBatchWrapper86_copies2092 a h).2.2.1
  have c66947 := (publicBatchWrapper86_copies2092 a h).2.2.2.1
  have e_1084_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_13
  simp only [← c66945, ← c66946, ← c66947] at e_1084_13
  have hr := e_1084_13
  linear_combination hr

theorem publicBatchWrapper86_f17941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 59) = a (.wire 40 79) * a (.virt 7979) := by
  have c66948 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.1
  have c66949 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.1
  have c66950 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.1
  have e_1084_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_14
  simp only [← c66948, ← c66949, ← c66950] at e_1084_14
  have hr := e_1084_14
  linear_combination hr

theorem publicBatchWrapper86_f17942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 63) = a (.wire 40 79) * a (.virt 7980) := by
  have c66951 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.1
  have c66952 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.1
  have c66953 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.1
  have e_1084_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_15
  simp only [← c66951, ← c66952, ← c66953] at e_1084_15
  have hr := e_1084_15
  linear_combination hr

theorem publicBatchWrapper86_f17943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 67) = a (.wire 40 79) * a (.virt 7981) := by
  have c66954 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66955 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66956 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_16
  simp only [← c66954, ← c66955, ← c66956] at e_1084_16
  have hr := e_1084_16
  linear_combination hr

theorem publicBatchWrapper86_f17944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 71) = a (.wire 40 79) * a (.virt 7982) := by
  have c66957 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66958 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66959 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_17
  simp only [← c66957, ← c66958, ← c66959] at e_1084_17
  have hr := e_1084_17
  linear_combination hr

theorem publicBatchWrapper86_f17945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 75) = a (.wire 40 79) * a (.virt 7983) := by
  have c66960 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66961 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66962 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_18
  simp only [← c66960, ← c66961, ← c66962] at e_1084_18
  have hr := e_1084_18
  linear_combination hr

theorem publicBatchWrapper86_f17946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1084 79) = a (.wire 40 79) * a (.virt 7984) := by
  have c66963 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66964 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66965 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1084_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1084 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1084_19
  simp only [← c66963, ← c66964, ← c66965] at e_1084_19
  have hr := e_1084_19
  linear_combination hr

theorem publicBatchWrapper86_f17947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 3) = a (.wire 40 79) * a (.virt 7985) := by
  have c66966 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66967 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66968 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_0
  simp only [← c66966, ← c66967, ← c66968] at e_1085_0
  have hr := e_1085_0
  linear_combination hr

theorem publicBatchWrapper86_f17948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 7) = a (.wire 40 79) * a (.virt 7986) := by
  have c66969 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66970 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66971 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_1
  simp only [← c66969, ← c66970, ← c66971] at e_1085_1
  have hr := e_1085_1
  linear_combination hr

theorem publicBatchWrapper86_f17949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 11) = a (.wire 40 79) * a (.virt 7987) := by
  have c66972 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66973 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66974 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_2
  simp only [← c66972, ← c66973, ← c66974] at e_1085_2
  have hr := e_1085_2
  linear_combination hr

theorem publicBatchWrapper86_f17950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 15) = a (.wire 40 79) * a (.virt 7988) := by
  have c66975 := (publicBatchWrapper86_copies2092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66976 := (publicBatchWrapper86_copies2093 a h).1
  have c66977 := (publicBatchWrapper86_copies2093 a h).2.1
  have e_1085_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_3
  simp only [← c66975, ← c66976, ← c66977] at e_1085_3
  have hr := e_1085_3
  linear_combination hr

theorem publicBatchWrapper86_f17951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 19) = a (.wire 40 79) * a (.virt 7989) := by
  have c66978 := (publicBatchWrapper86_copies2093 a h).2.2.1
  have c66979 := (publicBatchWrapper86_copies2093 a h).2.2.2.1
  have c66980 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.1
  have e_1085_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_4
  simp only [← c66978, ← c66979, ← c66980] at e_1085_4
  have hr := e_1085_4
  linear_combination hr

theorem publicBatchWrapper86_f17952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 23) = a (.wire 40 79) * a (.virt 7990) := by
  have c66981 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.1
  have c66982 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.1
  have c66983 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.1
  have e_1085_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_5
  simp only [← c66981, ← c66982, ← c66983] at e_1085_5
  have hr := e_1085_5
  linear_combination hr

theorem publicBatchWrapper86_f17953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 27) = a (.wire 40 79) * a (.virt 7991) := by
  have c66984 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.1
  have c66985 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.1
  have c66986 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1085_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_6
  simp only [← c66984, ← c66985, ← c66986] at e_1085_6
  have hr := e_1085_6
  linear_combination hr

theorem publicBatchWrapper86_f17954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 31) = a (.wire 40 79) * a (.virt 7992) := by
  have c66987 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66988 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66989 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_7
  simp only [← c66987, ← c66988, ← c66989] at e_1085_7
  have hr := e_1085_7
  linear_combination hr

theorem publicBatchWrapper86_f17955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 35) = a (.wire 40 79) * a (.virt 7993) := by
  have c66990 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66991 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66992 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_8
  simp only [← c66990, ← c66991, ← c66992] at e_1085_8
  have hr := e_1085_8
  linear_combination hr

theorem publicBatchWrapper86_f17956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 39) = a (.wire 40 79) * a (.virt 7994) := by
  have c66993 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66994 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66995 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_9
  simp only [← c66993, ← c66994, ← c66995] at e_1085_9
  have hr := e_1085_9
  linear_combination hr

theorem publicBatchWrapper86_f17957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 43) = a (.wire 40 79) * a (.virt 7995) := by
  have c66996 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66997 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66998 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_10
  simp only [← c66996, ← c66997, ← c66998] at e_1085_10
  have hr := e_1085_10
  linear_combination hr

theorem publicBatchWrapper86_f17958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 47) = a (.wire 40 79) * a (.virt 7996) := by
  have c66999 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67000 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67001 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_11
  simp only [← c66999, ← c67000, ← c67001] at e_1085_11
  have hr := e_1085_11
  linear_combination hr

theorem publicBatchWrapper86_f17959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 51) = a (.wire 40 79) * a (.virt 7997) := by
  have c67002 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67003 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67004 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_12
  simp only [← c67002, ← c67003, ← c67004] at e_1085_12
  have hr := e_1085_12
  linear_combination hr

theorem publicBatchWrapper86_f17960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 55) = a (.wire 40 79) * a (.virt 7998) := by
  have c67005 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67006 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67007 := (publicBatchWrapper86_copies2093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1085_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_13
  simp only [← c67005, ← c67006, ← c67007] at e_1085_13
  have hr := e_1085_13
  linear_combination hr

theorem publicBatchWrapper86_f17961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 59) = a (.wire 40 79) * a (.virt 7999) := by
  have c67008 := (publicBatchWrapper86_copies2094 a h).1
  have c67009 := (publicBatchWrapper86_copies2094 a h).2.1
  have c67010 := (publicBatchWrapper86_copies2094 a h).2.2.1
  have e_1085_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_14
  simp only [← c67008, ← c67009, ← c67010] at e_1085_14
  have hr := e_1085_14
  linear_combination hr

theorem publicBatchWrapper86_f17962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 63) = a (.wire 40 79) * a (.virt 8000) := by
  have c67011 := (publicBatchWrapper86_copies2094 a h).2.2.2.1
  have c67012 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.1
  have c67013 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.1
  have e_1085_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_15
  simp only [← c67011, ← c67012, ← c67013] at e_1085_15
  have hr := e_1085_15
  linear_combination hr

theorem publicBatchWrapper86_f17963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 67) = a (.wire 40 79) * a (.virt 8001) := by
  have c67014 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.1
  have c67015 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.1
  have c67016 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.1
  have e_1085_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_16
  simp only [← c67014, ← c67015, ← c67016] at e_1085_16
  have hr := e_1085_16
  linear_combination hr

theorem publicBatchWrapper86_f17964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 71) = a (.wire 42 35) * a (.virt 8170) := by
  have c67017 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.1
  have c67018 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67019 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_17
  simp only [← c67017, ← c67018, ← c67019] at e_1085_17
  have hr := e_1085_17
  linear_combination hr

theorem publicBatchWrapper86_f17965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 75) = a (.wire 42 35) * a (.virt 8171) := by
  have c67020 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67021 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67022 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_18
  simp only [← c67020, ← c67021, ← c67022] at e_1085_18
  have hr := e_1085_18
  linear_combination hr

theorem publicBatchWrapper86_f17966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1085 79) = a (.wire 42 35) * a (.virt 8172) := by
  have c67023 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67024 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67025 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1085_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1085 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1085_19
  simp only [← c67023, ← c67024, ← c67025] at e_1085_19
  have hr := e_1085_19
  linear_combination hr

theorem publicBatchWrapper86_f17967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 3) = a (.wire 42 35) * a (.virt 8173) := by
  have c67026 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67027 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67028 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_0
  simp only [← c67026, ← c67027, ← c67028] at e_1086_0
  have hr := e_1086_0
  linear_combination hr

theorem publicBatchWrapper86_f17968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 7) = a (.wire 42 35) * a (.virt 8174) := by
  have c67029 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67030 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67031 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_1
  simp only [← c67029, ← c67030, ← c67031] at e_1086_1
  have hr := e_1086_1
  linear_combination hr

theorem publicBatchWrapper86_f17969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 11) = a (.wire 42 35) * a (.virt 8175) := by
  have c67032 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67033 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67034 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_2
  simp only [← c67032, ← c67033, ← c67034] at e_1086_2
  have hr := e_1086_2
  linear_combination hr

theorem publicBatchWrapper86_f17970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 15) = a (.wire 42 35) * a (.virt 8176) := by
  have c67035 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67036 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67037 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_3
  simp only [← c67035, ← c67036, ← c67037] at e_1086_3
  have hr := e_1086_3
  linear_combination hr

theorem publicBatchWrapper86_f17971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 19) = a (.wire 42 35) * a (.virt 8177) := by
  have c67038 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67039 := (publicBatchWrapper86_copies2094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67040 := (publicBatchWrapper86_copies2095 a h).1
  have e_1086_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_4
  simp only [← c67038, ← c67039, ← c67040] at e_1086_4
  have hr := e_1086_4
  linear_combination hr

theorem publicBatchWrapper86_f17972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 23) = a (.wire 42 35) * a (.virt 8178) := by
  have c67041 := (publicBatchWrapper86_copies2095 a h).2.1
  have c67042 := (publicBatchWrapper86_copies2095 a h).2.2.1
  have c67043 := (publicBatchWrapper86_copies2095 a h).2.2.2.1
  have e_1086_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_5
  simp only [← c67041, ← c67042, ← c67043] at e_1086_5
  have hr := e_1086_5
  linear_combination hr

theorem publicBatchWrapper86_f17973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 27) = a (.wire 42 35) * a (.virt 8179) := by
  have c67044 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.1
  have c67045 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.1
  have c67046 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.1
  have e_1086_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_6
  simp only [← c67044, ← c67045, ← c67046] at e_1086_6
  have hr := e_1086_6
  linear_combination hr

theorem publicBatchWrapper86_f17974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 31) = a (.wire 42 35) * a (.virt 8180) := by
  have c67047 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.1
  have c67048 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.1
  have c67049 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.1
  have e_1086_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_7
  simp only [← c67047, ← c67048, ← c67049] at e_1086_7
  have hr := e_1086_7
  linear_combination hr

theorem publicBatchWrapper86_f17975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 35) = a (.wire 42 35) * a (.virt 8181) := by
  have c67050 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67051 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67052 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_8
  simp only [← c67050, ← c67051, ← c67052] at e_1086_8
  have hr := e_1086_8
  linear_combination hr

theorem publicBatchWrapper86_f17976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 39) = a (.wire 42 35) * a (.virt 8182) := by
  have c67053 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67054 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67055 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_9
  simp only [← c67053, ← c67054, ← c67055] at e_1086_9
  have hr := e_1086_9
  linear_combination hr

theorem publicBatchWrapper86_f17977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 43) = a (.wire 42 35) * a (.virt 8183) := by
  have c67056 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67057 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67058 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_10
  simp only [← c67056, ← c67057, ← c67058] at e_1086_10
  have hr := e_1086_10
  linear_combination hr

theorem publicBatchWrapper86_f17978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 47) = a (.wire 42 35) * a (.virt 8184) := by
  have c67059 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67060 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67061 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_11
  simp only [← c67059, ← c67060, ← c67061] at e_1086_11
  have hr := e_1086_11
  linear_combination hr

theorem publicBatchWrapper86_f17979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 51) = a (.wire 42 35) * a (.virt 8185) := by
  have c67062 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67063 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67064 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_12
  simp only [← c67062, ← c67063, ← c67064] at e_1086_12
  have hr := e_1086_12
  linear_combination hr

theorem publicBatchWrapper86_f17980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 55) = a (.wire 42 35) * a (.virt 8186) := by
  have c67065 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67066 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67067 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_13
  simp only [← c67065, ← c67066, ← c67067] at e_1086_13
  have hr := e_1086_13
  linear_combination hr

theorem publicBatchWrapper86_f17981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 59) = a (.wire 42 35) * a (.virt 8187) := by
  have c67068 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67069 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67070 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_14
  simp only [← c67068, ← c67069, ← c67070] at e_1086_14
  have hr := e_1086_14
  linear_combination hr

theorem publicBatchWrapper86_f17982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 63) = a (.wire 42 35) * a (.virt 8188) := by
  have c67071 := (publicBatchWrapper86_copies2095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67072 := (publicBatchWrapper86_copies2096 a h).1
  have c67073 := (publicBatchWrapper86_copies2096 a h).2.1
  have e_1086_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_15
  simp only [← c67071, ← c67072, ← c67073] at e_1086_15
  have hr := e_1086_15
  linear_combination hr

theorem publicBatchWrapper86_f17983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 67) = a (.wire 42 35) * a (.virt 8189) := by
  have c67074 := (publicBatchWrapper86_copies2096 a h).2.2.1
  have c67075 := (publicBatchWrapper86_copies2096 a h).2.2.2.1
  have c67076 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.1
  have e_1086_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_16
  simp only [← c67074, ← c67075, ← c67076] at e_1086_16
  have hr := e_1086_16
  linear_combination hr

theorem publicBatchWrapper86_f17984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 71) = a (.wire 42 35) * a (.virt 8190) := by
  have c67077 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.1
  have c67078 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.1
  have c67079 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.1
  have e_1086_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_17
  simp only [← c67077, ← c67078, ← c67079] at e_1086_17
  have hr := e_1086_17
  linear_combination hr

theorem publicBatchWrapper86_f17985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 75) = a (.wire 42 35) * a (.virt 8191) := by
  have c67080 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.1
  have c67081 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.1
  have c67082 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1086_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_18
  simp only [← c67080, ← c67081, ← c67082] at e_1086_18
  have hr := e_1086_18
  linear_combination hr

theorem publicBatchWrapper86_f17986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1086 79) = a (.wire 42 35) * a (.virt 8192) := by
  have c67083 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67084 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67085 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1086_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1086 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1086_19
  simp only [← c67083, ← c67084, ← c67085] at e_1086_19
  have hr := e_1086_19
  linear_combination hr

theorem publicBatchWrapper86_f17987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 3) = a (.wire 42 35) * a (.virt 8193) := by
  have c67086 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67087 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67088 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_0
  simp only [← c67086, ← c67087, ← c67088] at e_1087_0
  have hr := e_1087_0
  linear_combination hr

theorem publicBatchWrapper86_f17988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 7) = a (.wire 42 35) * a (.virt 8194) := by
  have c67089 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67090 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67091 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_1
  simp only [← c67089, ← c67090, ← c67091] at e_1087_1
  have hr := e_1087_1
  linear_combination hr

theorem publicBatchWrapper86_f17989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 11) = a (.wire 42 35) * a (.virt 8195) := by
  have c67092 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67093 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67094 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_2
  simp only [← c67092, ← c67093, ← c67094] at e_1087_2
  have hr := e_1087_2
  linear_combination hr

theorem publicBatchWrapper86_f17990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 15) = a (.wire 42 35) * a (.virt 8196) := by
  have c67095 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67096 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67097 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_3
  simp only [← c67095, ← c67096, ← c67097] at e_1087_3
  have hr := e_1087_3
  linear_combination hr

theorem publicBatchWrapper86_f17991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 19) = a (.wire 42 35) * a (.virt 8197) := by
  have c67098 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67099 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67100 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_4
  simp only [← c67098, ← c67099, ← c67100] at e_1087_4
  have hr := e_1087_4
  linear_combination hr

theorem publicBatchWrapper86_f17992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 23) = a (.wire 42 35) * a (.virt 8198) := by
  have c67101 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67102 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67103 := (publicBatchWrapper86_copies2096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1087_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_5
  simp only [← c67101, ← c67102, ← c67103] at e_1087_5
  have hr := e_1087_5
  linear_combination hr

theorem publicBatchWrapper86_f17993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 27) = a (.wire 42 35) * a (.virt 8199) := by
  have c67104 := (publicBatchWrapper86_copies2097 a h).1
  have c67105 := (publicBatchWrapper86_copies2097 a h).2.1
  have c67106 := (publicBatchWrapper86_copies2097 a h).2.2.1
  have e_1087_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_6
  simp only [← c67104, ← c67105, ← c67106] at e_1087_6
  have hr := e_1087_6
  linear_combination hr

theorem publicBatchWrapper86_f17994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 31) = a (.wire 42 35) * a (.virt 8200) := by
  have c67107 := (publicBatchWrapper86_copies2097 a h).2.2.2.1
  have c67108 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.1
  have c67109 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.1
  have e_1087_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_7
  simp only [← c67107, ← c67108, ← c67109] at e_1087_7
  have hr := e_1087_7
  linear_combination hr

theorem publicBatchWrapper86_f17995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 35) = a (.wire 42 35) * a (.virt 8201) := by
  have c67110 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.1
  have c67111 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.1
  have c67112 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.1
  have e_1087_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_8
  simp only [← c67110, ← c67111, ← c67112] at e_1087_8
  have hr := e_1087_8
  linear_combination hr

theorem publicBatchWrapper86_f17996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 39) = a (.wire 42 71) * a (.virt 8370) := by
  have c67113 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.1
  have c67114 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67115 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_9
  simp only [← c67113, ← c67114, ← c67115] at e_1087_9
  have hr := e_1087_9
  linear_combination hr

theorem publicBatchWrapper86_f17997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 43) = a (.wire 42 71) * a (.virt 8371) := by
  have c67116 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67117 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67118 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_10
  simp only [← c67116, ← c67117, ← c67118] at e_1087_10
  have hr := e_1087_10
  linear_combination hr

theorem publicBatchWrapper86_f17998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 47) = a (.wire 42 71) * a (.virt 8372) := by
  have c67119 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67120 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67121 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_11
  simp only [← c67119, ← c67120, ← c67121] at e_1087_11
  have hr := e_1087_11
  linear_combination hr

theorem publicBatchWrapper86_f17999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 51) = a (.wire 42 71) * a (.virt 8373) := by
  have c67122 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67123 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67124 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_12
  simp only [← c67122, ← c67123, ← c67124] at e_1087_12
  have hr := e_1087_12
  linear_combination hr

theorem publicBatchWrapper86_f18000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 55) = a (.wire 42 71) * a (.virt 8374) := by
  have c67125 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67126 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67127 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_13
  simp only [← c67125, ← c67126, ← c67127] at e_1087_13
  have hr := e_1087_13
  linear_combination hr

theorem publicBatchWrapper86_f18001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 59) = a (.wire 42 71) * a (.virt 8375) := by
  have c67128 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67129 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67130 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_14
  simp only [← c67128, ← c67129, ← c67130] at e_1087_14
  have hr := e_1087_14
  linear_combination hr

theorem publicBatchWrapper86_f18002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 63) = a (.wire 42 71) * a (.virt 8376) := by
  have c67131 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67132 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67133 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1087_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_15
  simp only [← c67131, ← c67132, ← c67133] at e_1087_15
  have hr := e_1087_15
  linear_combination hr

theorem publicBatchWrapper86_f18003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 67) = a (.wire 42 71) * a (.virt 8377) := by
  have c67134 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67135 := (publicBatchWrapper86_copies2097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67136 := (publicBatchWrapper86_copies2098 a h).1
  have e_1087_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_16
  simp only [← c67134, ← c67135, ← c67136] at e_1087_16
  have hr := e_1087_16
  linear_combination hr

theorem publicBatchWrapper86_f18004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 71) = a (.wire 42 71) * a (.virt 8378) := by
  have c67137 := (publicBatchWrapper86_copies2098 a h).2.1
  have c67138 := (publicBatchWrapper86_copies2098 a h).2.2.1
  have c67139 := (publicBatchWrapper86_copies2098 a h).2.2.2.1
  have e_1087_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_17
  simp only [← c67137, ← c67138, ← c67139] at e_1087_17
  have hr := e_1087_17
  linear_combination hr

theorem publicBatchWrapper86_f18005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 75) = a (.wire 42 71) * a (.virt 8379) := by
  have c67140 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.1
  have c67141 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.1
  have c67142 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.1
  have e_1087_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_18
  simp only [← c67140, ← c67141, ← c67142] at e_1087_18
  have hr := e_1087_18
  linear_combination hr

theorem publicBatchWrapper86_f18006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1087 79) = a (.wire 42 71) * a (.virt 8380) := by
  have c67143 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.1
  have c67144 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.1
  have c67145 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.1
  have e_1087_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1087 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1087_19
  simp only [← c67143, ← c67144, ← c67145] at e_1087_19
  have hr := e_1087_19
  linear_combination hr

theorem publicBatchWrapper86_f18007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 3) = a (.wire 42 71) * a (.virt 8381) := by
  have c67146 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67147 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67148 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_0
  simp only [← c67146, ← c67147, ← c67148] at e_1088_0
  have hr := e_1088_0
  linear_combination hr

theorem publicBatchWrapper86_f18008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 7) = a (.wire 42 71) * a (.virt 8382) := by
  have c67149 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67150 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67151 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_1
  simp only [← c67149, ← c67150, ← c67151] at e_1088_1
  have hr := e_1088_1
  linear_combination hr

theorem publicBatchWrapper86_f18009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 11) = a (.wire 42 71) * a (.virt 8383) := by
  have c67152 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67153 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67154 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_2
  simp only [← c67152, ← c67153, ← c67154] at e_1088_2
  have hr := e_1088_2
  linear_combination hr

theorem publicBatchWrapper86_f18010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 15) = a (.wire 42 71) * a (.virt 8384) := by
  have c67155 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67156 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67157 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_3
  simp only [← c67155, ← c67156, ← c67157] at e_1088_3
  have hr := e_1088_3
  linear_combination hr

theorem publicBatchWrapper86_f18011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 19) = a (.wire 42 71) * a (.virt 8385) := by
  have c67158 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67159 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67160 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_4
  simp only [← c67158, ← c67159, ← c67160] at e_1088_4
  have hr := e_1088_4
  linear_combination hr

theorem publicBatchWrapper86_f18012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 23) = a (.wire 42 71) * a (.virt 8386) := by
  have c67161 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67162 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67163 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_5
  simp only [← c67161, ← c67162, ← c67163] at e_1088_5
  have hr := e_1088_5
  linear_combination hr

theorem publicBatchWrapper86_f18013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 27) = a (.wire 42 71) * a (.virt 8387) := by
  have c67164 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67165 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67166 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_6
  simp only [← c67164, ← c67165, ← c67166] at e_1088_6
  have hr := e_1088_6
  linear_combination hr

theorem publicBatchWrapper86_f18014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 31) = a (.wire 42 71) * a (.virt 8388) := by
  have c67167 := (publicBatchWrapper86_copies2098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67168 := (publicBatchWrapper86_copies2099 a h).1
  have c67169 := (publicBatchWrapper86_copies2099 a h).2.1
  have e_1088_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_7
  simp only [← c67167, ← c67168, ← c67169] at e_1088_7
  have hr := e_1088_7
  linear_combination hr

theorem publicBatchWrapper86_f18015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 35) = a (.wire 42 71) * a (.virt 8389) := by
  have c67170 := (publicBatchWrapper86_copies2099 a h).2.2.1
  have c67171 := (publicBatchWrapper86_copies2099 a h).2.2.2.1
  have c67172 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.1
  have e_1088_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_8
  simp only [← c67170, ← c67171, ← c67172] at e_1088_8
  have hr := e_1088_8
  linear_combination hr

theorem publicBatchWrapper86_f18016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 39) = a (.wire 42 71) * a (.virt 8390) := by
  have c67173 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.1
  have c67174 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.1
  have c67175 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.1
  have e_1088_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_9
  simp only [← c67173, ← c67174, ← c67175] at e_1088_9
  have hr := e_1088_9
  linear_combination hr

theorem publicBatchWrapper86_f18017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 43) = a (.wire 42 71) * a (.virt 8391) := by
  have c67176 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.1
  have c67177 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.1
  have c67178 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1088_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_10
  simp only [← c67176, ← c67177, ← c67178] at e_1088_10
  have hr := e_1088_10
  linear_combination hr

theorem publicBatchWrapper86_f18018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 47) = a (.wire 42 71) * a (.virt 8392) := by
  have c67179 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67180 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67181 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_11
  simp only [← c67179, ← c67180, ← c67181] at e_1088_11
  have hr := e_1088_11
  linear_combination hr

theorem publicBatchWrapper86_f18019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 51) = a (.wire 42 71) * a (.virt 8393) := by
  have c67182 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67183 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67184 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_12
  simp only [← c67182, ← c67183, ← c67184] at e_1088_12
  have hr := e_1088_12
  linear_combination hr

theorem publicBatchWrapper86_f18020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 55) = a (.wire 42 71) * a (.virt 8394) := by
  have c67185 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67186 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67187 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_13
  simp only [← c67185, ← c67186, ← c67187] at e_1088_13
  have hr := e_1088_13
  linear_combination hr

theorem publicBatchWrapper86_f18021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 59) = a (.wire 42 71) * a (.virt 8395) := by
  have c67188 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67189 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67190 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_14
  simp only [← c67188, ← c67189, ← c67190] at e_1088_14
  have hr := e_1088_14
  linear_combination hr

theorem publicBatchWrapper86_f18022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 63) = a (.wire 42 71) * a (.virt 8396) := by
  have c67191 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67192 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67193 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_15
  simp only [← c67191, ← c67192, ← c67193] at e_1088_15
  have hr := e_1088_15
  linear_combination hr

theorem publicBatchWrapper86_f18023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 67) = a (.wire 42 71) * a (.virt 8397) := by
  have c67194 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67195 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67196 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1088_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_16
  simp only [← c67194, ← c67195, ← c67196] at e_1088_16
  have hr := e_1088_16
  linear_combination hr

theorem publicBatchWrapper86_f18024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 71) = a (.wire 42 71) * a (.virt 8398) := by
  have c67197 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67198 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67199 := (publicBatchWrapper86_copies2099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1088_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_17
  simp only [← c67197, ← c67198, ← c67199] at e_1088_17
  have hr := e_1088_17
  linear_combination hr

theorem publicBatchWrapper86_f18025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 75) = a (.wire 42 71) * a (.virt 8399) := by
  have c67200 := (publicBatchWrapper86_copies2100 a h).1
  have c67201 := (publicBatchWrapper86_copies2100 a h).2.1
  have c67202 := (publicBatchWrapper86_copies2100 a h).2.2.1
  have e_1088_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_18
  simp only [← c67200, ← c67201, ← c67202] at e_1088_18
  have hr := e_1088_18
  linear_combination hr

theorem publicBatchWrapper86_f18026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1088 79) = a (.wire 42 71) * a (.virt 8400) := by
  have c67203 := (publicBatchWrapper86_copies2100 a h).2.2.2.1
  have c67204 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.1
  have c67205 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.1
  have e_1088_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1088 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1088_19
  simp only [← c67203, ← c67204, ← c67205] at e_1088_19
  have hr := e_1088_19
  linear_combination hr

theorem publicBatchWrapper86_f18027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 3) = a (.wire 42 71) * a (.virt 8401) := by
  have c67206 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.1
  have c67207 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.1
  have c67208 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.1
  have e_1089_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_0
  simp only [← c67206, ← c67207, ← c67208] at e_1089_0
  have hr := e_1089_0
  linear_combination hr

theorem publicBatchWrapper86_f18028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 7) = a (.wire 44 27) * a (.virt 8570) := by
  have c67209 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.1
  have c67210 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67211 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_1
  simp only [← c67209, ← c67210, ← c67211] at e_1089_1
  have hr := e_1089_1
  linear_combination hr

theorem publicBatchWrapper86_f18029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 11) = a (.wire 44 27) * a (.virt 8571) := by
  have c67212 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67213 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67214 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_2
  simp only [← c67212, ← c67213, ← c67214] at e_1089_2
  have hr := e_1089_2
  linear_combination hr

theorem publicBatchWrapper86_f18030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 15) = a (.wire 44 27) * a (.virt 8572) := by
  have c67215 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67216 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67217 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_3
  simp only [← c67215, ← c67216, ← c67217] at e_1089_3
  have hr := e_1089_3
  linear_combination hr

theorem publicBatchWrapper86_f18031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 19) = a (.wire 44 27) * a (.virt 8573) := by
  have c67218 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67219 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67220 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_4
  simp only [← c67218, ← c67219, ← c67220] at e_1089_4
  have hr := e_1089_4
  linear_combination hr

theorem publicBatchWrapper86_f18032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 23) = a (.wire 44 27) * a (.virt 8574) := by
  have c67221 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67222 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67223 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_5
  simp only [← c67221, ← c67222, ← c67223] at e_1089_5
  have hr := e_1089_5
  linear_combination hr

theorem publicBatchWrapper86_f18033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 27) = a (.wire 44 27) * a (.virt 8575) := by
  have c67224 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67225 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67226 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_6
  simp only [← c67224, ← c67225, ← c67226] at e_1089_6
  have hr := e_1089_6
  linear_combination hr

theorem publicBatchWrapper86_f18034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 31) = a (.wire 44 27) * a (.virt 8576) := by
  have c67227 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67228 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67229 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_7
  simp only [← c67227, ← c67228, ← c67229] at e_1089_7
  have hr := e_1089_7
  linear_combination hr

theorem publicBatchWrapper86_f18035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 35) = a (.wire 44 27) * a (.virt 8577) := by
  have c67230 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67231 := (publicBatchWrapper86_copies2100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67232 := (publicBatchWrapper86_copies2101 a h).1
  have e_1089_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_8
  simp only [← c67230, ← c67231, ← c67232] at e_1089_8
  have hr := e_1089_8
  linear_combination hr

theorem publicBatchWrapper86_f18036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 39) = a (.wire 44 27) * a (.virt 8578) := by
  have c67233 := (publicBatchWrapper86_copies2101 a h).2.1
  have c67234 := (publicBatchWrapper86_copies2101 a h).2.2.1
  have c67235 := (publicBatchWrapper86_copies2101 a h).2.2.2.1
  have e_1089_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_9
  simp only [← c67233, ← c67234, ← c67235] at e_1089_9
  have hr := e_1089_9
  linear_combination hr

theorem publicBatchWrapper86_f18037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 43) = a (.wire 44 27) * a (.virt 8579) := by
  have c67236 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.1
  have c67237 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.1
  have c67238 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.1
  have e_1089_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_10
  simp only [← c67236, ← c67237, ← c67238] at e_1089_10
  have hr := e_1089_10
  linear_combination hr

theorem publicBatchWrapper86_f18038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 47) = a (.wire 44 27) * a (.virt 8580) := by
  have c67239 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.1
  have c67240 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.1
  have c67241 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.1
  have e_1089_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_11
  simp only [← c67239, ← c67240, ← c67241] at e_1089_11
  have hr := e_1089_11
  linear_combination hr

theorem publicBatchWrapper86_f18039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 51) = a (.wire 44 27) * a (.virt 8581) := by
  have c67242 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67243 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67244 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_12
  simp only [← c67242, ← c67243, ← c67244] at e_1089_12
  have hr := e_1089_12
  linear_combination hr

theorem publicBatchWrapper86_f18040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 55) = a (.wire 44 27) * a (.virt 8582) := by
  have c67245 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67246 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67247 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_13
  simp only [← c67245, ← c67246, ← c67247] at e_1089_13
  have hr := e_1089_13
  linear_combination hr

theorem publicBatchWrapper86_f18041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 59) = a (.wire 44 27) * a (.virt 8583) := by
  have c67248 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67249 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67250 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_14
  simp only [← c67248, ← c67249, ← c67250] at e_1089_14
  have hr := e_1089_14
  linear_combination hr

theorem publicBatchWrapper86_f18042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 63) = a (.wire 44 27) * a (.virt 8584) := by
  have c67251 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67252 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67253 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_15
  simp only [← c67251, ← c67252, ← c67253] at e_1089_15
  have hr := e_1089_15
  linear_combination hr

theorem publicBatchWrapper86_f18043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 67) = a (.wire 44 27) * a (.virt 8585) := by
  have c67254 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67255 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67256 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_16
  simp only [← c67254, ← c67255, ← c67256] at e_1089_16
  have hr := e_1089_16
  linear_combination hr

theorem publicBatchWrapper86_f18044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 71) = a (.wire 44 27) * a (.virt 8586) := by
  have c67257 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67258 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67259 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_17
  simp only [← c67257, ← c67258, ← c67259] at e_1089_17
  have hr := e_1089_17
  linear_combination hr

theorem publicBatchWrapper86_f18045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 75) = a (.wire 44 27) * a (.virt 8587) := by
  have c67260 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67261 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67262 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1089_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_18
  simp only [← c67260, ← c67261, ← c67262] at e_1089_18
  have hr := e_1089_18
  linear_combination hr

theorem publicBatchWrapper86_f18046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1089 79) = a (.wire 44 27) * a (.virt 8588) := by
  have c67263 := (publicBatchWrapper86_copies2101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67264 := (publicBatchWrapper86_copies2102 a h).1
  have c67265 := (publicBatchWrapper86_copies2102 a h).2.1
  have e_1089_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1089 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1089_19
  simp only [← c67263, ← c67264, ← c67265] at e_1089_19
  have hr := e_1089_19
  linear_combination hr

theorem publicBatchWrapper86_f18047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 3) = a (.wire 44 27) * a (.virt 8589) := by
  have c67266 := (publicBatchWrapper86_copies2102 a h).2.2.1
  have c67267 := (publicBatchWrapper86_copies2102 a h).2.2.2.1
  have c67268 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.1
  have e_1090_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_0
  simp only [← c67266, ← c67267, ← c67268] at e_1090_0
  have hr := e_1090_0
  linear_combination hr

theorem publicBatchWrapper86_f18048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 7) = a (.wire 44 27) * a (.virt 8590) := by
  have c67269 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.1
  have c67270 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.1
  have c67271 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.1
  have e_1090_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_1
  simp only [← c67269, ← c67270, ← c67271] at e_1090_1
  have hr := e_1090_1
  linear_combination hr

theorem publicBatchWrapper86_f18049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 11) = a (.wire 44 27) * a (.virt 8591) := by
  have c67272 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.1
  have c67273 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.1
  have c67274 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1090_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_2
  simp only [← c67272, ← c67273, ← c67274] at e_1090_2
  have hr := e_1090_2
  linear_combination hr

theorem publicBatchWrapper86_f18050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 15) = a (.wire 44 27) * a (.virt 8592) := by
  have c67275 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67276 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67277 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_3
  simp only [← c67275, ← c67276, ← c67277] at e_1090_3
  have hr := e_1090_3
  linear_combination hr

theorem publicBatchWrapper86_f18051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 19) = a (.wire 44 27) * a (.virt 8593) := by
  have c67278 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67279 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67280 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_4
  simp only [← c67278, ← c67279, ← c67280] at e_1090_4
  have hr := e_1090_4
  linear_combination hr

theorem publicBatchWrapper86_f18052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 23) = a (.wire 44 27) * a (.virt 8594) := by
  have c67281 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67282 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67283 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_5
  simp only [← c67281, ← c67282, ← c67283] at e_1090_5
  have hr := e_1090_5
  linear_combination hr

theorem publicBatchWrapper86_f18053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 27) = a (.wire 44 27) * a (.virt 8595) := by
  have c67284 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67285 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67286 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_6
  simp only [← c67284, ← c67285, ← c67286] at e_1090_6
  have hr := e_1090_6
  linear_combination hr

theorem publicBatchWrapper86_f18054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 31) = a (.wire 44 27) * a (.virt 8596) := by
  have c67287 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67288 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67289 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_7
  simp only [← c67287, ← c67288, ← c67289] at e_1090_7
  have hr := e_1090_7
  linear_combination hr

theorem publicBatchWrapper86_f18055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 35) = a (.wire 44 27) * a (.virt 8597) := by
  have c67290 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67291 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67292 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_8
  simp only [← c67290, ← c67291, ← c67292] at e_1090_8
  have hr := e_1090_8
  linear_combination hr

theorem publicBatchWrapper86_f18056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 39) = a (.wire 44 27) * a (.virt 8598) := by
  have c67293 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67294 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67295 := (publicBatchWrapper86_copies2102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1090_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_9
  simp only [← c67293, ← c67294, ← c67295] at e_1090_9
  have hr := e_1090_9
  linear_combination hr

theorem publicBatchWrapper86_f18057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 43) = a (.wire 44 27) * a (.virt 8599) := by
  have c67296 := (publicBatchWrapper86_copies2103 a h).1
  have c67297 := (publicBatchWrapper86_copies2103 a h).2.1
  have c67298 := (publicBatchWrapper86_copies2103 a h).2.2.1
  have e_1090_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_10
  simp only [← c67296, ← c67297, ← c67298] at e_1090_10
  have hr := e_1090_10
  linear_combination hr

theorem publicBatchWrapper86_f18058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 47) = a (.wire 44 27) * a (.virt 8600) := by
  have c67299 := (publicBatchWrapper86_copies2103 a h).2.2.2.1
  have c67300 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.1
  have c67301 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.1
  have e_1090_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_11
  simp only [← c67299, ← c67300, ← c67301] at e_1090_11
  have hr := e_1090_11
  linear_combination hr

theorem publicBatchWrapper86_f18059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 51) = a (.wire 44 27) * a (.virt 8601) := by
  have c67302 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.1
  have c67303 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.1
  have c67304 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.1
  have e_1090_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_12
  simp only [← c67302, ← c67303, ← c67304] at e_1090_12
  have hr := e_1090_12
  linear_combination hr

theorem publicBatchWrapper86_f18060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 55) = a (.wire 44 63) * a (.virt 8770) := by
  have c67305 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.1
  have c67306 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67307 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_13
  simp only [← c67305, ← c67306, ← c67307] at e_1090_13
  have hr := e_1090_13
  linear_combination hr

theorem publicBatchWrapper86_f18061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 59) = a (.wire 44 63) * a (.virt 8771) := by
  have c67308 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67309 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67310 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_14
  simp only [← c67308, ← c67309, ← c67310] at e_1090_14
  have hr := e_1090_14
  linear_combination hr

theorem publicBatchWrapper86_f18062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 63) = a (.wire 44 63) * a (.virt 8772) := by
  have c67311 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67312 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67313 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_15
  simp only [← c67311, ← c67312, ← c67313] at e_1090_15
  have hr := e_1090_15
  linear_combination hr

theorem publicBatchWrapper86_f18063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 67) = a (.wire 44 63) * a (.virt 8773) := by
  have c67314 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67315 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67316 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_16
  simp only [← c67314, ← c67315, ← c67316] at e_1090_16
  have hr := e_1090_16
  linear_combination hr

theorem publicBatchWrapper86_f18064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 71) = a (.wire 44 63) * a (.virt 8774) := by
  have c67317 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67318 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67319 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_17
  simp only [← c67317, ← c67318, ← c67319] at e_1090_17
  have hr := e_1090_17
  linear_combination hr

theorem publicBatchWrapper86_f18065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 75) = a (.wire 44 63) * a (.virt 8775) := by
  have c67320 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67321 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67322 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_18
  simp only [← c67320, ← c67321, ← c67322] at e_1090_18
  have hr := e_1090_18
  linear_combination hr

theorem publicBatchWrapper86_f18066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1090 79) = a (.wire 44 63) * a (.virt 8776) := by
  have c67323 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67324 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67325 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1090_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1090 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1090_19
  simp only [← c67323, ← c67324, ← c67325] at e_1090_19
  have hr := e_1090_19
  linear_combination hr

theorem publicBatchWrapper86_f18067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 3) = a (.wire 44 63) * a (.virt 8777) := by
  have c67326 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67327 := (publicBatchWrapper86_copies2103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67328 := (publicBatchWrapper86_copies2104 a h).1
  have e_1091_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_0
  simp only [← c67326, ← c67327, ← c67328] at e_1091_0
  have hr := e_1091_0
  linear_combination hr

theorem publicBatchWrapper86_f18068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 7) = a (.wire 44 63) * a (.virt 8778) := by
  have c67329 := (publicBatchWrapper86_copies2104 a h).2.1
  have c67330 := (publicBatchWrapper86_copies2104 a h).2.2.1
  have c67331 := (publicBatchWrapper86_copies2104 a h).2.2.2.1
  have e_1091_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_1
  simp only [← c67329, ← c67330, ← c67331] at e_1091_1
  have hr := e_1091_1
  linear_combination hr

theorem publicBatchWrapper86_f18069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 11) = a (.wire 44 63) * a (.virt 8779) := by
  have c67332 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.1
  have c67333 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.1
  have c67334 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.1
  have e_1091_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_2
  simp only [← c67332, ← c67333, ← c67334] at e_1091_2
  have hr := e_1091_2
  linear_combination hr

theorem publicBatchWrapper86_f18070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 15) = a (.wire 44 63) * a (.virt 8780) := by
  have c67335 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.1
  have c67336 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.1
  have c67337 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.1
  have e_1091_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_3
  simp only [← c67335, ← c67336, ← c67337] at e_1091_3
  have hr := e_1091_3
  linear_combination hr

theorem publicBatchWrapper86_f18071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 19) = a (.wire 44 63) * a (.virt 8781) := by
  have c67338 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67339 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67340 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_4
  simp only [← c67338, ← c67339, ← c67340] at e_1091_4
  have hr := e_1091_4
  linear_combination hr

theorem publicBatchWrapper86_f18072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 23) = a (.wire 44 63) * a (.virt 8782) := by
  have c67341 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67342 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67343 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_5
  simp only [← c67341, ← c67342, ← c67343] at e_1091_5
  have hr := e_1091_5
  linear_combination hr

theorem publicBatchWrapper86_f18073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 27) = a (.wire 44 63) * a (.virt 8783) := by
  have c67344 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67345 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67346 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_6
  simp only [← c67344, ← c67345, ← c67346] at e_1091_6
  have hr := e_1091_6
  linear_combination hr

theorem publicBatchWrapper86_f18074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 31) = a (.wire 44 63) * a (.virt 8784) := by
  have c67347 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67348 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67349 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_7
  simp only [← c67347, ← c67348, ← c67349] at e_1091_7
  have hr := e_1091_7
  linear_combination hr

theorem publicBatchWrapper86_f18075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 35) = a (.wire 44 63) * a (.virt 8785) := by
  have c67350 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67351 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67352 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_8
  simp only [← c67350, ← c67351, ← c67352] at e_1091_8
  have hr := e_1091_8
  linear_combination hr

theorem publicBatchWrapper86_f18076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 39) = a (.wire 44 63) * a (.virt 8786) := by
  have c67353 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67354 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67355 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_9
  simp only [← c67353, ← c67354, ← c67355] at e_1091_9
  have hr := e_1091_9
  linear_combination hr

theorem publicBatchWrapper86_f18077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 43) = a (.wire 44 63) * a (.virt 8787) := by
  have c67356 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67357 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67358 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_10
  simp only [← c67356, ← c67357, ← c67358] at e_1091_10
  have hr := e_1091_10
  linear_combination hr

theorem publicBatchWrapper86_f18078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 47) = a (.wire 44 63) * a (.virt 8788) := by
  have c67359 := (publicBatchWrapper86_copies2104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67360 := (publicBatchWrapper86_copies2105 a h).1
  have c67361 := (publicBatchWrapper86_copies2105 a h).2.1
  have e_1091_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_11
  simp only [← c67359, ← c67360, ← c67361] at e_1091_11
  have hr := e_1091_11
  linear_combination hr

theorem publicBatchWrapper86_f18079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 51) = a (.wire 44 63) * a (.virt 8789) := by
  have c67362 := (publicBatchWrapper86_copies2105 a h).2.2.1
  have c67363 := (publicBatchWrapper86_copies2105 a h).2.2.2.1
  have c67364 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.1
  have e_1091_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_12
  simp only [← c67362, ← c67363, ← c67364] at e_1091_12
  have hr := e_1091_12
  linear_combination hr

theorem publicBatchWrapper86_f18080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 55) = a (.wire 44 63) * a (.virt 8790) := by
  have c67365 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.1
  have c67366 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.1
  have c67367 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.1
  have e_1091_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_13
  simp only [← c67365, ← c67366, ← c67367] at e_1091_13
  have hr := e_1091_13
  linear_combination hr

theorem publicBatchWrapper86_f18081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 59) = a (.wire 44 63) * a (.virt 8791) := by
  have c67368 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.1
  have c67369 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.1
  have c67370 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1091_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_14
  simp only [← c67368, ← c67369, ← c67370] at e_1091_14
  have hr := e_1091_14
  linear_combination hr

theorem publicBatchWrapper86_f18082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 63) = a (.wire 44 63) * a (.virt 8792) := by
  have c67371 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67372 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67373 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_15
  simp only [← c67371, ← c67372, ← c67373] at e_1091_15
  have hr := e_1091_15
  linear_combination hr

theorem publicBatchWrapper86_f18083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 67) = a (.wire 44 63) * a (.virt 8793) := by
  have c67374 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67375 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67376 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_16
  simp only [← c67374, ← c67375, ← c67376] at e_1091_16
  have hr := e_1091_16
  linear_combination hr

theorem publicBatchWrapper86_f18084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 71) = a (.wire 44 63) * a (.virt 8794) := by
  have c67377 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67378 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67379 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_17
  simp only [← c67377, ← c67378, ← c67379] at e_1091_17
  have hr := e_1091_17
  linear_combination hr

theorem publicBatchWrapper86_f18085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 75) = a (.wire 44 63) * a (.virt 8795) := by
  have c67380 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67381 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67382 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_18
  simp only [← c67380, ← c67381, ← c67382] at e_1091_18
  have hr := e_1091_18
  linear_combination hr

theorem publicBatchWrapper86_f18086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1091 79) = a (.wire 44 63) * a (.virt 8796) := by
  have c67383 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67384 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67385 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1091_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1091 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1091_19
  simp only [← c67383, ← c67384, ← c67385] at e_1091_19
  have hr := e_1091_19
  linear_combination hr

theorem publicBatchWrapper86_f18087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 3) = a (.wire 44 63) * a (.virt 8797) := by
  have c67386 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67387 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67388 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_0
  simp only [← c67386, ← c67387, ← c67388] at e_1092_0
  have hr := e_1092_0
  linear_combination hr

theorem publicBatchWrapper86_f18088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 7) = a (.wire 44 63) * a (.virt 8798) := by
  have c67389 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67390 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67391 := (publicBatchWrapper86_copies2105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1092_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_1
  simp only [← c67389, ← c67390, ← c67391] at e_1092_1
  have hr := e_1092_1
  linear_combination hr

theorem publicBatchWrapper86_f18089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 11) = a (.wire 44 63) * a (.virt 8799) := by
  have c67392 := (publicBatchWrapper86_copies2106 a h).1
  have c67393 := (publicBatchWrapper86_copies2106 a h).2.1
  have c67394 := (publicBatchWrapper86_copies2106 a h).2.2.1
  have e_1092_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_2
  simp only [← c67392, ← c67393, ← c67394] at e_1092_2
  have hr := e_1092_2
  linear_combination hr

theorem publicBatchWrapper86_f18090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 15) = a (.wire 44 63) * a (.virt 8800) := by
  have c67395 := (publicBatchWrapper86_copies2106 a h).2.2.2.1
  have c67396 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.1
  have c67397 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.1
  have e_1092_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_3
  simp only [← c67395, ← c67396, ← c67397] at e_1092_3
  have hr := e_1092_3
  linear_combination hr

theorem publicBatchWrapper86_f18091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 19) = a (.wire 44 63) * a (.virt 8801) := by
  have c67398 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.1
  have c67399 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.1
  have c67400 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.1
  have e_1092_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_4
  simp only [← c67398, ← c67399, ← c67400] at e_1092_4
  have hr := e_1092_4
  linear_combination hr

theorem publicBatchWrapper86_f18092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 23) = a (.wire 47 19) * a (.virt 8970) := by
  have c67401 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.1
  have c67402 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67403 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_5
  simp only [← c67401, ← c67402, ← c67403] at e_1092_5
  have hr := e_1092_5
  linear_combination hr

theorem publicBatchWrapper86_f18093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 27) = a (.wire 47 19) * a (.virt 8971) := by
  have c67404 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67405 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67406 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_6
  simp only [← c67404, ← c67405, ← c67406] at e_1092_6
  have hr := e_1092_6
  linear_combination hr

theorem publicBatchWrapper86_f18094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 31) = a (.wire 47 19) * a (.virt 8972) := by
  have c67407 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67408 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67409 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_7
  simp only [← c67407, ← c67408, ← c67409] at e_1092_7
  have hr := e_1092_7
  linear_combination hr

theorem publicBatchWrapper86_f18095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 35) = a (.wire 47 19) * a (.virt 8973) := by
  have c67410 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67411 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67412 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_8
  simp only [← c67410, ← c67411, ← c67412] at e_1092_8
  have hr := e_1092_8
  linear_combination hr

theorem publicBatchWrapper86_f18096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 39) = a (.wire 47 19) * a (.virt 8974) := by
  have c67413 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67414 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67415 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_9
  simp only [← c67413, ← c67414, ← c67415] at e_1092_9
  have hr := e_1092_9
  linear_combination hr

theorem publicBatchWrapper86_f18097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 43) = a (.wire 47 19) * a (.virt 8975) := by
  have c67416 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67417 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67418 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_10
  simp only [← c67416, ← c67417, ← c67418] at e_1092_10
  have hr := e_1092_10
  linear_combination hr

theorem publicBatchWrapper86_f18098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 47) = a (.wire 47 19) * a (.virt 8976) := by
  have c67419 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67420 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67421 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_11
  simp only [← c67419, ← c67420, ← c67421] at e_1092_11
  have hr := e_1092_11
  linear_combination hr

theorem publicBatchWrapper86_f18099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 51) = a (.wire 47 19) * a (.virt 8977) := by
  have c67422 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67423 := (publicBatchWrapper86_copies2106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67424 := (publicBatchWrapper86_copies2107 a h).1
  have e_1092_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_12
  simp only [← c67422, ← c67423, ← c67424] at e_1092_12
  have hr := e_1092_12
  linear_combination hr

theorem publicBatchWrapper86_f18100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 55) = a (.wire 47 19) * a (.virt 8978) := by
  have c67425 := (publicBatchWrapper86_copies2107 a h).2.1
  have c67426 := (publicBatchWrapper86_copies2107 a h).2.2.1
  have c67427 := (publicBatchWrapper86_copies2107 a h).2.2.2.1
  have e_1092_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_13
  simp only [← c67425, ← c67426, ← c67427] at e_1092_13
  have hr := e_1092_13
  linear_combination hr

theorem publicBatchWrapper86_f18101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 59) = a (.wire 47 19) * a (.virt 8979) := by
  have c67428 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.1
  have c67429 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.1
  have c67430 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.1
  have e_1092_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_14
  simp only [← c67428, ← c67429, ← c67430] at e_1092_14
  have hr := e_1092_14
  linear_combination hr

theorem publicBatchWrapper86_f18102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 63) = a (.wire 47 19) * a (.virt 8980) := by
  have c67431 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.1
  have c67432 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.1
  have c67433 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.1
  have e_1092_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_15
  simp only [← c67431, ← c67432, ← c67433] at e_1092_15
  have hr := e_1092_15
  linear_combination hr

theorem publicBatchWrapper86_f18103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 67) = a (.wire 47 19) * a (.virt 8981) := by
  have c67434 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67435 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67436 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_16
  simp only [← c67434, ← c67435, ← c67436] at e_1092_16
  have hr := e_1092_16
  linear_combination hr

theorem publicBatchWrapper86_f18104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 71) = a (.wire 47 19) * a (.virt 8982) := by
  have c67437 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67438 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67439 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_17
  simp only [← c67437, ← c67438, ← c67439] at e_1092_17
  have hr := e_1092_17
  linear_combination hr

theorem publicBatchWrapper86_f18105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 75) = a (.wire 47 19) * a (.virt 8983) := by
  have c67440 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67441 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67442 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_18
  simp only [← c67440, ← c67441, ← c67442] at e_1092_18
  have hr := e_1092_18
  linear_combination hr

theorem publicBatchWrapper86_f18106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1092 79) = a (.wire 47 19) * a (.virt 8984) := by
  have c67443 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67444 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67445 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1092_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1092 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1092_19
  simp only [← c67443, ← c67444, ← c67445] at e_1092_19
  have hr := e_1092_19
  linear_combination hr

theorem publicBatchWrapper86_f18107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 3) = a (.wire 47 19) * a (.virt 8985) := by
  have c67446 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67447 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67448 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_0
  simp only [← c67446, ← c67447, ← c67448] at e_1093_0
  have hr := e_1093_0
  linear_combination hr

theorem publicBatchWrapper86_f18108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 7) = a (.wire 47 19) * a (.virt 8986) := by
  have c67449 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67450 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67451 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_1
  simp only [← c67449, ← c67450, ← c67451] at e_1093_1
  have hr := e_1093_1
  linear_combination hr

theorem publicBatchWrapper86_f18109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 11) = a (.wire 47 19) * a (.virt 8987) := by
  have c67452 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67453 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67454 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_2
  simp only [← c67452, ← c67453, ← c67454] at e_1093_2
  have hr := e_1093_2
  linear_combination hr

theorem publicBatchWrapper86_f18110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 15) = a (.wire 47 19) * a (.virt 8988) := by
  have c67455 := (publicBatchWrapper86_copies2107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67456 := (publicBatchWrapper86_copies2108 a h).1
  have c67457 := (publicBatchWrapper86_copies2108 a h).2.1
  have e_1093_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_3
  simp only [← c67455, ← c67456, ← c67457] at e_1093_3
  have hr := e_1093_3
  linear_combination hr

theorem publicBatchWrapper86_f18111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 19) = a (.wire 47 19) * a (.virt 8989) := by
  have c67458 := (publicBatchWrapper86_copies2108 a h).2.2.1
  have c67459 := (publicBatchWrapper86_copies2108 a h).2.2.2.1
  have c67460 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.1
  have e_1093_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_4
  simp only [← c67458, ← c67459, ← c67460] at e_1093_4
  have hr := e_1093_4
  linear_combination hr

theorem publicBatchWrapper86_f18112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 23) = a (.wire 47 19) * a (.virt 8990) := by
  have c67461 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.1
  have c67462 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.1
  have c67463 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.1
  have e_1093_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_5
  simp only [← c67461, ← c67462, ← c67463] at e_1093_5
  have hr := e_1093_5
  linear_combination hr

theorem publicBatchWrapper86_f18113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 27) = a (.wire 47 19) * a (.virt 8991) := by
  have c67464 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.1
  have c67465 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.1
  have c67466 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1093_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_6
  simp only [← c67464, ← c67465, ← c67466] at e_1093_6
  have hr := e_1093_6
  linear_combination hr

theorem publicBatchWrapper86_f18114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 31) = a (.wire 47 19) * a (.virt 8992) := by
  have c67467 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67468 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67469 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_7
  simp only [← c67467, ← c67468, ← c67469] at e_1093_7
  have hr := e_1093_7
  linear_combination hr

theorem publicBatchWrapper86_f18115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 35) = a (.wire 47 19) * a (.virt 8993) := by
  have c67470 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67471 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67472 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_8
  simp only [← c67470, ← c67471, ← c67472] at e_1093_8
  have hr := e_1093_8
  linear_combination hr

theorem publicBatchWrapper86_f18116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 39) = a (.wire 47 19) * a (.virt 8994) := by
  have c67473 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67474 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67475 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_9
  simp only [← c67473, ← c67474, ← c67475] at e_1093_9
  have hr := e_1093_9
  linear_combination hr

theorem publicBatchWrapper86_f18117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 43) = a (.wire 47 19) * a (.virt 8995) := by
  have c67476 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67477 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67478 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_10
  simp only [← c67476, ← c67477, ← c67478] at e_1093_10
  have hr := e_1093_10
  linear_combination hr

theorem publicBatchWrapper86_f18118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 47) = a (.wire 47 19) * a (.virt 8996) := by
  have c67479 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67480 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67481 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_11
  simp only [← c67479, ← c67480, ← c67481] at e_1093_11
  have hr := e_1093_11
  linear_combination hr

theorem publicBatchWrapper86_f18119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 51) = a (.wire 47 19) * a (.virt 8997) := by
  have c67482 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67483 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67484 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_12
  simp only [← c67482, ← c67483, ← c67484] at e_1093_12
  have hr := e_1093_12
  linear_combination hr

theorem publicBatchWrapper86_f18120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 55) = a (.wire 47 19) * a (.virt 8998) := by
  have c67485 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67486 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67487 := (publicBatchWrapper86_copies2108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1093_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_13
  simp only [← c67485, ← c67486, ← c67487] at e_1093_13
  have hr := e_1093_13
  linear_combination hr

theorem publicBatchWrapper86_f18121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 59) = a (.wire 47 19) * a (.virt 8999) := by
  have c67488 := (publicBatchWrapper86_copies2109 a h).1
  have c67489 := (publicBatchWrapper86_copies2109 a h).2.1
  have c67490 := (publicBatchWrapper86_copies2109 a h).2.2.1
  have e_1093_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_14
  simp only [← c67488, ← c67489, ← c67490] at e_1093_14
  have hr := e_1093_14
  linear_combination hr

theorem publicBatchWrapper86_f18122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 63) = a (.wire 47 19) * a (.virt 9000) := by
  have c67491 := (publicBatchWrapper86_copies2109 a h).2.2.2.1
  have c67492 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.1
  have c67493 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.1
  have e_1093_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_15
  simp only [← c67491, ← c67492, ← c67493] at e_1093_15
  have hr := e_1093_15
  linear_combination hr

theorem publicBatchWrapper86_f18123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 67) = a (.wire 47 19) * a (.virt 9001) := by
  have c67494 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.1
  have c67495 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.1
  have c67496 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.1
  have e_1093_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_16
  simp only [← c67494, ← c67495, ← c67496] at e_1093_16
  have hr := e_1093_16
  linear_combination hr

theorem publicBatchWrapper86_f18124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 71) = a (.wire 47 55) * a (.virt 9170) := by
  have c67497 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.1
  have c67498 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67499 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_17
  simp only [← c67497, ← c67498, ← c67499] at e_1093_17
  have hr := e_1093_17
  linear_combination hr

theorem publicBatchWrapper86_f18125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 75) = a (.wire 47 55) * a (.virt 9171) := by
  have c67500 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67501 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67502 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_18
  simp only [← c67500, ← c67501, ← c67502] at e_1093_18
  have hr := e_1093_18
  linear_combination hr

theorem publicBatchWrapper86_f18126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1093 79) = a (.wire 47 55) * a (.virt 9172) := by
  have c67503 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67504 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67505 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1093_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1093 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1093_19
  simp only [← c67503, ← c67504, ← c67505] at e_1093_19
  have hr := e_1093_19
  linear_combination hr

theorem publicBatchWrapper86_f18127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 3) = a (.wire 47 55) * a (.virt 9173) := by
  have c67506 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67507 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67508 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_0
  simp only [← c67506, ← c67507, ← c67508] at e_1094_0
  have hr := e_1094_0
  linear_combination hr

theorem publicBatchWrapper86_f18128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 7) = a (.wire 47 55) * a (.virt 9174) := by
  have c67509 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67510 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67511 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_1
  simp only [← c67509, ← c67510, ← c67511] at e_1094_1
  have hr := e_1094_1
  linear_combination hr

theorem publicBatchWrapper86_f18129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 11) = a (.wire 47 55) * a (.virt 9175) := by
  have c67512 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67513 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67514 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_2
  simp only [← c67512, ← c67513, ← c67514] at e_1094_2
  have hr := e_1094_2
  linear_combination hr

theorem publicBatchWrapper86_f18130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 15) = a (.wire 47 55) * a (.virt 9176) := by
  have c67515 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67516 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67517 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_3
  simp only [← c67515, ← c67516, ← c67517] at e_1094_3
  have hr := e_1094_3
  linear_combination hr

theorem publicBatchWrapper86_f18131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 19) = a (.wire 47 55) * a (.virt 9177) := by
  have c67518 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67519 := (publicBatchWrapper86_copies2109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67520 := (publicBatchWrapper86_copies2110 a h).1
  have e_1094_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_4
  simp only [← c67518, ← c67519, ← c67520] at e_1094_4
  have hr := e_1094_4
  linear_combination hr

theorem publicBatchWrapper86_f18132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 23) = a (.wire 47 55) * a (.virt 9178) := by
  have c67521 := (publicBatchWrapper86_copies2110 a h).2.1
  have c67522 := (publicBatchWrapper86_copies2110 a h).2.2.1
  have c67523 := (publicBatchWrapper86_copies2110 a h).2.2.2.1
  have e_1094_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_5
  simp only [← c67521, ← c67522, ← c67523] at e_1094_5
  have hr := e_1094_5
  linear_combination hr

theorem publicBatchWrapper86_f18133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 27) = a (.wire 47 55) * a (.virt 9179) := by
  have c67524 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.1
  have c67525 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.1
  have c67526 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.1
  have e_1094_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_6
  simp only [← c67524, ← c67525, ← c67526] at e_1094_6
  have hr := e_1094_6
  linear_combination hr

theorem publicBatchWrapper86_f18134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 31) = a (.wire 47 55) * a (.virt 9180) := by
  have c67527 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.1
  have c67528 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.1
  have c67529 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.1
  have e_1094_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_7
  simp only [← c67527, ← c67528, ← c67529] at e_1094_7
  have hr := e_1094_7
  linear_combination hr

theorem publicBatchWrapper86_f18135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 35) = a (.wire 47 55) * a (.virt 9181) := by
  have c67530 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67531 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67532 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_8
  simp only [← c67530, ← c67531, ← c67532] at e_1094_8
  have hr := e_1094_8
  linear_combination hr

theorem publicBatchWrapper86_f18136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 39) = a (.wire 47 55) * a (.virt 9182) := by
  have c67533 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67534 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67535 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_9
  simp only [← c67533, ← c67534, ← c67535] at e_1094_9
  have hr := e_1094_9
  linear_combination hr

theorem publicBatchWrapper86_f18137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 43) = a (.wire 47 55) * a (.virt 9183) := by
  have c67536 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67537 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67538 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_10
  simp only [← c67536, ← c67537, ← c67538] at e_1094_10
  have hr := e_1094_10
  linear_combination hr

theorem publicBatchWrapper86_f18138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 47) = a (.wire 47 55) * a (.virt 9184) := by
  have c67539 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67540 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67541 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_11
  simp only [← c67539, ← c67540, ← c67541] at e_1094_11
  have hr := e_1094_11
  linear_combination hr

theorem publicBatchWrapper86_f18139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 51) = a (.wire 47 55) * a (.virt 9185) := by
  have c67542 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67543 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67544 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_12
  simp only [← c67542, ← c67543, ← c67544] at e_1094_12
  have hr := e_1094_12
  linear_combination hr

theorem publicBatchWrapper86_f18140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 55) = a (.wire 47 55) * a (.virt 9186) := by
  have c67545 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67546 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67547 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_13
  simp only [← c67545, ← c67546, ← c67547] at e_1094_13
  have hr := e_1094_13
  linear_combination hr

theorem publicBatchWrapper86_f18141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 59) = a (.wire 47 55) * a (.virt 9187) := by
  have c67548 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67549 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67550 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_14
  simp only [← c67548, ← c67549, ← c67550] at e_1094_14
  have hr := e_1094_14
  linear_combination hr

theorem publicBatchWrapper86_f18142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 63) = a (.wire 47 55) * a (.virt 9188) := by
  have c67551 := (publicBatchWrapper86_copies2110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67552 := (publicBatchWrapper86_copies2111 a h).1
  have c67553 := (publicBatchWrapper86_copies2111 a h).2.1
  have e_1094_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_15
  simp only [← c67551, ← c67552, ← c67553] at e_1094_15
  have hr := e_1094_15
  linear_combination hr

theorem publicBatchWrapper86_f18143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 67) = a (.wire 47 55) * a (.virt 9189) := by
  have c67554 := (publicBatchWrapper86_copies2111 a h).2.2.1
  have c67555 := (publicBatchWrapper86_copies2111 a h).2.2.2.1
  have c67556 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.1
  have e_1094_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_16
  simp only [← c67554, ← c67555, ← c67556] at e_1094_16
  have hr := e_1094_16
  linear_combination hr

theorem publicBatchWrapper86_f18144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 71) = a (.wire 47 55) * a (.virt 9190) := by
  have c67557 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.1
  have c67558 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.1
  have c67559 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.1
  have e_1094_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_17
  simp only [← c67557, ← c67558, ← c67559] at e_1094_17
  have hr := e_1094_17
  linear_combination hr

theorem publicBatchWrapper86_f18145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 75) = a (.wire 47 55) * a (.virt 9191) := by
  have c67560 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.1
  have c67561 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.1
  have c67562 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1094_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_18
  simp only [← c67560, ← c67561, ← c67562] at e_1094_18
  have hr := e_1094_18
  linear_combination hr

theorem publicBatchWrapper86_f18146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1094 79) = a (.wire 47 55) * a (.virt 9192) := by
  have c67563 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67564 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67565 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1094_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1094 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1094_19
  simp only [← c67563, ← c67564, ← c67565] at e_1094_19
  have hr := e_1094_19
  linear_combination hr

theorem publicBatchWrapper86_f18147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 3) = a (.wire 47 55) * a (.virt 9193) := by
  have c67566 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67567 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67568 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_0
  simp only [← c67566, ← c67567, ← c67568] at e_1095_0
  have hr := e_1095_0
  linear_combination hr

theorem publicBatchWrapper86_f18148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 7) = a (.wire 47 55) * a (.virt 9194) := by
  have c67569 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67570 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67571 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_1
  simp only [← c67569, ← c67570, ← c67571] at e_1095_1
  have hr := e_1095_1
  linear_combination hr

theorem publicBatchWrapper86_f18149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 11) = a (.wire 47 55) * a (.virt 9195) := by
  have c67572 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67573 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67574 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_2
  simp only [← c67572, ← c67573, ← c67574] at e_1095_2
  have hr := e_1095_2
  linear_combination hr

theorem publicBatchWrapper86_f18150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 15) = a (.wire 47 55) * a (.virt 9196) := by
  have c67575 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67576 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67577 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_3
  simp only [← c67575, ← c67576, ← c67577] at e_1095_3
  have hr := e_1095_3
  linear_combination hr

theorem publicBatchWrapper86_f18151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 19) = a (.wire 47 55) * a (.virt 9197) := by
  have c67578 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67579 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67580 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_4
  simp only [← c67578, ← c67579, ← c67580] at e_1095_4
  have hr := e_1095_4
  linear_combination hr

theorem publicBatchWrapper86_f18152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 23) = a (.wire 47 55) * a (.virt 9198) := by
  have c67581 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67582 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67583 := (publicBatchWrapper86_copies2111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1095_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_5
  simp only [← c67581, ← c67582, ← c67583] at e_1095_5
  have hr := e_1095_5
  linear_combination hr

theorem publicBatchWrapper86_f18153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 27) = a (.wire 47 55) * a (.virt 9199) := by
  have c67584 := (publicBatchWrapper86_copies2112 a h).1
  have c67585 := (publicBatchWrapper86_copies2112 a h).2.1
  have c67586 := (publicBatchWrapper86_copies2112 a h).2.2.1
  have e_1095_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_6
  simp only [← c67584, ← c67585, ← c67586] at e_1095_6
  have hr := e_1095_6
  linear_combination hr

theorem publicBatchWrapper86_f18154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 31) = a (.wire 47 55) * a (.virt 9200) := by
  have c67587 := (publicBatchWrapper86_copies2112 a h).2.2.2.1
  have c67588 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.1
  have c67589 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.1
  have e_1095_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_7
  simp only [← c67587, ← c67588, ← c67589] at e_1095_7
  have hr := e_1095_7
  linear_combination hr

theorem publicBatchWrapper86_f18155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 35) = a (.wire 47 55) * a (.virt 9201) := by
  have c67590 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.1
  have c67591 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.1
  have c67592 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.1
  have e_1095_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_8
  simp only [← c67590, ← c67591, ← c67592] at e_1095_8
  have hr := e_1095_8
  linear_combination hr

theorem publicBatchWrapper86_f18156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 39) = a (.wire 49 11) * a (.virt 9370) := by
  have c67593 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.1
  have c67594 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67595 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_9
  simp only [← c67593, ← c67594, ← c67595] at e_1095_9
  have hr := e_1095_9
  linear_combination hr

theorem publicBatchWrapper86_f18157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 43) = a (.wire 49 11) * a (.virt 9371) := by
  have c67596 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67597 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67598 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_10
  simp only [← c67596, ← c67597, ← c67598] at e_1095_10
  have hr := e_1095_10
  linear_combination hr

theorem publicBatchWrapper86_f18158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 47) = a (.wire 49 11) * a (.virt 9372) := by
  have c67599 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67600 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67601 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_11
  simp only [← c67599, ← c67600, ← c67601] at e_1095_11
  have hr := e_1095_11
  linear_combination hr

theorem publicBatchWrapper86_f18159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 51) = a (.wire 49 11) * a (.virt 9373) := by
  have c67602 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67603 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67604 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_12
  simp only [← c67602, ← c67603, ← c67604] at e_1095_12
  have hr := e_1095_12
  linear_combination hr

theorem publicBatchWrapper86_f18160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 55) = a (.wire 49 11) * a (.virt 9374) := by
  have c67605 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67606 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67607 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_13
  simp only [← c67605, ← c67606, ← c67607] at e_1095_13
  have hr := e_1095_13
  linear_combination hr

theorem publicBatchWrapper86_f18161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 59) = a (.wire 49 11) * a (.virt 9375) := by
  have c67608 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67609 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67610 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_14
  simp only [← c67608, ← c67609, ← c67610] at e_1095_14
  have hr := e_1095_14
  linear_combination hr

theorem publicBatchWrapper86_f18162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 63) = a (.wire 49 11) * a (.virt 9376) := by
  have c67611 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67612 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67613 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1095_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_15
  simp only [← c67611, ← c67612, ← c67613] at e_1095_15
  have hr := e_1095_15
  linear_combination hr

theorem publicBatchWrapper86_f18163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 67) = a (.wire 49 11) * a (.virt 9377) := by
  have c67614 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67615 := (publicBatchWrapper86_copies2112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67616 := (publicBatchWrapper86_copies2113 a h).1
  have e_1095_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_16
  simp only [← c67614, ← c67615, ← c67616] at e_1095_16
  have hr := e_1095_16
  linear_combination hr

theorem publicBatchWrapper86_f18164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 71) = a (.wire 49 11) * a (.virt 9378) := by
  have c67617 := (publicBatchWrapper86_copies2113 a h).2.1
  have c67618 := (publicBatchWrapper86_copies2113 a h).2.2.1
  have c67619 := (publicBatchWrapper86_copies2113 a h).2.2.2.1
  have e_1095_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_17
  simp only [← c67617, ← c67618, ← c67619] at e_1095_17
  have hr := e_1095_17
  linear_combination hr

theorem publicBatchWrapper86_f18165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 75) = a (.wire 49 11) * a (.virt 9379) := by
  have c67620 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.1
  have c67621 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.1
  have c67622 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.1
  have e_1095_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_18
  simp only [← c67620, ← c67621, ← c67622] at e_1095_18
  have hr := e_1095_18
  linear_combination hr

theorem publicBatchWrapper86_f18166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1095 79) = a (.wire 49 11) * a (.virt 9380) := by
  have c67623 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.1
  have c67624 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.1
  have c67625 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.1
  have e_1095_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1095 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1095_19
  simp only [← c67623, ← c67624, ← c67625] at e_1095_19
  have hr := e_1095_19
  linear_combination hr

theorem publicBatchWrapper86_f18167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 3) = a (.wire 49 11) * a (.virt 9381) := by
  have c67626 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67627 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67628 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_0
  simp only [← c67626, ← c67627, ← c67628] at e_1096_0
  have hr := e_1096_0
  linear_combination hr

theorem publicBatchWrapper86_f18168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 7) = a (.wire 49 11) * a (.virt 9382) := by
  have c67629 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67630 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67631 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_1
  simp only [← c67629, ← c67630, ← c67631] at e_1096_1
  have hr := e_1096_1
  linear_combination hr

theorem publicBatchWrapper86_f18169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 11) = a (.wire 49 11) * a (.virt 9383) := by
  have c67632 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67633 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67634 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_2
  simp only [← c67632, ← c67633, ← c67634] at e_1096_2
  have hr := e_1096_2
  linear_combination hr

theorem publicBatchWrapper86_f18170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 15) = a (.wire 49 11) * a (.virt 9384) := by
  have c67635 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67636 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67637 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_3
  simp only [← c67635, ← c67636, ← c67637] at e_1096_3
  have hr := e_1096_3
  linear_combination hr

theorem publicBatchWrapper86_f18171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 19) = a (.wire 49 11) * a (.virt 9385) := by
  have c67638 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67639 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67640 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_4
  simp only [← c67638, ← c67639, ← c67640] at e_1096_4
  have hr := e_1096_4
  linear_combination hr

theorem publicBatchWrapper86_f18172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 23) = a (.wire 49 11) * a (.virt 9386) := by
  have c67641 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67642 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67643 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_5
  simp only [← c67641, ← c67642, ← c67643] at e_1096_5
  have hr := e_1096_5
  linear_combination hr

theorem publicBatchWrapper86_f18173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 27) = a (.wire 49 11) * a (.virt 9387) := by
  have c67644 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67645 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67646 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_6
  simp only [← c67644, ← c67645, ← c67646] at e_1096_6
  have hr := e_1096_6
  linear_combination hr

theorem publicBatchWrapper86_f18174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 31) = a (.wire 49 11) * a (.virt 9388) := by
  have c67647 := (publicBatchWrapper86_copies2113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67648 := (publicBatchWrapper86_copies2114 a h).1
  have c67649 := (publicBatchWrapper86_copies2114 a h).2.1
  have e_1096_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_7
  simp only [← c67647, ← c67648, ← c67649] at e_1096_7
  have hr := e_1096_7
  linear_combination hr

theorem publicBatchWrapper86_f18175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 35) = a (.wire 49 11) * a (.virt 9389) := by
  have c67650 := (publicBatchWrapper86_copies2114 a h).2.2.1
  have c67651 := (publicBatchWrapper86_copies2114 a h).2.2.2.1
  have c67652 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.1
  have e_1096_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_8
  simp only [← c67650, ← c67651, ← c67652] at e_1096_8
  have hr := e_1096_8
  linear_combination hr

theorem publicBatchWrapper86_f18176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 39) = a (.wire 49 11) * a (.virt 9390) := by
  have c67653 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.1
  have c67654 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.1
  have c67655 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.1
  have e_1096_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_9
  simp only [← c67653, ← c67654, ← c67655] at e_1096_9
  have hr := e_1096_9
  linear_combination hr

theorem publicBatchWrapper86_f18177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 43) = a (.wire 49 11) * a (.virt 9391) := by
  have c67656 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.1
  have c67657 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.1
  have c67658 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1096_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_10
  simp only [← c67656, ← c67657, ← c67658] at e_1096_10
  have hr := e_1096_10
  linear_combination hr

theorem publicBatchWrapper86_f18178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 47) = a (.wire 49 11) * a (.virt 9392) := by
  have c67659 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67660 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67661 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_11
  simp only [← c67659, ← c67660, ← c67661] at e_1096_11
  have hr := e_1096_11
  linear_combination hr

theorem publicBatchWrapper86_f18179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 51) = a (.wire 49 11) * a (.virt 9393) := by
  have c67662 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67663 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67664 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_12
  simp only [← c67662, ← c67663, ← c67664] at e_1096_12
  have hr := e_1096_12
  linear_combination hr

theorem publicBatchWrapper86_f18180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 55) = a (.wire 49 11) * a (.virt 9394) := by
  have c67665 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67666 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67667 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_13
  simp only [← c67665, ← c67666, ← c67667] at e_1096_13
  have hr := e_1096_13
  linear_combination hr

theorem publicBatchWrapper86_f18181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 59) = a (.wire 49 11) * a (.virt 9395) := by
  have c67668 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67669 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67670 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_14
  simp only [← c67668, ← c67669, ← c67670] at e_1096_14
  have hr := e_1096_14
  linear_combination hr

theorem publicBatchWrapper86_f18182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 63) = a (.wire 49 11) * a (.virt 9396) := by
  have c67671 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67672 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67673 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_15
  simp only [← c67671, ← c67672, ← c67673] at e_1096_15
  have hr := e_1096_15
  linear_combination hr

theorem publicBatchWrapper86_f18183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 67) = a (.wire 49 11) * a (.virt 9397) := by
  have c67674 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67675 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67676 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1096_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_16
  simp only [← c67674, ← c67675, ← c67676] at e_1096_16
  have hr := e_1096_16
  linear_combination hr

theorem publicBatchWrapper86_f18184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 71) = a (.wire 49 11) * a (.virt 9398) := by
  have c67677 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67678 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67679 := (publicBatchWrapper86_copies2114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1096_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_17
  simp only [← c67677, ← c67678, ← c67679] at e_1096_17
  have hr := e_1096_17
  linear_combination hr

theorem publicBatchWrapper86_f18185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 75) = a (.wire 49 11) * a (.virt 9399) := by
  have c67680 := (publicBatchWrapper86_copies2115 a h).1
  have c67681 := (publicBatchWrapper86_copies2115 a h).2.1
  have c67682 := (publicBatchWrapper86_copies2115 a h).2.2.1
  have e_1096_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_18
  simp only [← c67680, ← c67681, ← c67682] at e_1096_18
  have hr := e_1096_18
  linear_combination hr

theorem publicBatchWrapper86_f18186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1096 79) = a (.wire 49 11) * a (.virt 9400) := by
  have c67683 := (publicBatchWrapper86_copies2115 a h).2.2.2.1
  have c67684 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.1
  have c67685 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.1
  have e_1096_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1096 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1096_19
  simp only [← c67683, ← c67684, ← c67685] at e_1096_19
  have hr := e_1096_19
  linear_combination hr

theorem publicBatchWrapper86_f18187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 3) = a (.wire 49 11) * a (.virt 9401) := by
  have c67686 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.1
  have c67687 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.1
  have c67688 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.1
  have e_1097_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_0
  simp only [← c67686, ← c67687, ← c67688] at e_1097_0
  have hr := e_1097_0
  linear_combination hr

theorem publicBatchWrapper86_f18188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 7) = a (.wire 49 47) * a (.virt 9570) := by
  have c67689 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.1
  have c67690 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67691 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_1
  simp only [← c67689, ← c67690, ← c67691] at e_1097_1
  have hr := e_1097_1
  linear_combination hr

theorem publicBatchWrapper86_f18189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 11) = a (.wire 49 47) * a (.virt 9571) := by
  have c67692 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67693 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67694 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_2
  simp only [← c67692, ← c67693, ← c67694] at e_1097_2
  have hr := e_1097_2
  linear_combination hr

theorem publicBatchWrapper86_f18190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 15) = a (.wire 49 47) * a (.virt 9572) := by
  have c67695 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67696 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67697 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_3
  simp only [← c67695, ← c67696, ← c67697] at e_1097_3
  have hr := e_1097_3
  linear_combination hr

theorem publicBatchWrapper86_f18191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 19) = a (.wire 49 47) * a (.virt 9573) := by
  have c67698 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67699 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67700 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_4
  simp only [← c67698, ← c67699, ← c67700] at e_1097_4
  have hr := e_1097_4
  linear_combination hr

theorem publicBatchWrapper86_f18192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 23) = a (.wire 49 47) * a (.virt 9574) := by
  have c67701 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67702 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67703 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_5
  simp only [← c67701, ← c67702, ← c67703] at e_1097_5
  have hr := e_1097_5
  linear_combination hr

theorem publicBatchWrapper86_f18193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 27) = a (.wire 49 47) * a (.virt 9575) := by
  have c67704 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67705 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67706 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_6
  simp only [← c67704, ← c67705, ← c67706] at e_1097_6
  have hr := e_1097_6
  linear_combination hr

theorem publicBatchWrapper86_f18194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 31) = a (.wire 49 47) * a (.virt 9576) := by
  have c67707 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67708 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67709 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_7
  simp only [← c67707, ← c67708, ← c67709] at e_1097_7
  have hr := e_1097_7
  linear_combination hr

theorem publicBatchWrapper86_f18195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 35) = a (.wire 49 47) * a (.virt 9577) := by
  have c67710 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67711 := (publicBatchWrapper86_copies2115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67712 := (publicBatchWrapper86_copies2116 a h).1
  have e_1097_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_8
  simp only [← c67710, ← c67711, ← c67712] at e_1097_8
  have hr := e_1097_8
  linear_combination hr

theorem publicBatchWrapper86_f18196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 39) = a (.wire 49 47) * a (.virt 9578) := by
  have c67713 := (publicBatchWrapper86_copies2116 a h).2.1
  have c67714 := (publicBatchWrapper86_copies2116 a h).2.2.1
  have c67715 := (publicBatchWrapper86_copies2116 a h).2.2.2.1
  have e_1097_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_9
  simp only [← c67713, ← c67714, ← c67715] at e_1097_9
  have hr := e_1097_9
  linear_combination hr

theorem publicBatchWrapper86_f18197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 43) = a (.wire 49 47) * a (.virt 9579) := by
  have c67716 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.1
  have c67717 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.1
  have c67718 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.1
  have e_1097_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_10
  simp only [← c67716, ← c67717, ← c67718] at e_1097_10
  have hr := e_1097_10
  linear_combination hr

theorem publicBatchWrapper86_f18198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 47) = a (.wire 49 47) * a (.virt 9580) := by
  have c67719 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.1
  have c67720 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.1
  have c67721 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.1
  have e_1097_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_11
  simp only [← c67719, ← c67720, ← c67721] at e_1097_11
  have hr := e_1097_11
  linear_combination hr

theorem publicBatchWrapper86_f18199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 51) = a (.wire 49 47) * a (.virt 9581) := by
  have c67722 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67723 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67724 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_12
  simp only [← c67722, ← c67723, ← c67724] at e_1097_12
  have hr := e_1097_12
  linear_combination hr

theorem publicBatchWrapper86_f18200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 55) = a (.wire 49 47) * a (.virt 9582) := by
  have c67725 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67726 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67727 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_13
  simp only [← c67725, ← c67726, ← c67727] at e_1097_13
  have hr := e_1097_13
  linear_combination hr

theorem publicBatchWrapper86_f18201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 59) = a (.wire 49 47) * a (.virt 9583) := by
  have c67728 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67729 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67730 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_14
  simp only [← c67728, ← c67729, ← c67730] at e_1097_14
  have hr := e_1097_14
  linear_combination hr

theorem publicBatchWrapper86_f18202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 63) = a (.wire 49 47) * a (.virt 9584) := by
  have c67731 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67732 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67733 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_15
  simp only [← c67731, ← c67732, ← c67733] at e_1097_15
  have hr := e_1097_15
  linear_combination hr

theorem publicBatchWrapper86_f18203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 67) = a (.wire 49 47) * a (.virt 9585) := by
  have c67734 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67735 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67736 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_16
  simp only [← c67734, ← c67735, ← c67736] at e_1097_16
  have hr := e_1097_16
  linear_combination hr

theorem publicBatchWrapper86_f18204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 71) = a (.wire 49 47) * a (.virt 9586) := by
  have c67737 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67738 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67739 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_17
  simp only [← c67737, ← c67738, ← c67739] at e_1097_17
  have hr := e_1097_17
  linear_combination hr

theorem publicBatchWrapper86_f18205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 75) = a (.wire 49 47) * a (.virt 9587) := by
  have c67740 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67741 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67742 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1097_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_18
  simp only [← c67740, ← c67741, ← c67742] at e_1097_18
  have hr := e_1097_18
  linear_combination hr

theorem publicBatchWrapper86_f18206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1097 79) = a (.wire 49 47) * a (.virt 9588) := by
  have c67743 := (publicBatchWrapper86_copies2116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67744 := (publicBatchWrapper86_copies2117 a h).1
  have c67745 := (publicBatchWrapper86_copies2117 a h).2.1
  have e_1097_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1097 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1097_19
  simp only [← c67743, ← c67744, ← c67745] at e_1097_19
  have hr := e_1097_19
  linear_combination hr

theorem publicBatchWrapper86_f18207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 3) = a (.wire 49 47) * a (.virt 9589) := by
  have c67746 := (publicBatchWrapper86_copies2117 a h).2.2.1
  have c67747 := (publicBatchWrapper86_copies2117 a h).2.2.2.1
  have c67748 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.1
  have e_1098_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_0
  simp only [← c67746, ← c67747, ← c67748] at e_1098_0
  have hr := e_1098_0
  linear_combination hr

theorem publicBatchWrapper86_f18208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 7) = a (.wire 49 47) * a (.virt 9590) := by
  have c67749 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.1
  have c67750 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.1
  have c67751 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.1
  have e_1098_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_1
  simp only [← c67749, ← c67750, ← c67751] at e_1098_1
  have hr := e_1098_1
  linear_combination hr

theorem publicBatchWrapper86_f18209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 11) = a (.wire 49 47) * a (.virt 9591) := by
  have c67752 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.1
  have c67753 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.1
  have c67754 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1098_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_2
  simp only [← c67752, ← c67753, ← c67754] at e_1098_2
  have hr := e_1098_2
  linear_combination hr

theorem publicBatchWrapper86_f18210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 15) = a (.wire 49 47) * a (.virt 9592) := by
  have c67755 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67756 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67757 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_3
  simp only [← c67755, ← c67756, ← c67757] at e_1098_3
  have hr := e_1098_3
  linear_combination hr

theorem publicBatchWrapper86_f18211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 19) = a (.wire 49 47) * a (.virt 9593) := by
  have c67758 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67759 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67760 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_4
  simp only [← c67758, ← c67759, ← c67760] at e_1098_4
  have hr := e_1098_4
  linear_combination hr

theorem publicBatchWrapper86_f18212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 23) = a (.wire 49 47) * a (.virt 9594) := by
  have c67761 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67762 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67763 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_5
  simp only [← c67761, ← c67762, ← c67763] at e_1098_5
  have hr := e_1098_5
  linear_combination hr

theorem publicBatchWrapper86_f18213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 27) = a (.wire 49 47) * a (.virt 9595) := by
  have c67764 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67765 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67766 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_6
  simp only [← c67764, ← c67765, ← c67766] at e_1098_6
  have hr := e_1098_6
  linear_combination hr

theorem publicBatchWrapper86_f18214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 31) = a (.wire 49 47) * a (.virt 9596) := by
  have c67767 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67768 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67769 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_7
  simp only [← c67767, ← c67768, ← c67769] at e_1098_7
  have hr := e_1098_7
  linear_combination hr

theorem publicBatchWrapper86_f18215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 35) = a (.wire 49 47) * a (.virt 9597) := by
  have c67770 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67771 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67772 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_8
  simp only [← c67770, ← c67771, ← c67772] at e_1098_8
  have hr := e_1098_8
  linear_combination hr

theorem publicBatchWrapper86_f18216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 39) = a (.wire 49 47) * a (.virt 9598) := by
  have c67773 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67774 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67775 := (publicBatchWrapper86_copies2117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1098_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_9
  simp only [← c67773, ← c67774, ← c67775] at e_1098_9
  have hr := e_1098_9
  linear_combination hr

theorem publicBatchWrapper86_f18217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 43) = a (.wire 49 47) * a (.virt 9599) := by
  have c67776 := (publicBatchWrapper86_copies2118 a h).1
  have c67777 := (publicBatchWrapper86_copies2118 a h).2.1
  have c67778 := (publicBatchWrapper86_copies2118 a h).2.2.1
  have e_1098_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_10
  simp only [← c67776, ← c67777, ← c67778] at e_1098_10
  have hr := e_1098_10
  linear_combination hr

theorem publicBatchWrapper86_f18218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 47) = a (.wire 49 47) * a (.virt 9600) := by
  have c67779 := (publicBatchWrapper86_copies2118 a h).2.2.2.1
  have c67780 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.1
  have c67781 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.1
  have e_1098_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_11
  simp only [← c67779, ← c67780, ← c67781] at e_1098_11
  have hr := e_1098_11
  linear_combination hr

theorem publicBatchWrapper86_f18219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 51) = a (.wire 49 47) * a (.virt 9601) := by
  have c67782 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.1
  have c67783 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.1
  have c67784 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.1
  have e_1098_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_12
  simp only [← c67782, ← c67783, ← c67784] at e_1098_12
  have hr := e_1098_12
  linear_combination hr

theorem publicBatchWrapper86_f18220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 55) = a (.wire 51 3) * a (.virt 9770) := by
  have c67785 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.1
  have c67786 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67787 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_13
  simp only [← c67785, ← c67786, ← c67787] at e_1098_13
  have hr := e_1098_13
  linear_combination hr

theorem publicBatchWrapper86_f18221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 59) = a (.wire 51 3) * a (.virt 9771) := by
  have c67788 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67789 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67790 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_14
  simp only [← c67788, ← c67789, ← c67790] at e_1098_14
  have hr := e_1098_14
  linear_combination hr

theorem publicBatchWrapper86_f18222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 63) = a (.wire 51 3) * a (.virt 9772) := by
  have c67791 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67792 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67793 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_15
  simp only [← c67791, ← c67792, ← c67793] at e_1098_15
  have hr := e_1098_15
  linear_combination hr

theorem publicBatchWrapper86_f18223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 67) = a (.wire 51 3) * a (.virt 9773) := by
  have c67794 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67795 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67796 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_16
  simp only [← c67794, ← c67795, ← c67796] at e_1098_16
  have hr := e_1098_16
  linear_combination hr

theorem publicBatchWrapper86_f18224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 71) = a (.wire 51 3) * a (.virt 9774) := by
  have c67797 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67798 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67799 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_17
  simp only [← c67797, ← c67798, ← c67799] at e_1098_17
  have hr := e_1098_17
  linear_combination hr

theorem publicBatchWrapper86_f18225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 75) = a (.wire 51 3) * a (.virt 9775) := by
  have c67800 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67801 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67802 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_18
  simp only [← c67800, ← c67801, ← c67802] at e_1098_18
  have hr := e_1098_18
  linear_combination hr

theorem publicBatchWrapper86_f18226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1098 79) = a (.wire 51 3) * a (.virt 9776) := by
  have c67803 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67804 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67805 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1098_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1098 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1098_19
  simp only [← c67803, ← c67804, ← c67805] at e_1098_19
  have hr := e_1098_19
  linear_combination hr

theorem publicBatchWrapper86_f18227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 3) = a (.wire 51 3) * a (.virt 9777) := by
  have c67806 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67807 := (publicBatchWrapper86_copies2118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67808 := (publicBatchWrapper86_copies2119 a h).1
  have e_1099_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_0
  simp only [← c67806, ← c67807, ← c67808] at e_1099_0
  have hr := e_1099_0
  linear_combination hr

theorem publicBatchWrapper86_f18228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 7) = a (.wire 51 3) * a (.virt 9778) := by
  have c67809 := (publicBatchWrapper86_copies2119 a h).2.1
  have c67810 := (publicBatchWrapper86_copies2119 a h).2.2.1
  have c67811 := (publicBatchWrapper86_copies2119 a h).2.2.2.1
  have e_1099_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_1
  simp only [← c67809, ← c67810, ← c67811] at e_1099_1
  have hr := e_1099_1
  linear_combination hr

theorem publicBatchWrapper86_f18229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 11) = a (.wire 51 3) * a (.virt 9779) := by
  have c67812 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.1
  have c67813 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.1
  have c67814 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.1
  have e_1099_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_2
  simp only [← c67812, ← c67813, ← c67814] at e_1099_2
  have hr := e_1099_2
  linear_combination hr

theorem publicBatchWrapper86_f18230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 15) = a (.wire 51 3) * a (.virt 9780) := by
  have c67815 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.1
  have c67816 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.1
  have c67817 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.1
  have e_1099_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_3
  simp only [← c67815, ← c67816, ← c67817] at e_1099_3
  have hr := e_1099_3
  linear_combination hr

theorem publicBatchWrapper86_f18231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 19) = a (.wire 51 3) * a (.virt 9781) := by
  have c67818 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67819 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67820 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_4
  simp only [← c67818, ← c67819, ← c67820] at e_1099_4
  have hr := e_1099_4
  linear_combination hr

theorem publicBatchWrapper86_f18232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 23) = a (.wire 51 3) * a (.virt 9782) := by
  have c67821 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67822 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67823 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_5
  simp only [← c67821, ← c67822, ← c67823] at e_1099_5
  have hr := e_1099_5
  linear_combination hr

theorem publicBatchWrapper86_f18233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 27) = a (.wire 51 3) * a (.virt 9783) := by
  have c67824 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67825 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67826 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_6
  simp only [← c67824, ← c67825, ← c67826] at e_1099_6
  have hr := e_1099_6
  linear_combination hr

theorem publicBatchWrapper86_f18234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 31) = a (.wire 51 3) * a (.virt 9784) := by
  have c67827 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67828 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67829 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_7
  simp only [← c67827, ← c67828, ← c67829] at e_1099_7
  have hr := e_1099_7
  linear_combination hr

theorem publicBatchWrapper86_f18235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 35) = a (.wire 51 3) * a (.virt 9785) := by
  have c67830 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67831 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67832 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_8
  simp only [← c67830, ← c67831, ← c67832] at e_1099_8
  have hr := e_1099_8
  linear_combination hr

theorem publicBatchWrapper86_f18236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 39) = a (.wire 51 3) * a (.virt 9786) := by
  have c67833 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67834 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67835 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_9
  simp only [← c67833, ← c67834, ← c67835] at e_1099_9
  have hr := e_1099_9
  linear_combination hr

theorem publicBatchWrapper86_f18237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 43) = a (.wire 51 3) * a (.virt 9787) := by
  have c67836 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67837 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67838 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_10
  simp only [← c67836, ← c67837, ← c67838] at e_1099_10
  have hr := e_1099_10
  linear_combination hr

theorem publicBatchWrapper86_f18238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 47) = a (.wire 51 3) * a (.virt 9788) := by
  have c67839 := (publicBatchWrapper86_copies2119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67840 := (publicBatchWrapper86_copies2120 a h).1
  have c67841 := (publicBatchWrapper86_copies2120 a h).2.1
  have e_1099_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_11
  simp only [← c67839, ← c67840, ← c67841] at e_1099_11
  have hr := e_1099_11
  linear_combination hr

theorem publicBatchWrapper86_f18239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 51) = a (.wire 51 3) * a (.virt 9789) := by
  have c67842 := (publicBatchWrapper86_copies2120 a h).2.2.1
  have c67843 := (publicBatchWrapper86_copies2120 a h).2.2.2.1
  have c67844 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.1
  have e_1099_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_12
  simp only [← c67842, ← c67843, ← c67844] at e_1099_12
  have hr := e_1099_12
  linear_combination hr

theorem publicBatchWrapper86_f18240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 55) = a (.wire 51 3) * a (.virt 9790) := by
  have c67845 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.1
  have c67846 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.1
  have c67847 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.1
  have e_1099_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_13
  simp only [← c67845, ← c67846, ← c67847] at e_1099_13
  have hr := e_1099_13
  linear_combination hr

theorem publicBatchWrapper86_f18241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 59) = a (.wire 51 3) * a (.virt 9791) := by
  have c67848 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.1
  have c67849 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.1
  have c67850 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1099_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_14
  simp only [← c67848, ← c67849, ← c67850] at e_1099_14
  have hr := e_1099_14
  linear_combination hr

theorem publicBatchWrapper86_f18242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 63) = a (.wire 51 3) * a (.virt 9792) := by
  have c67851 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67852 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67853 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_15
  simp only [← c67851, ← c67852, ← c67853] at e_1099_15
  have hr := e_1099_15
  linear_combination hr

theorem publicBatchWrapper86_f18243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 67) = a (.wire 51 3) * a (.virt 9793) := by
  have c67854 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67855 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67856 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_16
  simp only [← c67854, ← c67855, ← c67856] at e_1099_16
  have hr := e_1099_16
  linear_combination hr

theorem publicBatchWrapper86_f18244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 71) = a (.wire 51 3) * a (.virt 9794) := by
  have c67857 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67858 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67859 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_17
  simp only [← c67857, ← c67858, ← c67859] at e_1099_17
  have hr := e_1099_17
  linear_combination hr

theorem publicBatchWrapper86_f18245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 75) = a (.wire 51 3) * a (.virt 9795) := by
  have c67860 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67861 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67862 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_18
  simp only [← c67860, ← c67861, ← c67862] at e_1099_18
  have hr := e_1099_18
  linear_combination hr

theorem publicBatchWrapper86_f18246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1099 79) = a (.wire 51 3) * a (.virt 9796) := by
  have c67863 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67864 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67865 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1099_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1099 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1099_19
  simp only [← c67863, ← c67864, ← c67865] at e_1099_19
  have hr := e_1099_19
  linear_combination hr

theorem publicBatchWrapper86_f18247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 3) = a (.wire 51 3) * a (.virt 9797) := by
  have c67866 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67867 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67868 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_0
  simp only [← c67866, ← c67867, ← c67868] at e_1100_0
  have hr := e_1100_0
  linear_combination hr

theorem publicBatchWrapper86_f18248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 7) = a (.wire 51 3) * a (.virt 9798) := by
  have c67869 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67870 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67871 := (publicBatchWrapper86_copies2120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1100_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_1
  simp only [← c67869, ← c67870, ← c67871] at e_1100_1
  have hr := e_1100_1
  linear_combination hr

theorem publicBatchWrapper86_f18249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 11) = a (.wire 51 3) * a (.virt 9799) := by
  have c67872 := (publicBatchWrapper86_copies2121 a h).1
  have c67873 := (publicBatchWrapper86_copies2121 a h).2.1
  have c67874 := (publicBatchWrapper86_copies2121 a h).2.2.1
  have e_1100_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_2
  simp only [← c67872, ← c67873, ← c67874] at e_1100_2
  have hr := e_1100_2
  linear_combination hr

theorem publicBatchWrapper86_f18250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 15) = a (.wire 51 3) * a (.virt 9800) := by
  have c67875 := (publicBatchWrapper86_copies2121 a h).2.2.2.1
  have c67876 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.1
  have c67877 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.1
  have e_1100_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_3
  simp only [← c67875, ← c67876, ← c67877] at e_1100_3
  have hr := e_1100_3
  linear_combination hr

theorem publicBatchWrapper86_f18251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 19) = a (.wire 51 3) * a (.virt 9801) := by
  have c67878 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.1
  have c67879 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.1
  have c67880 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.1
  have e_1100_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_4
  simp only [← c67878, ← c67879, ← c67880] at e_1100_4
  have hr := e_1100_4
  linear_combination hr

theorem publicBatchWrapper86_f18252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 23) = a (.wire 51 39) * a (.virt 9970) := by
  have c67881 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.1
  have c67882 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67883 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_5
  simp only [← c67881, ← c67882, ← c67883] at e_1100_5
  have hr := e_1100_5
  linear_combination hr

theorem publicBatchWrapper86_f18253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 27) = a (.wire 51 39) * a (.virt 9971) := by
  have c67884 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67885 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67886 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_6
  simp only [← c67884, ← c67885, ← c67886] at e_1100_6
  have hr := e_1100_6
  linear_combination hr

theorem publicBatchWrapper86_f18254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 31) = a (.wire 51 39) * a (.virt 9972) := by
  have c67887 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67888 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67889 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_7
  simp only [← c67887, ← c67888, ← c67889] at e_1100_7
  have hr := e_1100_7
  linear_combination hr

theorem publicBatchWrapper86_f18255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 35) = a (.wire 51 39) * a (.virt 9973) := by
  have c67890 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67891 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67892 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_8
  simp only [← c67890, ← c67891, ← c67892] at e_1100_8
  have hr := e_1100_8
  linear_combination hr

theorem publicBatchWrapper86_f18256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 39) = a (.wire 51 39) * a (.virt 9974) := by
  have c67893 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67894 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67895 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_9
  simp only [← c67893, ← c67894, ← c67895] at e_1100_9
  have hr := e_1100_9
  linear_combination hr

theorem publicBatchWrapper86_f18257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 43) = a (.wire 51 39) * a (.virt 9975) := by
  have c67896 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67897 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67898 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_10
  simp only [← c67896, ← c67897, ← c67898] at e_1100_10
  have hr := e_1100_10
  linear_combination hr

theorem publicBatchWrapper86_f18258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 47) = a (.wire 51 39) * a (.virt 9976) := by
  have c67899 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67900 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67901 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_11
  simp only [← c67899, ← c67900, ← c67901] at e_1100_11
  have hr := e_1100_11
  linear_combination hr

theorem publicBatchWrapper86_f18259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 51) = a (.wire 51 39) * a (.virt 9977) := by
  have c67902 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67903 := (publicBatchWrapper86_copies2121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67904 := (publicBatchWrapper86_copies2122 a h).1
  have e_1100_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_12
  simp only [← c67902, ← c67903, ← c67904] at e_1100_12
  have hr := e_1100_12
  linear_combination hr

theorem publicBatchWrapper86_f18260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 55) = a (.wire 51 39) * a (.virt 9978) := by
  have c67905 := (publicBatchWrapper86_copies2122 a h).2.1
  have c67906 := (publicBatchWrapper86_copies2122 a h).2.2.1
  have c67907 := (publicBatchWrapper86_copies2122 a h).2.2.2.1
  have e_1100_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_13
  simp only [← c67905, ← c67906, ← c67907] at e_1100_13
  have hr := e_1100_13
  linear_combination hr

theorem publicBatchWrapper86_f18261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 59) = a (.wire 51 39) * a (.virt 9979) := by
  have c67908 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.1
  have c67909 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.1
  have c67910 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.1
  have e_1100_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_14
  simp only [← c67908, ← c67909, ← c67910] at e_1100_14
  have hr := e_1100_14
  linear_combination hr

theorem publicBatchWrapper86_f18262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 63) = a (.wire 51 39) * a (.virt 9980) := by
  have c67911 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.1
  have c67912 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.1
  have c67913 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.1
  have e_1100_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_15
  simp only [← c67911, ← c67912, ← c67913] at e_1100_15
  have hr := e_1100_15
  linear_combination hr

theorem publicBatchWrapper86_f18263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 67) = a (.wire 51 39) * a (.virt 9981) := by
  have c67914 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67915 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67916 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_16
  simp only [← c67914, ← c67915, ← c67916] at e_1100_16
  have hr := e_1100_16
  linear_combination hr

theorem publicBatchWrapper86_f18264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 71) = a (.wire 51 39) * a (.virt 9982) := by
  have c67917 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67918 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67919 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_17
  simp only [← c67917, ← c67918, ← c67919] at e_1100_17
  have hr := e_1100_17
  linear_combination hr

theorem publicBatchWrapper86_f18265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 75) = a (.wire 51 39) * a (.virt 9983) := by
  have c67920 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67921 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67922 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_18
  simp only [← c67920, ← c67921, ← c67922] at e_1100_18
  have hr := e_1100_18
  linear_combination hr

theorem publicBatchWrapper86_f18266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1100 79) = a (.wire 51 39) * a (.virt 9984) := by
  have c67923 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67924 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67925 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1100_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1100_19
  simp only [← c67923, ← c67924, ← c67925] at e_1100_19
  have hr := e_1100_19
  linear_combination hr

theorem publicBatchWrapper86_f18267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 3) = a (.wire 51 39) * a (.virt 9985) := by
  have c67926 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67927 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67928 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_0
  simp only [← c67926, ← c67927, ← c67928] at e_1101_0
  have hr := e_1101_0
  linear_combination hr

theorem publicBatchWrapper86_f18268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 7) = a (.wire 51 39) * a (.virt 9986) := by
  have c67929 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67930 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67931 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_1
  simp only [← c67929, ← c67930, ← c67931] at e_1101_1
  have hr := e_1101_1
  linear_combination hr

theorem publicBatchWrapper86_f18269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 11) = a (.wire 51 39) * a (.virt 9987) := by
  have c67932 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67933 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67934 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_2
  simp only [← c67932, ← c67933, ← c67934] at e_1101_2
  have hr := e_1101_2
  linear_combination hr

theorem publicBatchWrapper86_f18270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 15) = a (.wire 51 39) * a (.virt 9988) := by
  have c67935 := (publicBatchWrapper86_copies2122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c67936 := (publicBatchWrapper86_copies2123 a h).1
  have c67937 := (publicBatchWrapper86_copies2123 a h).2.1
  have e_1101_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_3
  simp only [← c67935, ← c67936, ← c67937] at e_1101_3
  have hr := e_1101_3
  linear_combination hr

theorem publicBatchWrapper86_f18271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 19) = a (.wire 51 39) * a (.virt 9989) := by
  have c67938 := (publicBatchWrapper86_copies2123 a h).2.2.1
  have c67939 := (publicBatchWrapper86_copies2123 a h).2.2.2.1
  have c67940 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.1
  have e_1101_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_4
  simp only [← c67938, ← c67939, ← c67940] at e_1101_4
  have hr := e_1101_4
  linear_combination hr

theorem publicBatchWrapper86_f18272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 23) = a (.wire 51 39) * a (.virt 9990) := by
  have c67941 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.1
  have c67942 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.1
  have c67943 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.1
  have e_1101_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_5
  simp only [← c67941, ← c67942, ← c67943] at e_1101_5
  have hr := e_1101_5
  linear_combination hr

theorem publicBatchWrapper86_f18273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 27) = a (.wire 51 39) * a (.virt 9991) := by
  have c67944 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.1
  have c67945 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.1
  have c67946 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1101_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_6
  simp only [← c67944, ← c67945, ← c67946] at e_1101_6
  have hr := e_1101_6
  linear_combination hr

theorem publicBatchWrapper86_f18274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 31) = a (.wire 51 39) * a (.virt 9992) := by
  have c67947 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c67948 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67949 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_7
  simp only [← c67947, ← c67948, ← c67949] at e_1101_7
  have hr := e_1101_7
  linear_combination hr

theorem publicBatchWrapper86_f18275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 35) = a (.wire 51 39) * a (.virt 9993) := by
  have c67950 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67951 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67952 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_8
  simp only [← c67950, ← c67951, ← c67952] at e_1101_8
  have hr := e_1101_8
  linear_combination hr

theorem publicBatchWrapper86_f18276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 39) = a (.wire 51 39) * a (.virt 9994) := by
  have c67953 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67954 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67955 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_9
  simp only [← c67953, ← c67954, ← c67955] at e_1101_9
  have hr := e_1101_9
  linear_combination hr

theorem publicBatchWrapper86_f18277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 43) = a (.wire 51 39) * a (.virt 9995) := by
  have c67956 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67957 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67958 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_10
  simp only [← c67956, ← c67957, ← c67958] at e_1101_10
  have hr := e_1101_10
  linear_combination hr

theorem publicBatchWrapper86_f18278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 47) = a (.wire 51 39) * a (.virt 9996) := by
  have c67959 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67960 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67961 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_11
  simp only [← c67959, ← c67960, ← c67961] at e_1101_11
  have hr := e_1101_11
  linear_combination hr

theorem publicBatchWrapper86_f18279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 51) = a (.wire 51 39) * a (.virt 9997) := by
  have c67962 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67963 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67964 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_12
  simp only [← c67962, ← c67963, ← c67964] at e_1101_12
  have hr := e_1101_12
  linear_combination hr

theorem publicBatchWrapper86_f18280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 55) = a (.wire 51 39) * a (.virt 9998) := by
  have c67965 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67966 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67967 := (publicBatchWrapper86_copies2123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1101_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_13
  simp only [← c67965, ← c67966, ← c67967] at e_1101_13
  have hr := e_1101_13
  linear_combination hr

theorem publicBatchWrapper86_f18281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 59) = a (.wire 51 39) * a (.virt 9999) := by
  have c67968 := (publicBatchWrapper86_copies2124 a h).1
  have c67969 := (publicBatchWrapper86_copies2124 a h).2.1
  have c67970 := (publicBatchWrapper86_copies2124 a h).2.2.1
  have e_1101_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_14
  simp only [← c67968, ← c67969, ← c67970] at e_1101_14
  have hr := e_1101_14
  linear_combination hr

theorem publicBatchWrapper86_f18282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 63) = a (.wire 51 39) * a (.virt 10000) := by
  have c67971 := (publicBatchWrapper86_copies2124 a h).2.2.2.1
  have c67972 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.1
  have c67973 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.1
  have e_1101_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_15
  simp only [← c67971, ← c67972, ← c67973] at e_1101_15
  have hr := e_1101_15
  linear_combination hr

theorem publicBatchWrapper86_f18283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 67) = a (.wire 51 39) * a (.virt 10001) := by
  have c67974 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.1
  have c67975 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.1
  have c67976 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.1
  have e_1101_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_16
  simp only [← c67974, ← c67975, ← c67976] at e_1101_16
  have hr := e_1101_16
  linear_combination hr

theorem publicBatchWrapper86_f18284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 71) = a (.wire 51 75) * a (.virt 10170) := by
  have c67977 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.1
  have c67978 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.1
  have c67979 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_17
  simp only [← c67977, ← c67978, ← c67979] at e_1101_17
  have hr := e_1101_17
  linear_combination hr

theorem publicBatchWrapper86_f18285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 75) = a (.wire 51 75) * a (.virt 10171) := by
  have c67980 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67981 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67982 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_18
  simp only [← c67980, ← c67981, ← c67982] at e_1101_18
  have hr := e_1101_18
  linear_combination hr

theorem publicBatchWrapper86_f18286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1101 79) = a (.wire 51 75) * a (.virt 10172) := by
  have c67983 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67984 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67985 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1101_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1101_19
  simp only [← c67983, ← c67984, ← c67985] at e_1101_19
  have hr := e_1101_19
  linear_combination hr

theorem publicBatchWrapper86_f18287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 3) = a (.wire 51 75) * a (.virt 10173) := by
  have c67986 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67987 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67988 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_0
  simp only [← c67986, ← c67987, ← c67988] at e_1102_0
  have hr := e_1102_0
  linear_combination hr

theorem publicBatchWrapper86_f18288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 7) = a (.wire 51 75) * a (.virt 10174) := by
  have c67989 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67990 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67991 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_1
  simp only [← c67989, ← c67990, ← c67991] at e_1102_1
  have hr := e_1102_1
  linear_combination hr

theorem publicBatchWrapper86_f18289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 11) = a (.wire 51 75) * a (.virt 10175) := by
  have c67992 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67993 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67994 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_2
  simp only [← c67992, ← c67993, ← c67994] at e_1102_2
  have hr := e_1102_2
  linear_combination hr

theorem publicBatchWrapper86_f18290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 15) = a (.wire 51 75) * a (.virt 10176) := by
  have c67995 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67996 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67997 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_3
  simp only [← c67995, ← c67996, ← c67997] at e_1102_3
  have hr := e_1102_3
  linear_combination hr

theorem publicBatchWrapper86_f18291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 19) = a (.wire 51 75) * a (.virt 10177) := by
  have c67998 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c67999 := (publicBatchWrapper86_copies2124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68000 := (publicBatchWrapper86_copies2125 a h).1
  have e_1102_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_4
  simp only [← c67998, ← c67999, ← c68000] at e_1102_4
  have hr := e_1102_4
  linear_combination hr

theorem publicBatchWrapper86_f18292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 23) = a (.wire 51 75) * a (.virt 10178) := by
  have c68001 := (publicBatchWrapper86_copies2125 a h).2.1
  have c68002 := (publicBatchWrapper86_copies2125 a h).2.2.1
  have c68003 := (publicBatchWrapper86_copies2125 a h).2.2.2.1
  have e_1102_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_5
  simp only [← c68001, ← c68002, ← c68003] at e_1102_5
  have hr := e_1102_5
  linear_combination hr

theorem publicBatchWrapper86_f18293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 27) = a (.wire 51 75) * a (.virt 10179) := by
  have c68004 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.1
  have c68005 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.1
  have c68006 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.1
  have e_1102_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_6
  simp only [← c68004, ← c68005, ← c68006] at e_1102_6
  have hr := e_1102_6
  linear_combination hr

theorem publicBatchWrapper86_f18294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 31) = a (.wire 51 75) * a (.virt 10180) := by
  have c68007 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.1
  have c68008 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.1
  have c68009 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.1
  have e_1102_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_7
  simp only [← c68007, ← c68008, ← c68009] at e_1102_7
  have hr := e_1102_7
  linear_combination hr

theorem publicBatchWrapper86_f18295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 35) = a (.wire 51 75) * a (.virt 10181) := by
  have c68010 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68011 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68012 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_8
  simp only [← c68010, ← c68011, ← c68012] at e_1102_8
  have hr := e_1102_8
  linear_combination hr

theorem publicBatchWrapper86_f18296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 39) = a (.wire 51 75) * a (.virt 10182) := by
  have c68013 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68014 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68015 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_9
  simp only [← c68013, ← c68014, ← c68015] at e_1102_9
  have hr := e_1102_9
  linear_combination hr

theorem publicBatchWrapper86_f18297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 43) = a (.wire 51 75) * a (.virt 10183) := by
  have c68016 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68017 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68018 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_10
  simp only [← c68016, ← c68017, ← c68018] at e_1102_10
  have hr := e_1102_10
  linear_combination hr

theorem publicBatchWrapper86_f18298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 47) = a (.wire 51 75) * a (.virt 10184) := by
  have c68019 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68020 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68021 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_11
  simp only [← c68019, ← c68020, ← c68021] at e_1102_11
  have hr := e_1102_11
  linear_combination hr

theorem publicBatchWrapper86_f18299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 51) = a (.wire 51 75) * a (.virt 10185) := by
  have c68022 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68023 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68024 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_12
  simp only [← c68022, ← c68023, ← c68024] at e_1102_12
  have hr := e_1102_12
  linear_combination hr

theorem publicBatchWrapper86_f18300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 55) = a (.wire 51 75) * a (.virt 10186) := by
  have c68025 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68026 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68027 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_13
  simp only [← c68025, ← c68026, ← c68027] at e_1102_13
  have hr := e_1102_13
  linear_combination hr

theorem publicBatchWrapper86_f18301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 59) = a (.wire 51 75) * a (.virt 10187) := by
  have c68028 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68029 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68030 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_14
  simp only [← c68028, ← c68029, ← c68030] at e_1102_14
  have hr := e_1102_14
  linear_combination hr

theorem publicBatchWrapper86_f18302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 63) = a (.wire 51 75) * a (.virt 10188) := by
  have c68031 := (publicBatchWrapper86_copies2125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68032 := (publicBatchWrapper86_copies2126 a h).1
  have c68033 := (publicBatchWrapper86_copies2126 a h).2.1
  have e_1102_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_15
  simp only [← c68031, ← c68032, ← c68033] at e_1102_15
  have hr := e_1102_15
  linear_combination hr

theorem publicBatchWrapper86_f18303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 67) = a (.wire 51 75) * a (.virt 10189) := by
  have c68034 := (publicBatchWrapper86_copies2126 a h).2.2.1
  have c68035 := (publicBatchWrapper86_copies2126 a h).2.2.2.1
  have c68036 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.1
  have e_1102_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_16
  simp only [← c68034, ← c68035, ← c68036] at e_1102_16
  have hr := e_1102_16
  linear_combination hr

theorem publicBatchWrapper86_f18304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 71) = a (.wire 51 75) * a (.virt 10190) := by
  have c68037 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.1
  have c68038 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.1
  have c68039 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.1
  have e_1102_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_17
  simp only [← c68037, ← c68038, ← c68039] at e_1102_17
  have hr := e_1102_17
  linear_combination hr

theorem publicBatchWrapper86_f18305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 75) = a (.wire 51 75) * a (.virt 10191) := by
  have c68040 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.1
  have c68041 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.1
  have c68042 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1102_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_18
  simp only [← c68040, ← c68041, ← c68042] at e_1102_18
  have hr := e_1102_18
  linear_combination hr

theorem publicBatchWrapper86_f18306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1102 79) = a (.wire 51 75) * a (.virt 10192) := by
  have c68043 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68044 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68045 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1102_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1102_19
  simp only [← c68043, ← c68044, ← c68045] at e_1102_19
  have hr := e_1102_19
  linear_combination hr

theorem publicBatchWrapper86_f18307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 3) = a (.wire 51 75) * a (.virt 10193) := by
  have c68046 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68047 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68048 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_0
  simp only [← c68046, ← c68047, ← c68048] at e_1103_0
  have hr := e_1103_0
  linear_combination hr

theorem publicBatchWrapper86_f18308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 7) = a (.wire 51 75) * a (.virt 10194) := by
  have c68049 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68050 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68051 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_1
  simp only [← c68049, ← c68050, ← c68051] at e_1103_1
  have hr := e_1103_1
  linear_combination hr

theorem publicBatchWrapper86_f18309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 11) = a (.wire 51 75) * a (.virt 10195) := by
  have c68052 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68053 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68054 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_2
  simp only [← c68052, ← c68053, ← c68054] at e_1103_2
  have hr := e_1103_2
  linear_combination hr

theorem publicBatchWrapper86_f18310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 15) = a (.wire 51 75) * a (.virt 10196) := by
  have c68055 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68056 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68057 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_3
  simp only [← c68055, ← c68056, ← c68057] at e_1103_3
  have hr := e_1103_3
  linear_combination hr

theorem publicBatchWrapper86_f18311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 19) = a (.wire 51 75) * a (.virt 10197) := by
  have c68058 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68059 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68060 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_4
  simp only [← c68058, ← c68059, ← c68060] at e_1103_4
  have hr := e_1103_4
  linear_combination hr

theorem publicBatchWrapper86_f18312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 23) = a (.wire 51 75) * a (.virt 10198) := by
  have c68061 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68062 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68063 := (publicBatchWrapper86_copies2126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1103_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_5
  simp only [← c68061, ← c68062, ← c68063] at e_1103_5
  have hr := e_1103_5
  linear_combination hr

theorem publicBatchWrapper86_f18313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 27) = a (.wire 51 75) * a (.virt 10199) := by
  have c68064 := (publicBatchWrapper86_copies2127 a h).1
  have c68065 := (publicBatchWrapper86_copies2127 a h).2.1
  have c68066 := (publicBatchWrapper86_copies2127 a h).2.2.1
  have e_1103_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_6
  simp only [← c68064, ← c68065, ← c68066] at e_1103_6
  have hr := e_1103_6
  linear_combination hr

theorem publicBatchWrapper86_f18314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 31) = a (.wire 51 75) * a (.virt 10200) := by
  have c68067 := (publicBatchWrapper86_copies2127 a h).2.2.2.1
  have c68068 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.1
  have c68069 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.1
  have e_1103_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_7
  simp only [← c68067, ← c68068, ← c68069] at e_1103_7
  have hr := e_1103_7
  linear_combination hr

theorem publicBatchWrapper86_f18315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 35) = a (.wire 51 75) * a (.virt 10201) := by
  have c68070 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.1
  have c68071 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.1
  have c68072 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.1
  have e_1103_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_8
  simp only [← c68070, ← c68071, ← c68072] at e_1103_8
  have hr := e_1103_8
  linear_combination hr

theorem publicBatchWrapper86_f18316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 39) = a (.wire 53 31) * a (.virt 10370) := by
  have c68073 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.1
  have c68074 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68075 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_9
  simp only [← c68073, ← c68074, ← c68075] at e_1103_9
  have hr := e_1103_9
  linear_combination hr

theorem publicBatchWrapper86_f18317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 43) = a (.wire 53 31) * a (.virt 10371) := by
  have c68076 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68077 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68078 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_10
  simp only [← c68076, ← c68077, ← c68078] at e_1103_10
  have hr := e_1103_10
  linear_combination hr

theorem publicBatchWrapper86_f18318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 47) = a (.wire 53 31) * a (.virt 10372) := by
  have c68079 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68080 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68081 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_11
  simp only [← c68079, ← c68080, ← c68081] at e_1103_11
  have hr := e_1103_11
  linear_combination hr

theorem publicBatchWrapper86_f18319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 51) = a (.wire 53 31) * a (.virt 10373) := by
  have c68082 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68083 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68084 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_12
  simp only [← c68082, ← c68083, ← c68084] at e_1103_12
  have hr := e_1103_12
  linear_combination hr

theorem publicBatchWrapper86_f18320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 55) = a (.wire 53 31) * a (.virt 10374) := by
  have c68085 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68086 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68087 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_13
  simp only [← c68085, ← c68086, ← c68087] at e_1103_13
  have hr := e_1103_13
  linear_combination hr

theorem publicBatchWrapper86_f18321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 59) = a (.wire 53 31) * a (.virt 10375) := by
  have c68088 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68089 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68090 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_14
  simp only [← c68088, ← c68089, ← c68090] at e_1103_14
  have hr := e_1103_14
  linear_combination hr

theorem publicBatchWrapper86_f18322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 63) = a (.wire 53 31) * a (.virt 10376) := by
  have c68091 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68092 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68093 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1103_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_15
  simp only [← c68091, ← c68092, ← c68093] at e_1103_15
  have hr := e_1103_15
  linear_combination hr

theorem publicBatchWrapper86_f18323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 67) = a (.wire 53 31) * a (.virt 10377) := by
  have c68094 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68095 := (publicBatchWrapper86_copies2127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68096 := (publicBatchWrapper86_copies2128 a h).1
  have e_1103_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_16
  simp only [← c68094, ← c68095, ← c68096] at e_1103_16
  have hr := e_1103_16
  linear_combination hr

theorem publicBatchWrapper86_f18324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 71) = a (.wire 53 31) * a (.virt 10378) := by
  have c68097 := (publicBatchWrapper86_copies2128 a h).2.1
  have c68098 := (publicBatchWrapper86_copies2128 a h).2.2.1
  have c68099 := (publicBatchWrapper86_copies2128 a h).2.2.2.1
  have e_1103_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_17
  simp only [← c68097, ← c68098, ← c68099] at e_1103_17
  have hr := e_1103_17
  linear_combination hr

theorem publicBatchWrapper86_f18325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 75) = a (.wire 53 31) * a (.virt 10379) := by
  have c68100 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.1
  have c68101 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.1
  have c68102 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.1
  have e_1103_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_18
  simp only [← c68100, ← c68101, ← c68102] at e_1103_18
  have hr := e_1103_18
  linear_combination hr

theorem publicBatchWrapper86_f18326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1103 79) = a (.wire 53 31) * a (.virt 10380) := by
  have c68103 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.1
  have c68104 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.1
  have c68105 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.1
  have e_1103_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1103_19
  simp only [← c68103, ← c68104, ← c68105] at e_1103_19
  have hr := e_1103_19
  linear_combination hr

theorem publicBatchWrapper86_f18327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 3) = a (.wire 53 31) * a (.virt 10381) := by
  have c68106 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68107 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68108 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_0
  simp only [← c68106, ← c68107, ← c68108] at e_1104_0
  have hr := e_1104_0
  linear_combination hr

theorem publicBatchWrapper86_f18328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 7) = a (.wire 53 31) * a (.virt 10382) := by
  have c68109 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68110 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68111 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_1
  simp only [← c68109, ← c68110, ← c68111] at e_1104_1
  have hr := e_1104_1
  linear_combination hr

theorem publicBatchWrapper86_f18329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 11) = a (.wire 53 31) * a (.virt 10383) := by
  have c68112 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68113 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68114 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_2
  simp only [← c68112, ← c68113, ← c68114] at e_1104_2
  have hr := e_1104_2
  linear_combination hr

theorem publicBatchWrapper86_f18330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 15) = a (.wire 53 31) * a (.virt 10384) := by
  have c68115 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68116 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68117 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_3
  simp only [← c68115, ← c68116, ← c68117] at e_1104_3
  have hr := e_1104_3
  linear_combination hr

theorem publicBatchWrapper86_f18331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 19) = a (.wire 53 31) * a (.virt 10385) := by
  have c68118 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68119 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68120 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_4
  simp only [← c68118, ← c68119, ← c68120] at e_1104_4
  have hr := e_1104_4
  linear_combination hr

theorem publicBatchWrapper86_f18332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 23) = a (.wire 53 31) * a (.virt 10386) := by
  have c68121 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68122 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68123 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_5
  simp only [← c68121, ← c68122, ← c68123] at e_1104_5
  have hr := e_1104_5
  linear_combination hr

theorem publicBatchWrapper86_f18333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 27) = a (.wire 53 31) * a (.virt 10387) := by
  have c68124 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68125 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68126 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_6
  simp only [← c68124, ← c68125, ← c68126] at e_1104_6
  have hr := e_1104_6
  linear_combination hr

theorem publicBatchWrapper86_f18334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 31) = a (.wire 53 31) * a (.virt 10388) := by
  have c68127 := (publicBatchWrapper86_copies2128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68128 := (publicBatchWrapper86_copies2129 a h).1
  have c68129 := (publicBatchWrapper86_copies2129 a h).2.1
  have e_1104_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_7
  simp only [← c68127, ← c68128, ← c68129] at e_1104_7
  have hr := e_1104_7
  linear_combination hr

theorem publicBatchWrapper86_f18335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 35) = a (.wire 53 31) * a (.virt 10389) := by
  have c68130 := (publicBatchWrapper86_copies2129 a h).2.2.1
  have c68131 := (publicBatchWrapper86_copies2129 a h).2.2.2.1
  have c68132 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.1
  have e_1104_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_8
  simp only [← c68130, ← c68131, ← c68132] at e_1104_8
  have hr := e_1104_8
  linear_combination hr

theorem publicBatchWrapper86_f18336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 39) = a (.wire 53 31) * a (.virt 10390) := by
  have c68133 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.1
  have c68134 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.1
  have c68135 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.1
  have e_1104_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_9
  simp only [← c68133, ← c68134, ← c68135] at e_1104_9
  have hr := e_1104_9
  linear_combination hr

theorem publicBatchWrapper86_f18337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 43) = a (.wire 53 31) * a (.virt 10391) := by
  have c68136 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.1
  have c68137 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.1
  have c68138 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1104_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_10
  simp only [← c68136, ← c68137, ← c68138] at e_1104_10
  have hr := e_1104_10
  linear_combination hr

theorem publicBatchWrapper86_f18338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 47) = a (.wire 53 31) * a (.virt 10392) := by
  have c68139 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68140 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68141 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_11
  simp only [← c68139, ← c68140, ← c68141] at e_1104_11
  have hr := e_1104_11
  linear_combination hr

theorem publicBatchWrapper86_f18339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 51) = a (.wire 53 31) * a (.virt 10393) := by
  have c68142 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68143 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68144 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_12
  simp only [← c68142, ← c68143, ← c68144] at e_1104_12
  have hr := e_1104_12
  linear_combination hr

theorem publicBatchWrapper86_f18340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 55) = a (.wire 53 31) * a (.virt 10394) := by
  have c68145 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68146 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68147 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_13
  simp only [← c68145, ← c68146, ← c68147] at e_1104_13
  have hr := e_1104_13
  linear_combination hr

theorem publicBatchWrapper86_f18341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 59) = a (.wire 53 31) * a (.virt 10395) := by
  have c68148 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68149 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68150 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_14
  simp only [← c68148, ← c68149, ← c68150] at e_1104_14
  have hr := e_1104_14
  linear_combination hr

theorem publicBatchWrapper86_f18342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 63) = a (.wire 53 31) * a (.virt 10396) := by
  have c68151 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68152 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68153 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_15
  simp only [← c68151, ← c68152, ← c68153] at e_1104_15
  have hr := e_1104_15
  linear_combination hr

theorem publicBatchWrapper86_f18343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 67) = a (.wire 53 31) * a (.virt 10397) := by
  have c68154 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68155 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68156 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1104_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_16
  simp only [← c68154, ← c68155, ← c68156] at e_1104_16
  have hr := e_1104_16
  linear_combination hr

theorem publicBatchWrapper86_f18344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 71) = a (.wire 53 31) * a (.virt 10398) := by
  have c68157 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68158 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68159 := (publicBatchWrapper86_copies2129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1104_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_17
  simp only [← c68157, ← c68158, ← c68159] at e_1104_17
  have hr := e_1104_17
  linear_combination hr

theorem publicBatchWrapper86_f18345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 75) = a (.wire 53 31) * a (.virt 10399) := by
  have c68160 := (publicBatchWrapper86_copies2130 a h).1
  have c68161 := (publicBatchWrapper86_copies2130 a h).2.1
  have c68162 := (publicBatchWrapper86_copies2130 a h).2.2.1
  have e_1104_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_18
  simp only [← c68160, ← c68161, ← c68162] at e_1104_18
  have hr := e_1104_18
  linear_combination hr

theorem publicBatchWrapper86_f18346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1104 79) = a (.wire 53 31) * a (.virt 10400) := by
  have c68163 := (publicBatchWrapper86_copies2130 a h).2.2.2.1
  have c68164 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.1
  have c68165 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.1
  have e_1104_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1104_19
  simp only [← c68163, ← c68164, ← c68165] at e_1104_19
  have hr := e_1104_19
  linear_combination hr

theorem publicBatchWrapper86_f18347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 3) = a (.wire 53 31) * a (.virt 10401) := by
  have c68166 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.1
  have c68167 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.1
  have c68168 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.1
  have e_1105_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_0
  simp only [← c68166, ← c68167, ← c68168] at e_1105_0
  have hr := e_1105_0
  linear_combination hr

theorem publicBatchWrapper86_f18348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 7) = a (.wire 53 67) * a (.virt 10570) := by
  have c68169 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.1
  have c68170 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68171 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_1
  simp only [← c68169, ← c68170, ← c68171] at e_1105_1
  have hr := e_1105_1
  linear_combination hr

theorem publicBatchWrapper86_f18349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 11) = a (.wire 53 67) * a (.virt 10571) := by
  have c68172 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68173 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68174 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_2
  simp only [← c68172, ← c68173, ← c68174] at e_1105_2
  have hr := e_1105_2
  linear_combination hr

theorem publicBatchWrapper86_f18350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 15) = a (.wire 53 67) * a (.virt 10572) := by
  have c68175 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68176 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68177 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_3
  simp only [← c68175, ← c68176, ← c68177] at e_1105_3
  have hr := e_1105_3
  linear_combination hr

theorem publicBatchWrapper86_f18351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 19) = a (.wire 53 67) * a (.virt 10573) := by
  have c68178 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68179 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68180 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_4
  simp only [← c68178, ← c68179, ← c68180] at e_1105_4
  have hr := e_1105_4
  linear_combination hr

theorem publicBatchWrapper86_f18352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 23) = a (.wire 53 67) * a (.virt 10574) := by
  have c68181 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68182 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68183 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_5
  simp only [← c68181, ← c68182, ← c68183] at e_1105_5
  have hr := e_1105_5
  linear_combination hr

theorem publicBatchWrapper86_f18353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 27) = a (.wire 53 67) * a (.virt 10575) := by
  have c68184 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68185 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68186 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_6
  simp only [← c68184, ← c68185, ← c68186] at e_1105_6
  have hr := e_1105_6
  linear_combination hr

theorem publicBatchWrapper86_f18354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 31) = a (.wire 53 67) * a (.virt 10576) := by
  have c68187 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68188 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68189 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_7
  simp only [← c68187, ← c68188, ← c68189] at e_1105_7
  have hr := e_1105_7
  linear_combination hr

theorem publicBatchWrapper86_f18355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 35) = a (.wire 53 67) * a (.virt 10577) := by
  have c68190 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68191 := (publicBatchWrapper86_copies2130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68192 := (publicBatchWrapper86_copies2131 a h).1
  have e_1105_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_8
  simp only [← c68190, ← c68191, ← c68192] at e_1105_8
  have hr := e_1105_8
  linear_combination hr

theorem publicBatchWrapper86_f18356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 39) = a (.wire 53 67) * a (.virt 10578) := by
  have c68193 := (publicBatchWrapper86_copies2131 a h).2.1
  have c68194 := (publicBatchWrapper86_copies2131 a h).2.2.1
  have c68195 := (publicBatchWrapper86_copies2131 a h).2.2.2.1
  have e_1105_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_9
  simp only [← c68193, ← c68194, ← c68195] at e_1105_9
  have hr := e_1105_9
  linear_combination hr

theorem publicBatchWrapper86_f18357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 43) = a (.wire 53 67) * a (.virt 10579) := by
  have c68196 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.1
  have c68197 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.1
  have c68198 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.1
  have e_1105_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_10
  simp only [← c68196, ← c68197, ← c68198] at e_1105_10
  have hr := e_1105_10
  linear_combination hr

theorem publicBatchWrapper86_f18358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 47) = a (.wire 53 67) * a (.virt 10580) := by
  have c68199 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.1
  have c68200 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.1
  have c68201 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.1
  have e_1105_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_11
  simp only [← c68199, ← c68200, ← c68201] at e_1105_11
  have hr := e_1105_11
  linear_combination hr

theorem publicBatchWrapper86_f18359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 51) = a (.wire 53 67) * a (.virt 10581) := by
  have c68202 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68203 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68204 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_12
  simp only [← c68202, ← c68203, ← c68204] at e_1105_12
  have hr := e_1105_12
  linear_combination hr

theorem publicBatchWrapper86_f18360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 55) = a (.wire 53 67) * a (.virt 10582) := by
  have c68205 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68206 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68207 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_13
  simp only [← c68205, ← c68206, ← c68207] at e_1105_13
  have hr := e_1105_13
  linear_combination hr

theorem publicBatchWrapper86_f18361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 59) = a (.wire 53 67) * a (.virt 10583) := by
  have c68208 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68209 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68210 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_14
  simp only [← c68208, ← c68209, ← c68210] at e_1105_14
  have hr := e_1105_14
  linear_combination hr

theorem publicBatchWrapper86_f18362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 63) = a (.wire 53 67) * a (.virt 10584) := by
  have c68211 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68212 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68213 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_15
  simp only [← c68211, ← c68212, ← c68213] at e_1105_15
  have hr := e_1105_15
  linear_combination hr

theorem publicBatchWrapper86_f18363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 67) = a (.wire 53 67) * a (.virt 10585) := by
  have c68214 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68215 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68216 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_16
  simp only [← c68214, ← c68215, ← c68216] at e_1105_16
  have hr := e_1105_16
  linear_combination hr

theorem publicBatchWrapper86_f18364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 71) = a (.wire 53 67) * a (.virt 10586) := by
  have c68217 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68218 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68219 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_17
  simp only [← c68217, ← c68218, ← c68219] at e_1105_17
  have hr := e_1105_17
  linear_combination hr

theorem publicBatchWrapper86_f18365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 75) = a (.wire 53 67) * a (.virt 10587) := by
  have c68220 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68221 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68222 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1105_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_18
  simp only [← c68220, ← c68221, ← c68222] at e_1105_18
  have hr := e_1105_18
  linear_combination hr

theorem publicBatchWrapper86_f18366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1105 79) = a (.wire 53 67) * a (.virt 10588) := by
  have c68223 := (publicBatchWrapper86_copies2131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68224 := (publicBatchWrapper86_copies2132 a h).1
  have c68225 := (publicBatchWrapper86_copies2132 a h).2.1
  have e_1105_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1105_19
  simp only [← c68223, ← c68224, ← c68225] at e_1105_19
  have hr := e_1105_19
  linear_combination hr

theorem publicBatchWrapper86_f18367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 3) = a (.wire 53 67) * a (.virt 10589) := by
  have c68226 := (publicBatchWrapper86_copies2132 a h).2.2.1
  have c68227 := (publicBatchWrapper86_copies2132 a h).2.2.2.1
  have c68228 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.1
  have e_1106_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_0
  simp only [← c68226, ← c68227, ← c68228] at e_1106_0
  have hr := e_1106_0
  linear_combination hr

theorem publicBatchWrapper86_f18368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 7) = a (.wire 53 67) * a (.virt 10590) := by
  have c68229 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.1
  have c68230 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.1
  have c68231 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.1
  have e_1106_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_1
  simp only [← c68229, ← c68230, ← c68231] at e_1106_1
  have hr := e_1106_1
  linear_combination hr

theorem publicBatchWrapper86_f18369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 11) = a (.wire 53 67) * a (.virt 10591) := by
  have c68232 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.1
  have c68233 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.1
  have c68234 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1106_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_2
  simp only [← c68232, ← c68233, ← c68234] at e_1106_2
  have hr := e_1106_2
  linear_combination hr

theorem publicBatchWrapper86_f18370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 15) = a (.wire 53 67) * a (.virt 10592) := by
  have c68235 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68236 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68237 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_3
  simp only [← c68235, ← c68236, ← c68237] at e_1106_3
  have hr := e_1106_3
  linear_combination hr

theorem publicBatchWrapper86_f18371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 19) = a (.wire 53 67) * a (.virt 10593) := by
  have c68238 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68239 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68240 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_4
  simp only [← c68238, ← c68239, ← c68240] at e_1106_4
  have hr := e_1106_4
  linear_combination hr

theorem publicBatchWrapper86_f18372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 23) = a (.wire 53 67) * a (.virt 10594) := by
  have c68241 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68242 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68243 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_5
  simp only [← c68241, ← c68242, ← c68243] at e_1106_5
  have hr := e_1106_5
  linear_combination hr

theorem publicBatchWrapper86_f18373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 27) = a (.wire 53 67) * a (.virt 10595) := by
  have c68244 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68245 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68246 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_6
  simp only [← c68244, ← c68245, ← c68246] at e_1106_6
  have hr := e_1106_6
  linear_combination hr

theorem publicBatchWrapper86_f18374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 31) = a (.wire 53 67) * a (.virt 10596) := by
  have c68247 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68248 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68249 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_7
  simp only [← c68247, ← c68248, ← c68249] at e_1106_7
  have hr := e_1106_7
  linear_combination hr

theorem publicBatchWrapper86_f18375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 35) = a (.wire 53 67) * a (.virt 10597) := by
  have c68250 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68251 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68252 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_8
  simp only [← c68250, ← c68251, ← c68252] at e_1106_8
  have hr := e_1106_8
  linear_combination hr

theorem publicBatchWrapper86_f18376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 39) = a (.wire 53 67) * a (.virt 10598) := by
  have c68253 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68254 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68255 := (publicBatchWrapper86_copies2132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1106_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_9
  simp only [← c68253, ← c68254, ← c68255] at e_1106_9
  have hr := e_1106_9
  linear_combination hr

theorem publicBatchWrapper86_f18377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 43) = a (.wire 53 67) * a (.virt 10599) := by
  have c68256 := (publicBatchWrapper86_copies2133 a h).1
  have c68257 := (publicBatchWrapper86_copies2133 a h).2.1
  have c68258 := (publicBatchWrapper86_copies2133 a h).2.2.1
  have e_1106_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_10
  simp only [← c68256, ← c68257, ← c68258] at e_1106_10
  have hr := e_1106_10
  linear_combination hr

theorem publicBatchWrapper86_f18378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 47) = a (.wire 53 67) * a (.virt 10600) := by
  have c68259 := (publicBatchWrapper86_copies2133 a h).2.2.2.1
  have c68260 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.1
  have c68261 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.1
  have e_1106_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_11
  simp only [← c68259, ← c68260, ← c68261] at e_1106_11
  have hr := e_1106_11
  linear_combination hr

theorem publicBatchWrapper86_f18379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 51) = a (.wire 53 67) * a (.virt 10601) := by
  have c68262 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.1
  have c68263 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.1
  have c68264 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.1
  have e_1106_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_12
  simp only [← c68262, ← c68263, ← c68264] at e_1106_12
  have hr := e_1106_12
  linear_combination hr

theorem publicBatchWrapper86_f18380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 55) = a (.wire 56 23) * a (.virt 10770) := by
  have c68265 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.1
  have c68266 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68267 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_13
  simp only [← c68265, ← c68266, ← c68267] at e_1106_13
  have hr := e_1106_13
  linear_combination hr

theorem publicBatchWrapper86_f18381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 59) = a (.wire 56 23) * a (.virt 10771) := by
  have c68268 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68269 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68270 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_14
  simp only [← c68268, ← c68269, ← c68270] at e_1106_14
  have hr := e_1106_14
  linear_combination hr

theorem publicBatchWrapper86_f18382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 63) = a (.wire 56 23) * a (.virt 10772) := by
  have c68271 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68272 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68273 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_15
  simp only [← c68271, ← c68272, ← c68273] at e_1106_15
  have hr := e_1106_15
  linear_combination hr

theorem publicBatchWrapper86_f18383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 67) = a (.wire 56 23) * a (.virt 10773) := by
  have c68274 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68275 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68276 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_16
  simp only [← c68274, ← c68275, ← c68276] at e_1106_16
  have hr := e_1106_16
  linear_combination hr

theorem publicBatchWrapper86_f18384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 71) = a (.wire 56 23) * a (.virt 10774) := by
  have c68277 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68278 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68279 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_17
  simp only [← c68277, ← c68278, ← c68279] at e_1106_17
  have hr := e_1106_17
  linear_combination hr

theorem publicBatchWrapper86_f18385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 75) = a (.wire 56 23) * a (.virt 10775) := by
  have c68280 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68281 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68282 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_18
  simp only [← c68280, ← c68281, ← c68282] at e_1106_18
  have hr := e_1106_18
  linear_combination hr

theorem publicBatchWrapper86_f18386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1106 79) = a (.wire 56 23) * a (.virt 10776) := by
  have c68283 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68284 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68285 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1106_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1106_19
  simp only [← c68283, ← c68284, ← c68285] at e_1106_19
  have hr := e_1106_19
  linear_combination hr

theorem publicBatchWrapper86_f18387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 3) = a (.wire 56 23) * a (.virt 10777) := by
  have c68286 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68287 := (publicBatchWrapper86_copies2133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68288 := (publicBatchWrapper86_copies2134 a h).1
  have e_1107_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_0
  simp only [← c68286, ← c68287, ← c68288] at e_1107_0
  have hr := e_1107_0
  linear_combination hr

theorem publicBatchWrapper86_f18388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 7) = a (.wire 56 23) * a (.virt 10778) := by
  have c68289 := (publicBatchWrapper86_copies2134 a h).2.1
  have c68290 := (publicBatchWrapper86_copies2134 a h).2.2.1
  have c68291 := (publicBatchWrapper86_copies2134 a h).2.2.2.1
  have e_1107_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_1
  simp only [← c68289, ← c68290, ← c68291] at e_1107_1
  have hr := e_1107_1
  linear_combination hr

theorem publicBatchWrapper86_f18389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 11) = a (.wire 56 23) * a (.virt 10779) := by
  have c68292 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.1
  have c68293 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.1
  have c68294 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.1
  have e_1107_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_2
  simp only [← c68292, ← c68293, ← c68294] at e_1107_2
  have hr := e_1107_2
  linear_combination hr

theorem publicBatchWrapper86_f18390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 15) = a (.wire 56 23) * a (.virt 10780) := by
  have c68295 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.1
  have c68296 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.1
  have c68297 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.1
  have e_1107_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_3
  simp only [← c68295, ← c68296, ← c68297] at e_1107_3
  have hr := e_1107_3
  linear_combination hr

theorem publicBatchWrapper86_f18391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 19) = a (.wire 56 23) * a (.virt 10781) := by
  have c68298 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68299 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68300 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_4
  simp only [← c68298, ← c68299, ← c68300] at e_1107_4
  have hr := e_1107_4
  linear_combination hr

theorem publicBatchWrapper86_f18392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 23) = a (.wire 56 23) * a (.virt 10782) := by
  have c68301 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68302 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68303 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_5
  simp only [← c68301, ← c68302, ← c68303] at e_1107_5
  have hr := e_1107_5
  linear_combination hr

theorem publicBatchWrapper86_f18393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 27) = a (.wire 56 23) * a (.virt 10783) := by
  have c68304 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68305 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68306 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_6
  simp only [← c68304, ← c68305, ← c68306] at e_1107_6
  have hr := e_1107_6
  linear_combination hr

theorem publicBatchWrapper86_f18394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 31) = a (.wire 56 23) * a (.virt 10784) := by
  have c68307 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68308 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68309 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_7
  simp only [← c68307, ← c68308, ← c68309] at e_1107_7
  have hr := e_1107_7
  linear_combination hr

theorem publicBatchWrapper86_f18395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 35) = a (.wire 56 23) * a (.virt 10785) := by
  have c68310 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68311 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68312 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_8
  simp only [← c68310, ← c68311, ← c68312] at e_1107_8
  have hr := e_1107_8
  linear_combination hr

theorem publicBatchWrapper86_f18396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 39) = a (.wire 56 23) * a (.virt 10786) := by
  have c68313 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68314 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68315 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_9
  simp only [← c68313, ← c68314, ← c68315] at e_1107_9
  have hr := e_1107_9
  linear_combination hr

theorem publicBatchWrapper86_f18397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 43) = a (.wire 56 23) * a (.virt 10787) := by
  have c68316 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68317 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68318 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_10
  simp only [← c68316, ← c68317, ← c68318] at e_1107_10
  have hr := e_1107_10
  linear_combination hr

theorem publicBatchWrapper86_f18398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 47) = a (.wire 56 23) * a (.virt 10788) := by
  have c68319 := (publicBatchWrapper86_copies2134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68320 := (publicBatchWrapper86_copies2135 a h).1
  have c68321 := (publicBatchWrapper86_copies2135 a h).2.1
  have e_1107_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_11
  simp only [← c68319, ← c68320, ← c68321] at e_1107_11
  have hr := e_1107_11
  linear_combination hr

theorem publicBatchWrapper86_f18399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 51) = a (.wire 56 23) * a (.virt 10789) := by
  have c68322 := (publicBatchWrapper86_copies2135 a h).2.2.1
  have c68323 := (publicBatchWrapper86_copies2135 a h).2.2.2.1
  have c68324 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.1
  have e_1107_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_12
  simp only [← c68322, ← c68323, ← c68324] at e_1107_12
  have hr := e_1107_12
  linear_combination hr

theorem publicBatchWrapper86_f18400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 55) = a (.wire 56 23) * a (.virt 10790) := by
  have c68325 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.1
  have c68326 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.1
  have c68327 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.1
  have e_1107_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_13
  simp only [← c68325, ← c68326, ← c68327] at e_1107_13
  have hr := e_1107_13
  linear_combination hr

theorem publicBatchWrapper86_f18401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 59) = a (.wire 56 23) * a (.virt 10791) := by
  have c68328 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.1
  have c68329 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.1
  have c68330 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1107_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_14
  simp only [← c68328, ← c68329, ← c68330] at e_1107_14
  have hr := e_1107_14
  linear_combination hr

theorem publicBatchWrapper86_f18402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 63) = a (.wire 56 23) * a (.virt 10792) := by
  have c68331 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68332 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68333 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_15
  simp only [← c68331, ← c68332, ← c68333] at e_1107_15
  have hr := e_1107_15
  linear_combination hr

theorem publicBatchWrapper86_f18403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 67) = a (.wire 56 23) * a (.virt 10793) := by
  have c68334 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68335 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68336 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_16
  simp only [← c68334, ← c68335, ← c68336] at e_1107_16
  have hr := e_1107_16
  linear_combination hr

theorem publicBatchWrapper86_f18404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 71) = a (.wire 56 23) * a (.virt 10794) := by
  have c68337 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68338 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68339 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_17
  simp only [← c68337, ← c68338, ← c68339] at e_1107_17
  have hr := e_1107_17
  linear_combination hr

theorem publicBatchWrapper86_f18405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 75) = a (.wire 56 23) * a (.virt 10795) := by
  have c68340 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68341 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68342 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_18
  simp only [← c68340, ← c68341, ← c68342] at e_1107_18
  have hr := e_1107_18
  linear_combination hr

theorem publicBatchWrapper86_f18406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1107 79) = a (.wire 56 23) * a (.virt 10796) := by
  have c68343 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68344 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68345 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1107_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1107_19
  simp only [← c68343, ← c68344, ← c68345] at e_1107_19
  have hr := e_1107_19
  linear_combination hr

theorem publicBatchWrapper86_f18407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 3) = a (.wire 56 23) * a (.virt 10797) := by
  have c68346 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68347 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68348 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_0
  simp only [← c68346, ← c68347, ← c68348] at e_1108_0
  have hr := e_1108_0
  linear_combination hr

theorem publicBatchWrapper86_f18408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 7) = a (.wire 56 23) * a (.virt 10798) := by
  have c68349 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68350 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68351 := (publicBatchWrapper86_copies2135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1108_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_1
  simp only [← c68349, ← c68350, ← c68351] at e_1108_1
  have hr := e_1108_1
  linear_combination hr

theorem publicBatchWrapper86_f18409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 11) = a (.wire 56 23) * a (.virt 10799) := by
  have c68352 := (publicBatchWrapper86_copies2136 a h).1
  have c68353 := (publicBatchWrapper86_copies2136 a h).2.1
  have c68354 := (publicBatchWrapper86_copies2136 a h).2.2.1
  have e_1108_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_2
  simp only [← c68352, ← c68353, ← c68354] at e_1108_2
  have hr := e_1108_2
  linear_combination hr

theorem publicBatchWrapper86_f18410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 15) = a (.wire 56 23) * a (.virt 10800) := by
  have c68355 := (publicBatchWrapper86_copies2136 a h).2.2.2.1
  have c68356 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.1
  have c68357 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.1
  have e_1108_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_3
  simp only [← c68355, ← c68356, ← c68357] at e_1108_3
  have hr := e_1108_3
  linear_combination hr

theorem publicBatchWrapper86_f18411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 19) = a (.wire 56 23) * a (.virt 10801) := by
  have c68358 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.1
  have c68359 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.1
  have c68360 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.1
  have e_1108_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_4
  simp only [← c68358, ← c68359, ← c68360] at e_1108_4
  have hr := e_1108_4
  linear_combination hr

theorem publicBatchWrapper86_f18412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 23) = a (.wire 56 59) * a (.virt 10970) := by
  have c68361 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.1
  have c68362 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68363 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_5
  simp only [← c68361, ← c68362, ← c68363] at e_1108_5
  have hr := e_1108_5
  linear_combination hr

theorem publicBatchWrapper86_f18413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 27) = a (.wire 56 59) * a (.virt 10971) := by
  have c68364 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68365 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68366 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_6
  simp only [← c68364, ← c68365, ← c68366] at e_1108_6
  have hr := e_1108_6
  linear_combination hr

theorem publicBatchWrapper86_f18414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 31) = a (.wire 56 59) * a (.virt 10972) := by
  have c68367 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68368 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68369 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_7
  simp only [← c68367, ← c68368, ← c68369] at e_1108_7
  have hr := e_1108_7
  linear_combination hr

theorem publicBatchWrapper86_f18415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 35) = a (.wire 56 59) * a (.virt 10973) := by
  have c68370 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68371 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68372 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_8
  simp only [← c68370, ← c68371, ← c68372] at e_1108_8
  have hr := e_1108_8
  linear_combination hr

theorem publicBatchWrapper86_f18416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 39) = a (.wire 56 59) * a (.virt 10974) := by
  have c68373 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68374 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68375 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_9
  simp only [← c68373, ← c68374, ← c68375] at e_1108_9
  have hr := e_1108_9
  linear_combination hr

theorem publicBatchWrapper86_f18417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 43) = a (.wire 56 59) * a (.virt 10975) := by
  have c68376 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68377 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68378 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_10
  simp only [← c68376, ← c68377, ← c68378] at e_1108_10
  have hr := e_1108_10
  linear_combination hr

theorem publicBatchWrapper86_f18418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 47) = a (.wire 56 59) * a (.virt 10976) := by
  have c68379 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68380 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68381 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_11
  simp only [← c68379, ← c68380, ← c68381] at e_1108_11
  have hr := e_1108_11
  linear_combination hr

theorem publicBatchWrapper86_f18419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 51) = a (.wire 56 59) * a (.virt 10977) := by
  have c68382 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68383 := (publicBatchWrapper86_copies2136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68384 := (publicBatchWrapper86_copies2137 a h).1
  have e_1108_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_12
  simp only [← c68382, ← c68383, ← c68384] at e_1108_12
  have hr := e_1108_12
  linear_combination hr

theorem publicBatchWrapper86_f18420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 55) = a (.wire 56 59) * a (.virt 10978) := by
  have c68385 := (publicBatchWrapper86_copies2137 a h).2.1
  have c68386 := (publicBatchWrapper86_copies2137 a h).2.2.1
  have c68387 := (publicBatchWrapper86_copies2137 a h).2.2.2.1
  have e_1108_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_13
  simp only [← c68385, ← c68386, ← c68387] at e_1108_13
  have hr := e_1108_13
  linear_combination hr

theorem publicBatchWrapper86_f18421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 59) = a (.wire 56 59) * a (.virt 10979) := by
  have c68388 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.1
  have c68389 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.1
  have c68390 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.1
  have e_1108_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_14
  simp only [← c68388, ← c68389, ← c68390] at e_1108_14
  have hr := e_1108_14
  linear_combination hr

theorem publicBatchWrapper86_f18422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 63) = a (.wire 56 59) * a (.virt 10980) := by
  have c68391 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.1
  have c68392 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.1
  have c68393 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.1
  have e_1108_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_15
  simp only [← c68391, ← c68392, ← c68393] at e_1108_15
  have hr := e_1108_15
  linear_combination hr

theorem publicBatchWrapper86_f18423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 67) = a (.wire 56 59) * a (.virt 10981) := by
  have c68394 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68395 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68396 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_16
  simp only [← c68394, ← c68395, ← c68396] at e_1108_16
  have hr := e_1108_16
  linear_combination hr

theorem publicBatchWrapper86_f18424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 71) = a (.wire 56 59) * a (.virt 10982) := by
  have c68397 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68398 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68399 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_17
  simp only [← c68397, ← c68398, ← c68399] at e_1108_17
  have hr := e_1108_17
  linear_combination hr

theorem publicBatchWrapper86_f18425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 75) = a (.wire 56 59) * a (.virt 10983) := by
  have c68400 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68401 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68402 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_18
  simp only [← c68400, ← c68401, ← c68402] at e_1108_18
  have hr := e_1108_18
  linear_combination hr

theorem publicBatchWrapper86_f18426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1108 79) = a (.wire 56 59) * a (.virt 10984) := by
  have c68403 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68404 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68405 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1108_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1108_19
  simp only [← c68403, ← c68404, ← c68405] at e_1108_19
  have hr := e_1108_19
  linear_combination hr

theorem publicBatchWrapper86_f18427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 3) = a (.wire 56 59) * a (.virt 10985) := by
  have c68406 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68407 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68408 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_0
  simp only [← c68406, ← c68407, ← c68408] at e_1109_0
  have hr := e_1109_0
  linear_combination hr

theorem publicBatchWrapper86_f18428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 7) = a (.wire 56 59) * a (.virt 10986) := by
  have c68409 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68410 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68411 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_1
  simp only [← c68409, ← c68410, ← c68411] at e_1109_1
  have hr := e_1109_1
  linear_combination hr

theorem publicBatchWrapper86_f18429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 11) = a (.wire 56 59) * a (.virt 10987) := by
  have c68412 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68413 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68414 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_2
  simp only [← c68412, ← c68413, ← c68414] at e_1109_2
  have hr := e_1109_2
  linear_combination hr

theorem publicBatchWrapper86_f18430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 15) = a (.wire 56 59) * a (.virt 10988) := by
  have c68415 := (publicBatchWrapper86_copies2137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68416 := (publicBatchWrapper86_copies2138 a h).1
  have c68417 := (publicBatchWrapper86_copies2138 a h).2.1
  have e_1109_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_3
  simp only [← c68415, ← c68416, ← c68417] at e_1109_3
  have hr := e_1109_3
  linear_combination hr

theorem publicBatchWrapper86_f18431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 19) = a (.wire 56 59) * a (.virt 10989) := by
  have c68418 := (publicBatchWrapper86_copies2138 a h).2.2.1
  have c68419 := (publicBatchWrapper86_copies2138 a h).2.2.2.1
  have c68420 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.1
  have e_1109_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_4
  simp only [← c68418, ← c68419, ← c68420] at e_1109_4
  have hr := e_1109_4
  linear_combination hr

theorem publicBatchWrapper86_f18432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 23) = a (.wire 56 59) * a (.virt 10990) := by
  have c68421 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.1
  have c68422 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.1
  have c68423 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.1
  have e_1109_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_5
  simp only [← c68421, ← c68422, ← c68423] at e_1109_5
  have hr := e_1109_5
  linear_combination hr

theorem publicBatchWrapper86_f18433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 27) = a (.wire 56 59) * a (.virt 10991) := by
  have c68424 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.1
  have c68425 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.1
  have c68426 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1109_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_6
  simp only [← c68424, ← c68425, ← c68426] at e_1109_6
  have hr := e_1109_6
  linear_combination hr

theorem publicBatchWrapper86_f18434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 31) = a (.wire 56 59) * a (.virt 10992) := by
  have c68427 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68428 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68429 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_7
  simp only [← c68427, ← c68428, ← c68429] at e_1109_7
  have hr := e_1109_7
  linear_combination hr

theorem publicBatchWrapper86_f18435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 35) = a (.wire 56 59) * a (.virt 10993) := by
  have c68430 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68431 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68432 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_8
  simp only [← c68430, ← c68431, ← c68432] at e_1109_8
  have hr := e_1109_8
  linear_combination hr

theorem publicBatchWrapper86_f18436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 39) = a (.wire 56 59) * a (.virt 10994) := by
  have c68433 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68434 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68435 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_9
  simp only [← c68433, ← c68434, ← c68435] at e_1109_9
  have hr := e_1109_9
  linear_combination hr

theorem publicBatchWrapper86_f18437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 43) = a (.wire 56 59) * a (.virt 10995) := by
  have c68436 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68437 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68438 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_10
  simp only [← c68436, ← c68437, ← c68438] at e_1109_10
  have hr := e_1109_10
  linear_combination hr

theorem publicBatchWrapper86_f18438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 47) = a (.wire 56 59) * a (.virt 10996) := by
  have c68439 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68440 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68441 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_11
  simp only [← c68439, ← c68440, ← c68441] at e_1109_11
  have hr := e_1109_11
  linear_combination hr

theorem publicBatchWrapper86_f18439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 51) = a (.wire 56 59) * a (.virt 10997) := by
  have c68442 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68443 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68444 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_12
  simp only [← c68442, ← c68443, ← c68444] at e_1109_12
  have hr := e_1109_12
  linear_combination hr

theorem publicBatchWrapper86_f18440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 55) = a (.wire 56 59) * a (.virt 10998) := by
  have c68445 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68446 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68447 := (publicBatchWrapper86_copies2138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1109_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_13
  simp only [← c68445, ← c68446, ← c68447] at e_1109_13
  have hr := e_1109_13
  linear_combination hr

theorem publicBatchWrapper86_f18441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 59) = a (.wire 56 59) * a (.virt 10999) := by
  have c68448 := (publicBatchWrapper86_copies2139 a h).1
  have c68449 := (publicBatchWrapper86_copies2139 a h).2.1
  have c68450 := (publicBatchWrapper86_copies2139 a h).2.2.1
  have e_1109_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_14
  simp only [← c68448, ← c68449, ← c68450] at e_1109_14
  have hr := e_1109_14
  linear_combination hr

theorem publicBatchWrapper86_f18442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 63) = a (.wire 56 59) * a (.virt 11000) := by
  have c68451 := (publicBatchWrapper86_copies2139 a h).2.2.2.1
  have c68452 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.1
  have c68453 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.1
  have e_1109_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_15
  simp only [← c68451, ← c68452, ← c68453] at e_1109_15
  have hr := e_1109_15
  linear_combination hr

theorem publicBatchWrapper86_f18443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 67) = a (.wire 56 59) * a (.virt 11001) := by
  have c68454 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.1
  have c68455 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.1
  have c68456 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.1
  have e_1109_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_16
  simp only [← c68454, ← c68455, ← c68456] at e_1109_16
  have hr := e_1109_16
  linear_combination hr

theorem publicBatchWrapper86_f18444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 71) = a (.wire 58 15) * a (.virt 11170) := by
  have c68457 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.1
  have c68458 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68459 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_17
  simp only [← c68457, ← c68458, ← c68459] at e_1109_17
  have hr := e_1109_17
  linear_combination hr

theorem publicBatchWrapper86_f18445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 75) = a (.wire 58 15) * a (.virt 11171) := by
  have c68460 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68461 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68462 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_18
  simp only [← c68460, ← c68461, ← c68462] at e_1109_18
  have hr := e_1109_18
  linear_combination hr

theorem publicBatchWrapper86_f18446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1109 79) = a (.wire 58 15) * a (.virt 11172) := by
  have c68463 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68464 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68465 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1109_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1109_19
  simp only [← c68463, ← c68464, ← c68465] at e_1109_19
  have hr := e_1109_19
  linear_combination hr

theorem publicBatchWrapper86_f18447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 3) = a (.wire 58 15) * a (.virt 11173) := by
  have c68466 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68467 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68468 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_0
  simp only [← c68466, ← c68467, ← c68468] at e_1110_0
  have hr := e_1110_0
  linear_combination hr

theorem publicBatchWrapper86_f18448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 7) = a (.wire 58 15) * a (.virt 11174) := by
  have c68469 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68470 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68471 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_1
  simp only [← c68469, ← c68470, ← c68471] at e_1110_1
  have hr := e_1110_1
  linear_combination hr

theorem publicBatchWrapper86_f18449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 11) = a (.wire 58 15) * a (.virt 11175) := by
  have c68472 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68473 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68474 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_2
  simp only [← c68472, ← c68473, ← c68474] at e_1110_2
  have hr := e_1110_2
  linear_combination hr

theorem publicBatchWrapper86_f18450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 15) = a (.wire 58 15) * a (.virt 11176) := by
  have c68475 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68476 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68477 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_3
  simp only [← c68475, ← c68476, ← c68477] at e_1110_3
  have hr := e_1110_3
  linear_combination hr

theorem publicBatchWrapper86_f18451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 19) = a (.wire 58 15) * a (.virt 11177) := by
  have c68478 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68479 := (publicBatchWrapper86_copies2139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68480 := (publicBatchWrapper86_copies2140 a h).1
  have e_1110_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_4
  simp only [← c68478, ← c68479, ← c68480] at e_1110_4
  have hr := e_1110_4
  linear_combination hr

theorem publicBatchWrapper86_f18452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 23) = a (.wire 58 15) * a (.virt 11178) := by
  have c68481 := (publicBatchWrapper86_copies2140 a h).2.1
  have c68482 := (publicBatchWrapper86_copies2140 a h).2.2.1
  have c68483 := (publicBatchWrapper86_copies2140 a h).2.2.2.1
  have e_1110_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_5
  simp only [← c68481, ← c68482, ← c68483] at e_1110_5
  have hr := e_1110_5
  linear_combination hr

theorem publicBatchWrapper86_f18453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 27) = a (.wire 58 15) * a (.virt 11179) := by
  have c68484 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.1
  have c68485 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.1
  have c68486 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.1
  have e_1110_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_6
  simp only [← c68484, ← c68485, ← c68486] at e_1110_6
  have hr := e_1110_6
  linear_combination hr

theorem publicBatchWrapper86_f18454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 31) = a (.wire 58 15) * a (.virt 11180) := by
  have c68487 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.1
  have c68488 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.1
  have c68489 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.1
  have e_1110_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_7
  simp only [← c68487, ← c68488, ← c68489] at e_1110_7
  have hr := e_1110_7
  linear_combination hr

theorem publicBatchWrapper86_f18455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 35) = a (.wire 58 15) * a (.virt 11181) := by
  have c68490 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68491 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68492 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_8
  simp only [← c68490, ← c68491, ← c68492] at e_1110_8
  have hr := e_1110_8
  linear_combination hr

theorem publicBatchWrapper86_f18456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 39) = a (.wire 58 15) * a (.virt 11182) := by
  have c68493 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68494 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68495 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_9
  simp only [← c68493, ← c68494, ← c68495] at e_1110_9
  have hr := e_1110_9
  linear_combination hr

theorem publicBatchWrapper86_f18457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 43) = a (.wire 58 15) * a (.virt 11183) := by
  have c68496 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68497 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68498 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_10
  simp only [← c68496, ← c68497, ← c68498] at e_1110_10
  have hr := e_1110_10
  linear_combination hr

theorem publicBatchWrapper86_f18458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 47) = a (.wire 58 15) * a (.virt 11184) := by
  have c68499 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68500 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68501 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_11
  simp only [← c68499, ← c68500, ← c68501] at e_1110_11
  have hr := e_1110_11
  linear_combination hr

theorem publicBatchWrapper86_f18459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 51) = a (.wire 58 15) * a (.virt 11185) := by
  have c68502 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68503 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68504 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_12
  simp only [← c68502, ← c68503, ← c68504] at e_1110_12
  have hr := e_1110_12
  linear_combination hr

theorem publicBatchWrapper86_f18460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 55) = a (.wire 58 15) * a (.virt 11186) := by
  have c68505 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68506 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68507 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_13
  simp only [← c68505, ← c68506, ← c68507] at e_1110_13
  have hr := e_1110_13
  linear_combination hr

theorem publicBatchWrapper86_f18461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 59) = a (.wire 58 15) * a (.virt 11187) := by
  have c68508 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68509 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68510 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_14
  simp only [← c68508, ← c68509, ← c68510] at e_1110_14
  have hr := e_1110_14
  linear_combination hr

theorem publicBatchWrapper86_f18462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 63) = a (.wire 58 15) * a (.virt 11188) := by
  have c68511 := (publicBatchWrapper86_copies2140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68512 := (publicBatchWrapper86_copies2141 a h).1
  have c68513 := (publicBatchWrapper86_copies2141 a h).2.1
  have e_1110_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_15
  simp only [← c68511, ← c68512, ← c68513] at e_1110_15
  have hr := e_1110_15
  linear_combination hr

theorem publicBatchWrapper86_f18463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 67) = a (.wire 58 15) * a (.virt 11189) := by
  have c68514 := (publicBatchWrapper86_copies2141 a h).2.2.1
  have c68515 := (publicBatchWrapper86_copies2141 a h).2.2.2.1
  have c68516 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.1
  have e_1110_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_16
  simp only [← c68514, ← c68515, ← c68516] at e_1110_16
  have hr := e_1110_16
  linear_combination hr

theorem publicBatchWrapper86_f18464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 71) = a (.wire 58 15) * a (.virt 11190) := by
  have c68517 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.1
  have c68518 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.1
  have c68519 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.1
  have e_1110_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_17
  simp only [← c68517, ← c68518, ← c68519] at e_1110_17
  have hr := e_1110_17
  linear_combination hr

theorem publicBatchWrapper86_f18465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 75) = a (.wire 58 15) * a (.virt 11191) := by
  have c68520 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.1
  have c68521 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.1
  have c68522 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1110_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_18
  simp only [← c68520, ← c68521, ← c68522] at e_1110_18
  have hr := e_1110_18
  linear_combination hr

theorem publicBatchWrapper86_f18466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1110 79) = a (.wire 58 15) * a (.virt 11192) := by
  have c68523 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68524 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68525 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1110_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1110_19
  simp only [← c68523, ← c68524, ← c68525] at e_1110_19
  have hr := e_1110_19
  linear_combination hr

theorem publicBatchWrapper86_f18467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 3) = a (.wire 58 15) * a (.virt 11193) := by
  have c68526 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68527 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68528 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_0
  simp only [← c68526, ← c68527, ← c68528] at e_1111_0
  have hr := e_1111_0
  linear_combination hr

theorem publicBatchWrapper86_f18468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 7) = a (.wire 58 15) * a (.virt 11194) := by
  have c68529 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68530 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68531 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_1
  simp only [← c68529, ← c68530, ← c68531] at e_1111_1
  have hr := e_1111_1
  linear_combination hr

theorem publicBatchWrapper86_f18469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 11) = a (.wire 58 15) * a (.virt 11195) := by
  have c68532 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68533 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68534 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_2
  simp only [← c68532, ← c68533, ← c68534] at e_1111_2
  have hr := e_1111_2
  linear_combination hr

theorem publicBatchWrapper86_f18470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 15) = a (.wire 58 15) * a (.virt 11196) := by
  have c68535 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68536 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68537 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_3
  simp only [← c68535, ← c68536, ← c68537] at e_1111_3
  have hr := e_1111_3
  linear_combination hr

theorem publicBatchWrapper86_f18471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 19) = a (.wire 58 15) * a (.virt 11197) := by
  have c68538 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68539 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68540 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_4
  simp only [← c68538, ← c68539, ← c68540] at e_1111_4
  have hr := e_1111_4
  linear_combination hr

theorem publicBatchWrapper86_f18472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 23) = a (.wire 58 15) * a (.virt 11198) := by
  have c68541 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68542 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68543 := (publicBatchWrapper86_copies2141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1111_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_5
  simp only [← c68541, ← c68542, ← c68543] at e_1111_5
  have hr := e_1111_5
  linear_combination hr

theorem publicBatchWrapper86_f18473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 27) = a (.wire 58 15) * a (.virt 11199) := by
  have c68544 := (publicBatchWrapper86_copies2142 a h).1
  have c68545 := (publicBatchWrapper86_copies2142 a h).2.1
  have c68546 := (publicBatchWrapper86_copies2142 a h).2.2.1
  have e_1111_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_6
  simp only [← c68544, ← c68545, ← c68546] at e_1111_6
  have hr := e_1111_6
  linear_combination hr

theorem publicBatchWrapper86_f18474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 31) = a (.wire 58 15) * a (.virt 11200) := by
  have c68547 := (publicBatchWrapper86_copies2142 a h).2.2.2.1
  have c68548 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.1
  have c68549 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.1
  have e_1111_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_7
  simp only [← c68547, ← c68548, ← c68549] at e_1111_7
  have hr := e_1111_7
  linear_combination hr

theorem publicBatchWrapper86_f18475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 35) = a (.wire 58 15) * a (.virt 11201) := by
  have c68550 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.1
  have c68551 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.1
  have c68552 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.1
  have e_1111_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_8
  simp only [← c68550, ← c68551, ← c68552] at e_1111_8
  have hr := e_1111_8
  linear_combination hr

theorem publicBatchWrapper86_f18476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 39) = a (.wire 58 51) * a (.virt 11370) := by
  have c68553 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.1
  have c68554 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68555 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_9
  simp only [← c68553, ← c68554, ← c68555] at e_1111_9
  have hr := e_1111_9
  linear_combination hr

theorem publicBatchWrapper86_f18477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 43) = a (.wire 58 51) * a (.virt 11371) := by
  have c68556 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68557 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68558 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_10
  simp only [← c68556, ← c68557, ← c68558] at e_1111_10
  have hr := e_1111_10
  linear_combination hr

theorem publicBatchWrapper86_f18478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 47) = a (.wire 58 51) * a (.virt 11372) := by
  have c68559 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68560 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68561 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_11
  simp only [← c68559, ← c68560, ← c68561] at e_1111_11
  have hr := e_1111_11
  linear_combination hr

theorem publicBatchWrapper86_f18479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 51) = a (.wire 58 51) * a (.virt 11373) := by
  have c68562 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68563 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68564 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_12
  simp only [← c68562, ← c68563, ← c68564] at e_1111_12
  have hr := e_1111_12
  linear_combination hr

theorem publicBatchWrapper86_f18480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 55) = a (.wire 58 51) * a (.virt 11374) := by
  have c68565 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68566 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68567 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_13
  simp only [← c68565, ← c68566, ← c68567] at e_1111_13
  have hr := e_1111_13
  linear_combination hr

theorem publicBatchWrapper86_f18481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 59) = a (.wire 58 51) * a (.virt 11375) := by
  have c68568 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68569 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68570 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_14
  simp only [← c68568, ← c68569, ← c68570] at e_1111_14
  have hr := e_1111_14
  linear_combination hr

theorem publicBatchWrapper86_f18482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 63) = a (.wire 58 51) * a (.virt 11376) := by
  have c68571 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68572 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68573 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1111_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_15
  simp only [← c68571, ← c68572, ← c68573] at e_1111_15
  have hr := e_1111_15
  linear_combination hr

theorem publicBatchWrapper86_f18483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 67) = a (.wire 58 51) * a (.virt 11377) := by
  have c68574 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68575 := (publicBatchWrapper86_copies2142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68576 := (publicBatchWrapper86_copies2143 a h).1
  have e_1111_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_16
  simp only [← c68574, ← c68575, ← c68576] at e_1111_16
  have hr := e_1111_16
  linear_combination hr

theorem publicBatchWrapper86_f18484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 71) = a (.wire 58 51) * a (.virt 11378) := by
  have c68577 := (publicBatchWrapper86_copies2143 a h).2.1
  have c68578 := (publicBatchWrapper86_copies2143 a h).2.2.1
  have c68579 := (publicBatchWrapper86_copies2143 a h).2.2.2.1
  have e_1111_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_17
  simp only [← c68577, ← c68578, ← c68579] at e_1111_17
  have hr := e_1111_17
  linear_combination hr

theorem publicBatchWrapper86_f18485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 75) = a (.wire 58 51) * a (.virt 11379) := by
  have c68580 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.1
  have c68581 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.1
  have c68582 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.1
  have e_1111_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_18
  simp only [← c68580, ← c68581, ← c68582] at e_1111_18
  have hr := e_1111_18
  linear_combination hr

theorem publicBatchWrapper86_f18486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1111 79) = a (.wire 58 51) * a (.virt 11380) := by
  have c68583 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.1
  have c68584 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.1
  have c68585 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.1
  have e_1111_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1111_19
  simp only [← c68583, ← c68584, ← c68585] at e_1111_19
  have hr := e_1111_19
  linear_combination hr

theorem publicBatchWrapper86_f18487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 3) = a (.wire 58 51) * a (.virt 11381) := by
  have c68586 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68587 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68588 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_0
  simp only [← c68586, ← c68587, ← c68588] at e_1112_0
  have hr := e_1112_0
  linear_combination hr

theorem publicBatchWrapper86_f18488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 7) = a (.wire 58 51) * a (.virt 11382) := by
  have c68589 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68590 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68591 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_1
  simp only [← c68589, ← c68590, ← c68591] at e_1112_1
  have hr := e_1112_1
  linear_combination hr

theorem publicBatchWrapper86_f18489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 11) = a (.wire 58 51) * a (.virt 11383) := by
  have c68592 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68593 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68594 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_2
  simp only [← c68592, ← c68593, ← c68594] at e_1112_2
  have hr := e_1112_2
  linear_combination hr

theorem publicBatchWrapper86_f18490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 15) = a (.wire 58 51) * a (.virt 11384) := by
  have c68595 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68596 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68597 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_3
  simp only [← c68595, ← c68596, ← c68597] at e_1112_3
  have hr := e_1112_3
  linear_combination hr

theorem publicBatchWrapper86_f18491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 19) = a (.wire 58 51) * a (.virt 11385) := by
  have c68598 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68599 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68600 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_4
  simp only [← c68598, ← c68599, ← c68600] at e_1112_4
  have hr := e_1112_4
  linear_combination hr

theorem publicBatchWrapper86_f18492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 23) = a (.wire 58 51) * a (.virt 11386) := by
  have c68601 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68602 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68603 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_5
  simp only [← c68601, ← c68602, ← c68603] at e_1112_5
  have hr := e_1112_5
  linear_combination hr

theorem publicBatchWrapper86_f18493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 27) = a (.wire 58 51) * a (.virt 11387) := by
  have c68604 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68605 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68606 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_6
  simp only [← c68604, ← c68605, ← c68606] at e_1112_6
  have hr := e_1112_6
  linear_combination hr

theorem publicBatchWrapper86_f18494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 31) = a (.wire 58 51) * a (.virt 11388) := by
  have c68607 := (publicBatchWrapper86_copies2143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68608 := (publicBatchWrapper86_copies2144 a h).1
  have c68609 := (publicBatchWrapper86_copies2144 a h).2.1
  have e_1112_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_7
  simp only [← c68607, ← c68608, ← c68609] at e_1112_7
  have hr := e_1112_7
  linear_combination hr

theorem publicBatchWrapper86_f18495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 35) = a (.wire 58 51) * a (.virt 11389) := by
  have c68610 := (publicBatchWrapper86_copies2144 a h).2.2.1
  have c68611 := (publicBatchWrapper86_copies2144 a h).2.2.2.1
  have c68612 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.1
  have e_1112_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_8
  simp only [← c68610, ← c68611, ← c68612] at e_1112_8
  have hr := e_1112_8
  linear_combination hr

theorem publicBatchWrapper86_f18496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 39) = a (.wire 58 51) * a (.virt 11390) := by
  have c68613 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.1
  have c68614 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.1
  have c68615 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.1
  have e_1112_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_9
  simp only [← c68613, ← c68614, ← c68615] at e_1112_9
  have hr := e_1112_9
  linear_combination hr

theorem publicBatchWrapper86_f18497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 43) = a (.wire 58 51) * a (.virt 11391) := by
  have c68616 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.1
  have c68617 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.1
  have c68618 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1112_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_10
  simp only [← c68616, ← c68617, ← c68618] at e_1112_10
  have hr := e_1112_10
  linear_combination hr

theorem publicBatchWrapper86_f18498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 47) = a (.wire 58 51) * a (.virt 11392) := by
  have c68619 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68620 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68621 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_11
  simp only [← c68619, ← c68620, ← c68621] at e_1112_11
  have hr := e_1112_11
  linear_combination hr

theorem publicBatchWrapper86_f18499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 51) = a (.wire 58 51) * a (.virt 11393) := by
  have c68622 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68623 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68624 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_12
  simp only [← c68622, ← c68623, ← c68624] at e_1112_12
  have hr := e_1112_12
  linear_combination hr

theorem publicBatchWrapper86_f18500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 55) = a (.wire 58 51) * a (.virt 11394) := by
  have c68625 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68626 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68627 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_13
  simp only [← c68625, ← c68626, ← c68627] at e_1112_13
  have hr := e_1112_13
  linear_combination hr

theorem publicBatchWrapper86_f18501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 59) = a (.wire 58 51) * a (.virt 11395) := by
  have c68628 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68629 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68630 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_14
  simp only [← c68628, ← c68629, ← c68630] at e_1112_14
  have hr := e_1112_14
  linear_combination hr

theorem publicBatchWrapper86_f18502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 63) = a (.wire 58 51) * a (.virt 11396) := by
  have c68631 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68632 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68633 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_15
  simp only [← c68631, ← c68632, ← c68633] at e_1112_15
  have hr := e_1112_15
  linear_combination hr

theorem publicBatchWrapper86_f18503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 67) = a (.wire 58 51) * a (.virt 11397) := by
  have c68634 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68635 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68636 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1112_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_16
  simp only [← c68634, ← c68635, ← c68636] at e_1112_16
  have hr := e_1112_16
  linear_combination hr

theorem publicBatchWrapper86_f18504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 71) = a (.wire 58 51) * a (.virt 11398) := by
  have c68637 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68638 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68639 := (publicBatchWrapper86_copies2144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1112_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_17
  simp only [← c68637, ← c68638, ← c68639] at e_1112_17
  have hr := e_1112_17
  linear_combination hr

theorem publicBatchWrapper86_f18505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 75) = a (.wire 58 51) * a (.virt 11399) := by
  have c68640 := (publicBatchWrapper86_copies2145 a h).1
  have c68641 := (publicBatchWrapper86_copies2145 a h).2.1
  have c68642 := (publicBatchWrapper86_copies2145 a h).2.2.1
  have e_1112_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_18
  simp only [← c68640, ← c68641, ← c68642] at e_1112_18
  have hr := e_1112_18
  linear_combination hr

theorem publicBatchWrapper86_f18506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1112 79) = a (.wire 58 51) * a (.virt 11400) := by
  have c68643 := (publicBatchWrapper86_copies2145 a h).2.2.2.1
  have c68644 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.1
  have c68645 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.1
  have e_1112_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1112_19
  simp only [← c68643, ← c68644, ← c68645] at e_1112_19
  have hr := e_1112_19
  linear_combination hr

theorem publicBatchWrapper86_f18507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 3) = a (.wire 58 51) * a (.virt 11401) := by
  have c68646 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.1
  have c68647 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.1
  have c68648 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.1
  have e_1113_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_0
  simp only [← c68646, ← c68647, ← c68648] at e_1113_0
  have hr := e_1113_0
  linear_combination hr

theorem publicBatchWrapper86_f18508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 7) = a (.wire 60 7) * a (.virt 11570) := by
  have c68649 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.1
  have c68650 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68651 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_1
  simp only [← c68649, ← c68650, ← c68651] at e_1113_1
  have hr := e_1113_1
  linear_combination hr

theorem publicBatchWrapper86_f18509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 11) = a (.wire 60 7) * a (.virt 11571) := by
  have c68652 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68653 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68654 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_2
  simp only [← c68652, ← c68653, ← c68654] at e_1113_2
  have hr := e_1113_2
  linear_combination hr

theorem publicBatchWrapper86_f18510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 15) = a (.wire 60 7) * a (.virt 11572) := by
  have c68655 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68656 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68657 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_3
  simp only [← c68655, ← c68656, ← c68657] at e_1113_3
  have hr := e_1113_3
  linear_combination hr

theorem publicBatchWrapper86_f18511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 19) = a (.wire 60 7) * a (.virt 11573) := by
  have c68658 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68659 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68660 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_4
  simp only [← c68658, ← c68659, ← c68660] at e_1113_4
  have hr := e_1113_4
  linear_combination hr

theorem publicBatchWrapper86_f18512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 23) = a (.wire 60 7) * a (.virt 11574) := by
  have c68661 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68662 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68663 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_5
  simp only [← c68661, ← c68662, ← c68663] at e_1113_5
  have hr := e_1113_5
  linear_combination hr

theorem publicBatchWrapper86_f18513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 27) = a (.wire 60 7) * a (.virt 11575) := by
  have c68664 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68665 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68666 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_6
  simp only [← c68664, ← c68665, ← c68666] at e_1113_6
  have hr := e_1113_6
  linear_combination hr

theorem publicBatchWrapper86_f18514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 31) = a (.wire 60 7) * a (.virt 11576) := by
  have c68667 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68668 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68669 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_7
  simp only [← c68667, ← c68668, ← c68669] at e_1113_7
  have hr := e_1113_7
  linear_combination hr

theorem publicBatchWrapper86_f18515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 35) = a (.wire 60 7) * a (.virt 11577) := by
  have c68670 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68671 := (publicBatchWrapper86_copies2145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68672 := (publicBatchWrapper86_copies2146 a h).1
  have e_1113_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_8
  simp only [← c68670, ← c68671, ← c68672] at e_1113_8
  have hr := e_1113_8
  linear_combination hr

theorem publicBatchWrapper86_f18516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 39) = a (.wire 60 7) * a (.virt 11578) := by
  have c68673 := (publicBatchWrapper86_copies2146 a h).2.1
  have c68674 := (publicBatchWrapper86_copies2146 a h).2.2.1
  have c68675 := (publicBatchWrapper86_copies2146 a h).2.2.2.1
  have e_1113_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_9
  simp only [← c68673, ← c68674, ← c68675] at e_1113_9
  have hr := e_1113_9
  linear_combination hr

theorem publicBatchWrapper86_f18517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 43) = a (.wire 60 7) * a (.virt 11579) := by
  have c68676 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.1
  have c68677 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.1
  have c68678 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.1
  have e_1113_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_10
  simp only [← c68676, ← c68677, ← c68678] at e_1113_10
  have hr := e_1113_10
  linear_combination hr

theorem publicBatchWrapper86_f18518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 47) = a (.wire 60 7) * a (.virt 11580) := by
  have c68679 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.1
  have c68680 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.1
  have c68681 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.1
  have e_1113_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_11
  simp only [← c68679, ← c68680, ← c68681] at e_1113_11
  have hr := e_1113_11
  linear_combination hr

theorem publicBatchWrapper86_f18519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 51) = a (.wire 60 7) * a (.virt 11581) := by
  have c68682 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68683 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68684 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_12
  simp only [← c68682, ← c68683, ← c68684] at e_1113_12
  have hr := e_1113_12
  linear_combination hr

theorem publicBatchWrapper86_f18520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 55) = a (.wire 60 7) * a (.virt 11582) := by
  have c68685 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68686 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68687 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_13
  simp only [← c68685, ← c68686, ← c68687] at e_1113_13
  have hr := e_1113_13
  linear_combination hr

theorem publicBatchWrapper86_f18521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 59) = a (.wire 60 7) * a (.virt 11583) := by
  have c68688 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68689 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68690 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_14
  simp only [← c68688, ← c68689, ← c68690] at e_1113_14
  have hr := e_1113_14
  linear_combination hr

theorem publicBatchWrapper86_f18522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 63) = a (.wire 60 7) * a (.virt 11584) := by
  have c68691 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68692 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68693 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_15
  simp only [← c68691, ← c68692, ← c68693] at e_1113_15
  have hr := e_1113_15
  linear_combination hr

theorem publicBatchWrapper86_f18523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 67) = a (.wire 60 7) * a (.virt 11585) := by
  have c68694 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68695 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68696 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_16
  simp only [← c68694, ← c68695, ← c68696] at e_1113_16
  have hr := e_1113_16
  linear_combination hr

theorem publicBatchWrapper86_f18524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 71) = a (.wire 60 7) * a (.virt 11586) := by
  have c68697 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68698 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68699 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_17
  simp only [← c68697, ← c68698, ← c68699] at e_1113_17
  have hr := e_1113_17
  linear_combination hr

theorem publicBatchWrapper86_f18525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 75) = a (.wire 60 7) * a (.virt 11587) := by
  have c68700 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68701 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68702 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1113_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_18
  simp only [← c68700, ← c68701, ← c68702] at e_1113_18
  have hr := e_1113_18
  linear_combination hr

theorem publicBatchWrapper86_f18526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1113 79) = a (.wire 60 7) * a (.virt 11588) := by
  have c68703 := (publicBatchWrapper86_copies2146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68704 := (publicBatchWrapper86_copies2147 a h).1
  have c68705 := (publicBatchWrapper86_copies2147 a h).2.1
  have e_1113_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1113_19
  simp only [← c68703, ← c68704, ← c68705] at e_1113_19
  have hr := e_1113_19
  linear_combination hr

theorem publicBatchWrapper86_f18527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 3) = a (.wire 60 7) * a (.virt 11589) := by
  have c68706 := (publicBatchWrapper86_copies2147 a h).2.2.1
  have c68707 := (publicBatchWrapper86_copies2147 a h).2.2.2.1
  have c68708 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.1
  have e_1114_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_0
  simp only [← c68706, ← c68707, ← c68708] at e_1114_0
  have hr := e_1114_0
  linear_combination hr

theorem publicBatchWrapper86_f18528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 7) = a (.wire 60 7) * a (.virt 11590) := by
  have c68709 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.1
  have c68710 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.1
  have c68711 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.1
  have e_1114_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_1
  simp only [← c68709, ← c68710, ← c68711] at e_1114_1
  have hr := e_1114_1
  linear_combination hr

theorem publicBatchWrapper86_f18529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 11) = a (.wire 60 7) * a (.virt 11591) := by
  have c68712 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.1
  have c68713 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.1
  have c68714 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1114_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_2
  simp only [← c68712, ← c68713, ← c68714] at e_1114_2
  have hr := e_1114_2
  linear_combination hr

theorem publicBatchWrapper86_f18530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 15) = a (.wire 60 7) * a (.virt 11592) := by
  have c68715 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68716 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68717 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_3
  simp only [← c68715, ← c68716, ← c68717] at e_1114_3
  have hr := e_1114_3
  linear_combination hr

theorem publicBatchWrapper86_f18531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 19) = a (.wire 60 7) * a (.virt 11593) := by
  have c68718 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68719 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68720 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_4
  simp only [← c68718, ← c68719, ← c68720] at e_1114_4
  have hr := e_1114_4
  linear_combination hr

theorem publicBatchWrapper86_f18532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 23) = a (.wire 60 7) * a (.virt 11594) := by
  have c68721 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68722 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68723 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_5
  simp only [← c68721, ← c68722, ← c68723] at e_1114_5
  have hr := e_1114_5
  linear_combination hr

theorem publicBatchWrapper86_f18533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 27) = a (.wire 60 7) * a (.virt 11595) := by
  have c68724 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68725 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68726 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_6
  simp only [← c68724, ← c68725, ← c68726] at e_1114_6
  have hr := e_1114_6
  linear_combination hr

theorem publicBatchWrapper86_f18534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 31) = a (.wire 60 7) * a (.virt 11596) := by
  have c68727 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68728 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68729 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_7
  simp only [← c68727, ← c68728, ← c68729] at e_1114_7
  have hr := e_1114_7
  linear_combination hr

theorem publicBatchWrapper86_f18535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 35) = a (.wire 60 7) * a (.virt 11597) := by
  have c68730 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68731 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68732 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_8
  simp only [← c68730, ← c68731, ← c68732] at e_1114_8
  have hr := e_1114_8
  linear_combination hr

theorem publicBatchWrapper86_f18536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 39) = a (.wire 60 7) * a (.virt 11598) := by
  have c68733 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68734 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68735 := (publicBatchWrapper86_copies2147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1114_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_9
  simp only [← c68733, ← c68734, ← c68735] at e_1114_9
  have hr := e_1114_9
  linear_combination hr

theorem publicBatchWrapper86_f18537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 43) = a (.wire 60 7) * a (.virt 11599) := by
  have c68736 := (publicBatchWrapper86_copies2148 a h).1
  have c68737 := (publicBatchWrapper86_copies2148 a h).2.1
  have c68738 := (publicBatchWrapper86_copies2148 a h).2.2.1
  have e_1114_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_10
  simp only [← c68736, ← c68737, ← c68738] at e_1114_10
  have hr := e_1114_10
  linear_combination hr

theorem publicBatchWrapper86_f18538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 47) = a (.wire 60 7) * a (.virt 11600) := by
  have c68739 := (publicBatchWrapper86_copies2148 a h).2.2.2.1
  have c68740 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.1
  have c68741 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.1
  have e_1114_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_11
  simp only [← c68739, ← c68740, ← c68741] at e_1114_11
  have hr := e_1114_11
  linear_combination hr

theorem publicBatchWrapper86_f18539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 51) = a (.wire 60 7) * a (.virt 11601) := by
  have c68742 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.1
  have c68743 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.1
  have c68744 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.1
  have e_1114_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_12
  simp only [← c68742, ← c68743, ← c68744] at e_1114_12
  have hr := e_1114_12
  linear_combination hr

theorem publicBatchWrapper86_f18540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 55) = a (.wire 60 43) * a (.virt 11770) := by
  have c68745 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.1
  have c68746 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68747 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_13
  simp only [← c68745, ← c68746, ← c68747] at e_1114_13
  have hr := e_1114_13
  linear_combination hr

theorem publicBatchWrapper86_f18541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 59) = a (.wire 60 43) * a (.virt 11771) := by
  have c68748 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68749 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68750 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_14
  simp only [← c68748, ← c68749, ← c68750] at e_1114_14
  have hr := e_1114_14
  linear_combination hr

theorem publicBatchWrapper86_f18542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 63) = a (.wire 60 43) * a (.virt 11772) := by
  have c68751 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68752 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68753 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_15
  simp only [← c68751, ← c68752, ← c68753] at e_1114_15
  have hr := e_1114_15
  linear_combination hr

theorem publicBatchWrapper86_f18543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 67) = a (.wire 60 43) * a (.virt 11773) := by
  have c68754 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68755 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68756 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_16
  simp only [← c68754, ← c68755, ← c68756] at e_1114_16
  have hr := e_1114_16
  linear_combination hr

theorem publicBatchWrapper86_f18544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 71) = a (.wire 60 43) * a (.virt 11774) := by
  have c68757 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68758 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68759 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_17
  simp only [← c68757, ← c68758, ← c68759] at e_1114_17
  have hr := e_1114_17
  linear_combination hr

theorem publicBatchWrapper86_f18545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 75) = a (.wire 60 43) * a (.virt 11775) := by
  have c68760 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68761 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68762 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_18
  simp only [← c68760, ← c68761, ← c68762] at e_1114_18
  have hr := e_1114_18
  linear_combination hr

theorem publicBatchWrapper86_f18546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1114 79) = a (.wire 60 43) * a (.virt 11776) := by
  have c68763 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68764 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68765 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1114_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1114_19
  simp only [← c68763, ← c68764, ← c68765] at e_1114_19
  have hr := e_1114_19
  linear_combination hr

theorem publicBatchWrapper86_f18547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 3) = a (.wire 60 43) * a (.virt 11777) := by
  have c68766 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68767 := (publicBatchWrapper86_copies2148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68768 := (publicBatchWrapper86_copies2149 a h).1
  have e_1115_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_0
  simp only [← c68766, ← c68767, ← c68768] at e_1115_0
  have hr := e_1115_0
  linear_combination hr

theorem publicBatchWrapper86_f18548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 7) = a (.wire 60 43) * a (.virt 11778) := by
  have c68769 := (publicBatchWrapper86_copies2149 a h).2.1
  have c68770 := (publicBatchWrapper86_copies2149 a h).2.2.1
  have c68771 := (publicBatchWrapper86_copies2149 a h).2.2.2.1
  have e_1115_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_1
  simp only [← c68769, ← c68770, ← c68771] at e_1115_1
  have hr := e_1115_1
  linear_combination hr

theorem publicBatchWrapper86_f18549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 11) = a (.wire 60 43) * a (.virt 11779) := by
  have c68772 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.1
  have c68773 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.1
  have c68774 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.1
  have e_1115_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_2
  simp only [← c68772, ← c68773, ← c68774] at e_1115_2
  have hr := e_1115_2
  linear_combination hr

theorem publicBatchWrapper86_f18550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 15) = a (.wire 60 43) * a (.virt 11780) := by
  have c68775 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.1
  have c68776 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.1
  have c68777 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.1
  have e_1115_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_3
  simp only [← c68775, ← c68776, ← c68777] at e_1115_3
  have hr := e_1115_3
  linear_combination hr

theorem publicBatchWrapper86_f18551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 19) = a (.wire 60 43) * a (.virt 11781) := by
  have c68778 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68779 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68780 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_4
  simp only [← c68778, ← c68779, ← c68780] at e_1115_4
  have hr := e_1115_4
  linear_combination hr

theorem publicBatchWrapper86_f18552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 23) = a (.wire 60 43) * a (.virt 11782) := by
  have c68781 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68782 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68783 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_5
  simp only [← c68781, ← c68782, ← c68783] at e_1115_5
  have hr := e_1115_5
  linear_combination hr

theorem publicBatchWrapper86_f18553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 27) = a (.wire 60 43) * a (.virt 11783) := by
  have c68784 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68785 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68786 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_6
  simp only [← c68784, ← c68785, ← c68786] at e_1115_6
  have hr := e_1115_6
  linear_combination hr

theorem publicBatchWrapper86_f18554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 31) = a (.wire 60 43) * a (.virt 11784) := by
  have c68787 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68788 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68789 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_7
  simp only [← c68787, ← c68788, ← c68789] at e_1115_7
  have hr := e_1115_7
  linear_combination hr

theorem publicBatchWrapper86_f18555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 35) = a (.wire 60 43) * a (.virt 11785) := by
  have c68790 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68791 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68792 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_8
  simp only [← c68790, ← c68791, ← c68792] at e_1115_8
  have hr := e_1115_8
  linear_combination hr

theorem publicBatchWrapper86_f18556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 39) = a (.wire 60 43) * a (.virt 11786) := by
  have c68793 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68794 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68795 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_9
  simp only [← c68793, ← c68794, ← c68795] at e_1115_9
  have hr := e_1115_9
  linear_combination hr

theorem publicBatchWrapper86_f18557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 43) = a (.wire 60 43) * a (.virt 11787) := by
  have c68796 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68797 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68798 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_10
  simp only [← c68796, ← c68797, ← c68798] at e_1115_10
  have hr := e_1115_10
  linear_combination hr

theorem publicBatchWrapper86_f18558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 47) = a (.wire 60 43) * a (.virt 11788) := by
  have c68799 := (publicBatchWrapper86_copies2149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68800 := (publicBatchWrapper86_copies2150 a h).1
  have c68801 := (publicBatchWrapper86_copies2150 a h).2.1
  have e_1115_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_11
  simp only [← c68799, ← c68800, ← c68801] at e_1115_11
  have hr := e_1115_11
  linear_combination hr

theorem publicBatchWrapper86_f18559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 51) = a (.wire 60 43) * a (.virt 11789) := by
  have c68802 := (publicBatchWrapper86_copies2150 a h).2.2.1
  have c68803 := (publicBatchWrapper86_copies2150 a h).2.2.2.1
  have c68804 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.1
  have e_1115_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_12
  simp only [← c68802, ← c68803, ← c68804] at e_1115_12
  have hr := e_1115_12
  linear_combination hr

theorem publicBatchWrapper86_f18560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 55) = a (.wire 60 43) * a (.virt 11790) := by
  have c68805 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.1
  have c68806 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.1
  have c68807 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.1
  have e_1115_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_13
  simp only [← c68805, ← c68806, ← c68807] at e_1115_13
  have hr := e_1115_13
  linear_combination hr

theorem publicBatchWrapper86_f18561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 59) = a (.wire 60 43) * a (.virt 11791) := by
  have c68808 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.1
  have c68809 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.1
  have c68810 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1115_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_14
  simp only [← c68808, ← c68809, ← c68810] at e_1115_14
  have hr := e_1115_14
  linear_combination hr

theorem publicBatchWrapper86_f18562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 63) = a (.wire 60 43) * a (.virt 11792) := by
  have c68811 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68812 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68813 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_15
  simp only [← c68811, ← c68812, ← c68813] at e_1115_15
  have hr := e_1115_15
  linear_combination hr

theorem publicBatchWrapper86_f18563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 67) = a (.wire 60 43) * a (.virt 11793) := by
  have c68814 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68815 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68816 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_16
  simp only [← c68814, ← c68815, ← c68816] at e_1115_16
  have hr := e_1115_16
  linear_combination hr

theorem publicBatchWrapper86_f18564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 71) = a (.wire 60 43) * a (.virt 11794) := by
  have c68817 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68818 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68819 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_17
  simp only [← c68817, ← c68818, ← c68819] at e_1115_17
  have hr := e_1115_17
  linear_combination hr

theorem publicBatchWrapper86_f18565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 75) = a (.wire 60 43) * a (.virt 11795) := by
  have c68820 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68821 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68822 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_18
  simp only [← c68820, ← c68821, ← c68822] at e_1115_18
  have hr := e_1115_18
  linear_combination hr

theorem publicBatchWrapper86_f18566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1115 79) = a (.wire 60 43) * a (.virt 11796) := by
  have c68823 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68824 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68825 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1115_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1115_19
  simp only [← c68823, ← c68824, ← c68825] at e_1115_19
  have hr := e_1115_19
  linear_combination hr

theorem publicBatchWrapper86_f18567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 3) = a (.wire 60 43) * a (.virt 11797) := by
  have c68826 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68827 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68828 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_0
  simp only [← c68826, ← c68827, ← c68828] at e_1116_0
  have hr := e_1116_0
  linear_combination hr

theorem publicBatchWrapper86_f18568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 7) = a (.wire 60 43) * a (.virt 11798) := by
  have c68829 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68830 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68831 := (publicBatchWrapper86_copies2150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1116_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_1
  simp only [← c68829, ← c68830, ← c68831] at e_1116_1
  have hr := e_1116_1
  linear_combination hr

theorem publicBatchWrapper86_f18569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 11) = a (.wire 60 43) * a (.virt 11799) := by
  have c68832 := (publicBatchWrapper86_copies2151 a h).1
  have c68833 := (publicBatchWrapper86_copies2151 a h).2.1
  have c68834 := (publicBatchWrapper86_copies2151 a h).2.2.1
  have e_1116_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_2
  simp only [← c68832, ← c68833, ← c68834] at e_1116_2
  have hr := e_1116_2
  linear_combination hr

theorem publicBatchWrapper86_f18570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 15) = a (.wire 60 43) * a (.virt 11800) := by
  have c68835 := (publicBatchWrapper86_copies2151 a h).2.2.2.1
  have c68836 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.1
  have c68837 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.1
  have e_1116_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_3
  simp only [← c68835, ← c68836, ← c68837] at e_1116_3
  have hr := e_1116_3
  linear_combination hr

theorem publicBatchWrapper86_f18571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 19) = a (.wire 60 43) * a (.virt 11801) := by
  have c68838 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.1
  have c68839 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.1
  have c68840 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.1
  have e_1116_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_4
  simp only [← c68838, ← c68839, ← c68840] at e_1116_4
  have hr := e_1116_4
  linear_combination hr

theorem publicBatchWrapper86_f18572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 23) = a (.wire 60 79) * a (.virt 11970) := by
  have c68841 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.1
  have c68842 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68843 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_5
  simp only [← c68841, ← c68842, ← c68843] at e_1116_5
  have hr := e_1116_5
  linear_combination hr

theorem publicBatchWrapper86_f18573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 27) = a (.wire 60 79) * a (.virt 11971) := by
  have c68844 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68845 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68846 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_6
  simp only [← c68844, ← c68845, ← c68846] at e_1116_6
  have hr := e_1116_6
  linear_combination hr

theorem publicBatchWrapper86_f18574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 31) = a (.wire 60 79) * a (.virt 11972) := by
  have c68847 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68848 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68849 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_7
  simp only [← c68847, ← c68848, ← c68849] at e_1116_7
  have hr := e_1116_7
  linear_combination hr

theorem publicBatchWrapper86_f18575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 35) = a (.wire 60 79) * a (.virt 11973) := by
  have c68850 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68851 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68852 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_8
  simp only [← c68850, ← c68851, ← c68852] at e_1116_8
  have hr := e_1116_8
  linear_combination hr

theorem publicBatchWrapper86_f18576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 39) = a (.wire 60 79) * a (.virt 11974) := by
  have c68853 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68854 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68855 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_9
  simp only [← c68853, ← c68854, ← c68855] at e_1116_9
  have hr := e_1116_9
  linear_combination hr

theorem publicBatchWrapper86_f18577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 43) = a (.wire 60 79) * a (.virt 11975) := by
  have c68856 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68857 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68858 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_10
  simp only [← c68856, ← c68857, ← c68858] at e_1116_10
  have hr := e_1116_10
  linear_combination hr

theorem publicBatchWrapper86_f18578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 47) = a (.wire 60 79) * a (.virt 11976) := by
  have c68859 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68860 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68861 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_11
  simp only [← c68859, ← c68860, ← c68861] at e_1116_11
  have hr := e_1116_11
  linear_combination hr

theorem publicBatchWrapper86_f18579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 51) = a (.wire 60 79) * a (.virt 11977) := by
  have c68862 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68863 := (publicBatchWrapper86_copies2151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68864 := (publicBatchWrapper86_copies2152 a h).1
  have e_1116_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_12
  simp only [← c68862, ← c68863, ← c68864] at e_1116_12
  have hr := e_1116_12
  linear_combination hr

theorem publicBatchWrapper86_f18580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 55) = a (.wire 60 79) * a (.virt 11978) := by
  have c68865 := (publicBatchWrapper86_copies2152 a h).2.1
  have c68866 := (publicBatchWrapper86_copies2152 a h).2.2.1
  have c68867 := (publicBatchWrapper86_copies2152 a h).2.2.2.1
  have e_1116_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_13
  simp only [← c68865, ← c68866, ← c68867] at e_1116_13
  have hr := e_1116_13
  linear_combination hr

theorem publicBatchWrapper86_f18581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 59) = a (.wire 60 79) * a (.virt 11979) := by
  have c68868 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.1
  have c68869 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.1
  have c68870 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.1
  have e_1116_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_14
  simp only [← c68868, ← c68869, ← c68870] at e_1116_14
  have hr := e_1116_14
  linear_combination hr

theorem publicBatchWrapper86_f18582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 63) = a (.wire 60 79) * a (.virt 11980) := by
  have c68871 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.1
  have c68872 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.1
  have c68873 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.1
  have e_1116_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_15
  simp only [← c68871, ← c68872, ← c68873] at e_1116_15
  have hr := e_1116_15
  linear_combination hr

theorem publicBatchWrapper86_f18583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 67) = a (.wire 60 79) * a (.virt 11981) := by
  have c68874 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68875 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68876 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_16
  simp only [← c68874, ← c68875, ← c68876] at e_1116_16
  have hr := e_1116_16
  linear_combination hr

theorem publicBatchWrapper86_f18584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 71) = a (.wire 60 79) * a (.virt 11982) := by
  have c68877 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68878 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68879 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_17
  simp only [← c68877, ← c68878, ← c68879] at e_1116_17
  have hr := e_1116_17
  linear_combination hr

theorem publicBatchWrapper86_f18585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 75) = a (.wire 60 79) * a (.virt 11983) := by
  have c68880 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68881 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68882 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_18
  simp only [← c68880, ← c68881, ← c68882] at e_1116_18
  have hr := e_1116_18
  linear_combination hr

theorem publicBatchWrapper86_f18586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1116 79) = a (.wire 60 79) * a (.virt 11984) := by
  have c68883 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68884 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68885 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1116_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1116_19
  simp only [← c68883, ← c68884, ← c68885] at e_1116_19
  have hr := e_1116_19
  linear_combination hr

theorem publicBatchWrapper86_f18587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 3) = a (.wire 60 79) * a (.virt 11985) := by
  have c68886 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68887 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68888 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_0
  simp only [← c68886, ← c68887, ← c68888] at e_1117_0
  have hr := e_1117_0
  linear_combination hr

theorem publicBatchWrapper86_f18588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 7) = a (.wire 60 79) * a (.virt 11986) := by
  have c68889 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68890 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68891 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_1
  simp only [← c68889, ← c68890, ← c68891] at e_1117_1
  have hr := e_1117_1
  linear_combination hr

theorem publicBatchWrapper86_f18589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 11) = a (.wire 60 79) * a (.virt 11987) := by
  have c68892 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68893 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68894 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_2
  simp only [← c68892, ← c68893, ← c68894] at e_1117_2
  have hr := e_1117_2
  linear_combination hr

theorem publicBatchWrapper86_f18590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 15) = a (.wire 60 79) * a (.virt 11988) := by
  have c68895 := (publicBatchWrapper86_copies2152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68896 := (publicBatchWrapper86_copies2153 a h).1
  have c68897 := (publicBatchWrapper86_copies2153 a h).2.1
  have e_1117_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_3
  simp only [← c68895, ← c68896, ← c68897] at e_1117_3
  have hr := e_1117_3
  linear_combination hr

theorem publicBatchWrapper86_f18591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 19) = a (.wire 60 79) * a (.virt 11989) := by
  have c68898 := (publicBatchWrapper86_copies2153 a h).2.2.1
  have c68899 := (publicBatchWrapper86_copies2153 a h).2.2.2.1
  have c68900 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.1
  have e_1117_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_4
  simp only [← c68898, ← c68899, ← c68900] at e_1117_4
  have hr := e_1117_4
  linear_combination hr

theorem publicBatchWrapper86_f18592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 23) = a (.wire 60 79) * a (.virt 11990) := by
  have c68901 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.1
  have c68902 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.1
  have c68903 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.1
  have e_1117_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_5
  simp only [← c68901, ← c68902, ← c68903] at e_1117_5
  have hr := e_1117_5
  linear_combination hr

theorem publicBatchWrapper86_f18593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 27) = a (.wire 60 79) * a (.virt 11991) := by
  have c68904 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.1
  have c68905 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.1
  have c68906 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1117_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_6
  simp only [← c68904, ← c68905, ← c68906] at e_1117_6
  have hr := e_1117_6
  linear_combination hr

theorem publicBatchWrapper86_f18594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 31) = a (.wire 60 79) * a (.virt 11992) := by
  have c68907 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68908 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68909 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_7
  simp only [← c68907, ← c68908, ← c68909] at e_1117_7
  have hr := e_1117_7
  linear_combination hr

theorem publicBatchWrapper86_f18595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 35) = a (.wire 60 79) * a (.virt 11993) := by
  have c68910 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68911 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68912 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_8
  simp only [← c68910, ← c68911, ← c68912] at e_1117_8
  have hr := e_1117_8
  linear_combination hr

theorem publicBatchWrapper86_f18596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 39) = a (.wire 60 79) * a (.virt 11994) := by
  have c68913 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68914 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68915 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_9
  simp only [← c68913, ← c68914, ← c68915] at e_1117_9
  have hr := e_1117_9
  linear_combination hr

theorem publicBatchWrapper86_f18597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 43) = a (.wire 60 79) * a (.virt 11995) := by
  have c68916 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68917 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68918 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_10
  simp only [← c68916, ← c68917, ← c68918] at e_1117_10
  have hr := e_1117_10
  linear_combination hr

theorem publicBatchWrapper86_f18598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 47) = a (.wire 60 79) * a (.virt 11996) := by
  have c68919 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68920 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68921 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_11
  simp only [← c68919, ← c68920, ← c68921] at e_1117_11
  have hr := e_1117_11
  linear_combination hr

theorem publicBatchWrapper86_f18599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 51) = a (.wire 60 79) * a (.virt 11997) := by
  have c68922 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68923 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68924 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_12
  simp only [← c68922, ← c68923, ← c68924] at e_1117_12
  have hr := e_1117_12
  linear_combination hr

theorem publicBatchWrapper86_f18600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 55) = a (.wire 60 79) * a (.virt 11998) := by
  have c68925 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68926 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68927 := (publicBatchWrapper86_copies2153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1117_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_13
  simp only [← c68925, ← c68926, ← c68927] at e_1117_13
  have hr := e_1117_13
  linear_combination hr

theorem publicBatchWrapper86_f18601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 59) = a (.wire 60 79) * a (.virt 11999) := by
  have c68928 := (publicBatchWrapper86_copies2154 a h).1
  have c68929 := (publicBatchWrapper86_copies2154 a h).2.1
  have c68930 := (publicBatchWrapper86_copies2154 a h).2.2.1
  have e_1117_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_14
  simp only [← c68928, ← c68929, ← c68930] at e_1117_14
  have hr := e_1117_14
  linear_combination hr

theorem publicBatchWrapper86_f18602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 63) = a (.wire 60 79) * a (.virt 12000) := by
  have c68931 := (publicBatchWrapper86_copies2154 a h).2.2.2.1
  have c68932 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.1
  have c68933 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.1
  have e_1117_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_15
  simp only [← c68931, ← c68932, ← c68933] at e_1117_15
  have hr := e_1117_15
  linear_combination hr

theorem publicBatchWrapper86_f18603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 67) = a (.wire 60 79) * a (.virt 12001) := by
  have c68934 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.1
  have c68935 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.1
  have c68936 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.1
  have e_1117_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_16
  simp only [← c68934, ← c68935, ← c68936] at e_1117_16
  have hr := e_1117_16
  linear_combination hr

theorem publicBatchWrapper86_f18604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 71) = a (.wire 62 35) * a (.virt 12170) := by
  have c68937 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.1
  have c68938 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68939 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_17
  simp only [← c68937, ← c68938, ← c68939] at e_1117_17
  have hr := e_1117_17
  linear_combination hr

theorem publicBatchWrapper86_f18605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 75) = a (.wire 62 35) * a (.virt 12171) := by
  have c68940 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68941 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68942 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_18
  simp only [← c68940, ← c68941, ← c68942] at e_1117_18
  have hr := e_1117_18
  linear_combination hr

theorem publicBatchWrapper86_f18606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1117 79) = a (.wire 62 35) * a (.virt 12172) := by
  have c68943 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68944 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68945 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1117_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1117_19
  simp only [← c68943, ← c68944, ← c68945] at e_1117_19
  have hr := e_1117_19
  linear_combination hr

theorem publicBatchWrapper86_f18607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 3) = a (.wire 62 35) * a (.virt 12173) := by
  have c68946 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68947 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68948 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_0
  simp only [← c68946, ← c68947, ← c68948] at e_1118_0
  have hr := e_1118_0
  linear_combination hr

theorem publicBatchWrapper86_f18608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 7) = a (.wire 62 35) * a (.virt 12174) := by
  have c68949 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68950 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68951 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_1
  simp only [← c68949, ← c68950, ← c68951] at e_1118_1
  have hr := e_1118_1
  linear_combination hr

theorem publicBatchWrapper86_f18609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 11) = a (.wire 62 35) * a (.virt 12175) := by
  have c68952 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68953 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68954 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_2
  simp only [← c68952, ← c68953, ← c68954] at e_1118_2
  have hr := e_1118_2
  linear_combination hr

theorem publicBatchWrapper86_f18610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 15) = a (.wire 62 35) * a (.virt 12176) := by
  have c68955 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68956 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68957 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_3
  simp only [← c68955, ← c68956, ← c68957] at e_1118_3
  have hr := e_1118_3
  linear_combination hr

theorem publicBatchWrapper86_f18611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 19) = a (.wire 62 35) * a (.virt 12177) := by
  have c68958 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68959 := (publicBatchWrapper86_copies2154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68960 := (publicBatchWrapper86_copies2155 a h).1
  have e_1118_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_4
  simp only [← c68958, ← c68959, ← c68960] at e_1118_4
  have hr := e_1118_4
  linear_combination hr

theorem publicBatchWrapper86_f18612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 23) = a (.wire 62 35) * a (.virt 12178) := by
  have c68961 := (publicBatchWrapper86_copies2155 a h).2.1
  have c68962 := (publicBatchWrapper86_copies2155 a h).2.2.1
  have c68963 := (publicBatchWrapper86_copies2155 a h).2.2.2.1
  have e_1118_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_5
  simp only [← c68961, ← c68962, ← c68963] at e_1118_5
  have hr := e_1118_5
  linear_combination hr

theorem publicBatchWrapper86_f18613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 27) = a (.wire 62 35) * a (.virt 12179) := by
  have c68964 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.1
  have c68965 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.1
  have c68966 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.1
  have e_1118_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_6
  simp only [← c68964, ← c68965, ← c68966] at e_1118_6
  have hr := e_1118_6
  linear_combination hr

theorem publicBatchWrapper86_f18614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 31) = a (.wire 62 35) * a (.virt 12180) := by
  have c68967 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.1
  have c68968 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.1
  have c68969 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.1
  have e_1118_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_7
  simp only [← c68967, ← c68968, ← c68969] at e_1118_7
  have hr := e_1118_7
  linear_combination hr

theorem publicBatchWrapper86_f18615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 35) = a (.wire 62 35) * a (.virt 12181) := by
  have c68970 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.1
  have c68971 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c68972 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_8
  simp only [← c68970, ← c68971, ← c68972] at e_1118_8
  have hr := e_1118_8
  linear_combination hr

theorem publicBatchWrapper86_f18616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 39) = a (.wire 62 35) * a (.virt 12182) := by
  have c68973 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68974 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68975 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_9
  simp only [← c68973, ← c68974, ← c68975] at e_1118_9
  have hr := e_1118_9
  linear_combination hr

theorem publicBatchWrapper86_f18617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 43) = a (.wire 62 35) * a (.virt 12183) := by
  have c68976 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68977 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68978 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_10
  simp only [← c68976, ← c68977, ← c68978] at e_1118_10
  have hr := e_1118_10
  linear_combination hr

theorem publicBatchWrapper86_f18618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 47) = a (.wire 62 35) * a (.virt 12184) := by
  have c68979 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68980 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68981 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_11
  simp only [← c68979, ← c68980, ← c68981] at e_1118_11
  have hr := e_1118_11
  linear_combination hr

theorem publicBatchWrapper86_f18619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 51) = a (.wire 62 35) * a (.virt 12185) := by
  have c68982 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68983 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68984 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_12
  simp only [← c68982, ← c68983, ← c68984] at e_1118_12
  have hr := e_1118_12
  linear_combination hr

theorem publicBatchWrapper86_f18620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 55) = a (.wire 62 35) * a (.virt 12186) := by
  have c68985 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68986 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68987 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_13
  simp only [← c68985, ← c68986, ← c68987] at e_1118_13
  have hr := e_1118_13
  linear_combination hr

theorem publicBatchWrapper86_f18621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 59) = a (.wire 62 35) * a (.virt 12187) := by
  have c68988 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68989 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c68990 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_14
  simp only [← c68988, ← c68989, ← c68990] at e_1118_14
  have hr := e_1118_14
  linear_combination hr

theorem publicBatchWrapper86_f18622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 63) = a (.wire 62 35) * a (.virt 12188) := by
  have c68991 := (publicBatchWrapper86_copies2155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c68992 := (publicBatchWrapper86_copies2156 a h).1
  have c68993 := (publicBatchWrapper86_copies2156 a h).2.1
  have e_1118_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_15
  simp only [← c68991, ← c68992, ← c68993] at e_1118_15
  have hr := e_1118_15
  linear_combination hr

theorem publicBatchWrapper86_f18623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 67) = a (.wire 62 35) * a (.virt 12189) := by
  have c68994 := (publicBatchWrapper86_copies2156 a h).2.2.1
  have c68995 := (publicBatchWrapper86_copies2156 a h).2.2.2.1
  have c68996 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.1
  have e_1118_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_16
  simp only [← c68994, ← c68995, ← c68996] at e_1118_16
  have hr := e_1118_16
  linear_combination hr

theorem publicBatchWrapper86_f18624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 71) = a (.wire 62 35) * a (.virt 12190) := by
  have c68997 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.1
  have c68998 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.1
  have c68999 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.1
  have e_1118_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_17
  simp only [← c68997, ← c68998, ← c68999] at e_1118_17
  have hr := e_1118_17
  linear_combination hr

theorem publicBatchWrapper86_f18625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 75) = a (.wire 62 35) * a (.virt 12191) := by
  have c69000 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.1
  have c69001 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.1
  have c69002 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1118_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_18
  simp only [← c69000, ← c69001, ← c69002] at e_1118_18
  have hr := e_1118_18
  linear_combination hr

theorem publicBatchWrapper86_f18626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1118 79) = a (.wire 62 35) * a (.virt 12192) := by
  have c69003 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69004 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69005 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1118_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1118_19
  simp only [← c69003, ← c69004, ← c69005] at e_1118_19
  have hr := e_1118_19
  linear_combination hr

theorem publicBatchWrapper86_f18627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 3) = a (.wire 62 35) * a (.virt 12193) := by
  have c69006 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69007 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69008 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_0
  simp only [← c69006, ← c69007, ← c69008] at e_1119_0
  have hr := e_1119_0
  linear_combination hr

theorem publicBatchWrapper86_f18628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 7) = a (.wire 62 35) * a (.virt 12194) := by
  have c69009 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69010 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69011 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_1
  simp only [← c69009, ← c69010, ← c69011] at e_1119_1
  have hr := e_1119_1
  linear_combination hr

theorem publicBatchWrapper86_f18629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 11) = a (.wire 62 35) * a (.virt 12195) := by
  have c69012 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69013 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69014 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_2
  simp only [← c69012, ← c69013, ← c69014] at e_1119_2
  have hr := e_1119_2
  linear_combination hr

theorem publicBatchWrapper86_f18630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 15) = a (.wire 62 35) * a (.virt 12196) := by
  have c69015 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69016 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69017 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_3
  simp only [← c69015, ← c69016, ← c69017] at e_1119_3
  have hr := e_1119_3
  linear_combination hr

theorem publicBatchWrapper86_f18631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 19) = a (.wire 62 35) * a (.virt 12197) := by
  have c69018 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69019 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69020 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_4
  simp only [← c69018, ← c69019, ← c69020] at e_1119_4
  have hr := e_1119_4
  linear_combination hr

theorem publicBatchWrapper86_f18632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 23) = a (.wire 62 35) * a (.virt 12198) := by
  have c69021 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69022 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69023 := (publicBatchWrapper86_copies2156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1119_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_5
  simp only [← c69021, ← c69022, ← c69023] at e_1119_5
  have hr := e_1119_5
  linear_combination hr

theorem publicBatchWrapper86_f18633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 27) = a (.wire 62 35) * a (.virt 12199) := by
  have c69024 := (publicBatchWrapper86_copies2157 a h).1
  have c69025 := (publicBatchWrapper86_copies2157 a h).2.1
  have c69026 := (publicBatchWrapper86_copies2157 a h).2.2.1
  have e_1119_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_6
  simp only [← c69024, ← c69025, ← c69026] at e_1119_6
  have hr := e_1119_6
  linear_combination hr

theorem publicBatchWrapper86_f18634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 31) = a (.wire 62 35) * a (.virt 12200) := by
  have c69027 := (publicBatchWrapper86_copies2157 a h).2.2.2.1
  have c69028 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.1
  have c69029 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.1
  have e_1119_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_7
  simp only [← c69027, ← c69028, ← c69029] at e_1119_7
  have hr := e_1119_7
  linear_combination hr

theorem publicBatchWrapper86_f18635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 35) = a (.wire 62 35) * a (.virt 12201) := by
  have c69030 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.1
  have c69031 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.1
  have c69032 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.1
  have e_1119_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_8
  simp only [← c69030, ← c69031, ← c69032] at e_1119_8
  have hr := e_1119_8
  linear_combination hr

theorem publicBatchWrapper86_f18636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 39) = a (.wire 62 71) * a (.virt 12370) := by
  have c69033 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.1
  have c69034 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69035 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_9
  simp only [← c69033, ← c69034, ← c69035] at e_1119_9
  have hr := e_1119_9
  linear_combination hr

theorem publicBatchWrapper86_f18637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 43) = a (.wire 62 71) * a (.virt 12371) := by
  have c69036 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69037 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69038 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_10
  simp only [← c69036, ← c69037, ← c69038] at e_1119_10
  have hr := e_1119_10
  linear_combination hr

theorem publicBatchWrapper86_f18638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 47) = a (.wire 62 71) * a (.virt 12372) := by
  have c69039 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69040 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69041 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_11
  simp only [← c69039, ← c69040, ← c69041] at e_1119_11
  have hr := e_1119_11
  linear_combination hr

theorem publicBatchWrapper86_f18639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 51) = a (.wire 62 71) * a (.virt 12373) := by
  have c69042 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69043 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69044 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_12
  simp only [← c69042, ← c69043, ← c69044] at e_1119_12
  have hr := e_1119_12
  linear_combination hr

theorem publicBatchWrapper86_f18640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 55) = a (.wire 62 71) * a (.virt 12374) := by
  have c69045 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69046 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69047 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_13
  simp only [← c69045, ← c69046, ← c69047] at e_1119_13
  have hr := e_1119_13
  linear_combination hr

theorem publicBatchWrapper86_f18641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 59) = a (.wire 62 71) * a (.virt 12375) := by
  have c69048 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69049 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69050 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_14
  simp only [← c69048, ← c69049, ← c69050] at e_1119_14
  have hr := e_1119_14
  linear_combination hr

theorem publicBatchWrapper86_f18642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 63) = a (.wire 62 71) * a (.virt 12376) := by
  have c69051 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69052 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69053 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1119_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_15
  simp only [← c69051, ← c69052, ← c69053] at e_1119_15
  have hr := e_1119_15
  linear_combination hr

theorem publicBatchWrapper86_f18643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 67) = a (.wire 62 71) * a (.virt 12377) := by
  have c69054 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69055 := (publicBatchWrapper86_copies2157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69056 := (publicBatchWrapper86_copies2158 a h).1
  have e_1119_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_16
  simp only [← c69054, ← c69055, ← c69056] at e_1119_16
  have hr := e_1119_16
  linear_combination hr

theorem publicBatchWrapper86_f18644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 71) = a (.wire 62 71) * a (.virt 12378) := by
  have c69057 := (publicBatchWrapper86_copies2158 a h).2.1
  have c69058 := (publicBatchWrapper86_copies2158 a h).2.2.1
  have c69059 := (publicBatchWrapper86_copies2158 a h).2.2.2.1
  have e_1119_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_17
  simp only [← c69057, ← c69058, ← c69059] at e_1119_17
  have hr := e_1119_17
  linear_combination hr

theorem publicBatchWrapper86_f18645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 75) = a (.wire 62 71) * a (.virt 12379) := by
  have c69060 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.1
  have c69061 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.1
  have c69062 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.1
  have e_1119_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_18
  simp only [← c69060, ← c69061, ← c69062] at e_1119_18
  have hr := e_1119_18
  linear_combination hr

theorem publicBatchWrapper86_f18646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1119 79) = a (.wire 62 71) * a (.virt 12380) := by
  have c69063 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.1
  have c69064 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.1
  have c69065 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.1
  have e_1119_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1119_19
  simp only [← c69063, ← c69064, ← c69065] at e_1119_19
  have hr := e_1119_19
  linear_combination hr

theorem publicBatchWrapper86_f18647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 3) = a (.wire 62 71) * a (.virt 12381) := by
  have c69066 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69067 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69068 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_0
  simp only [← c69066, ← c69067, ← c69068] at e_1120_0
  have hr := e_1120_0
  linear_combination hr

theorem publicBatchWrapper86_f18648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 7) = a (.wire 62 71) * a (.virt 12382) := by
  have c69069 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69070 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69071 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_1
  simp only [← c69069, ← c69070, ← c69071] at e_1120_1
  have hr := e_1120_1
  linear_combination hr

theorem publicBatchWrapper86_f18649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 11) = a (.wire 62 71) * a (.virt 12383) := by
  have c69072 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69073 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69074 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_2
  simp only [← c69072, ← c69073, ← c69074] at e_1120_2
  have hr := e_1120_2
  linear_combination hr

theorem publicBatchWrapper86_f18650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 15) = a (.wire 62 71) * a (.virt 12384) := by
  have c69075 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69076 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69077 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_3
  simp only [← c69075, ← c69076, ← c69077] at e_1120_3
  have hr := e_1120_3
  linear_combination hr

theorem publicBatchWrapper86_f18651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 19) = a (.wire 62 71) * a (.virt 12385) := by
  have c69078 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69079 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69080 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_4
  simp only [← c69078, ← c69079, ← c69080] at e_1120_4
  have hr := e_1120_4
  linear_combination hr

theorem publicBatchWrapper86_f18652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 23) = a (.wire 62 71) * a (.virt 12386) := by
  have c69081 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69082 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69083 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_5
  simp only [← c69081, ← c69082, ← c69083] at e_1120_5
  have hr := e_1120_5
  linear_combination hr

theorem publicBatchWrapper86_f18653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 27) = a (.wire 62 71) * a (.virt 12387) := by
  have c69084 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69085 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69086 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_6
  simp only [← c69084, ← c69085, ← c69086] at e_1120_6
  have hr := e_1120_6
  linear_combination hr

theorem publicBatchWrapper86_f18654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 31) = a (.wire 62 71) * a (.virt 12388) := by
  have c69087 := (publicBatchWrapper86_copies2158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69088 := (publicBatchWrapper86_copies2159 a h).1
  have c69089 := (publicBatchWrapper86_copies2159 a h).2.1
  have e_1120_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_7
  simp only [← c69087, ← c69088, ← c69089] at e_1120_7
  have hr := e_1120_7
  linear_combination hr

theorem publicBatchWrapper86_f18655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 35) = a (.wire 62 71) * a (.virt 12389) := by
  have c69090 := (publicBatchWrapper86_copies2159 a h).2.2.1
  have c69091 := (publicBatchWrapper86_copies2159 a h).2.2.2.1
  have c69092 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.1
  have e_1120_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_8
  simp only [← c69090, ← c69091, ← c69092] at e_1120_8
  have hr := e_1120_8
  linear_combination hr

theorem publicBatchWrapper86_f18656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 39) = a (.wire 62 71) * a (.virt 12390) := by
  have c69093 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.1
  have c69094 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.1
  have c69095 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.1
  have e_1120_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_9
  simp only [← c69093, ← c69094, ← c69095] at e_1120_9
  have hr := e_1120_9
  linear_combination hr

theorem publicBatchWrapper86_f18657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 43) = a (.wire 62 71) * a (.virt 12391) := by
  have c69096 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.1
  have c69097 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.1
  have c69098 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1120_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_10
  simp only [← c69096, ← c69097, ← c69098] at e_1120_10
  have hr := e_1120_10
  linear_combination hr

theorem publicBatchWrapper86_f18658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 47) = a (.wire 62 71) * a (.virt 12392) := by
  have c69099 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69100 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69101 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_11
  simp only [← c69099, ← c69100, ← c69101] at e_1120_11
  have hr := e_1120_11
  linear_combination hr

theorem publicBatchWrapper86_f18659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 51) = a (.wire 62 71) * a (.virt 12393) := by
  have c69102 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69103 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69104 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_12
  simp only [← c69102, ← c69103, ← c69104] at e_1120_12
  have hr := e_1120_12
  linear_combination hr

theorem publicBatchWrapper86_f18660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 55) = a (.wire 62 71) * a (.virt 12394) := by
  have c69105 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69106 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69107 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_13
  simp only [← c69105, ← c69106, ← c69107] at e_1120_13
  have hr := e_1120_13
  linear_combination hr

theorem publicBatchWrapper86_f18661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 59) = a (.wire 62 71) * a (.virt 12395) := by
  have c69108 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69109 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69110 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_14
  simp only [← c69108, ← c69109, ← c69110] at e_1120_14
  have hr := e_1120_14
  linear_combination hr

theorem publicBatchWrapper86_f18662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 63) = a (.wire 62 71) * a (.virt 12396) := by
  have c69111 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69112 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69113 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_15
  simp only [← c69111, ← c69112, ← c69113] at e_1120_15
  have hr := e_1120_15
  linear_combination hr

theorem publicBatchWrapper86_f18663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 67) = a (.wire 62 71) * a (.virt 12397) := by
  have c69114 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69115 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69116 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1120_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_16
  simp only [← c69114, ← c69115, ← c69116] at e_1120_16
  have hr := e_1120_16
  linear_combination hr

theorem publicBatchWrapper86_f18664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 71) = a (.wire 62 71) * a (.virt 12398) := by
  have c69117 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69118 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69119 := (publicBatchWrapper86_copies2159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1120_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_17
  simp only [← c69117, ← c69118, ← c69119] at e_1120_17
  have hr := e_1120_17
  linear_combination hr

theorem publicBatchWrapper86_f18665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 75) = a (.wire 62 71) * a (.virt 12399) := by
  have c69120 := (publicBatchWrapper86_copies2160 a h).1
  have c69121 := (publicBatchWrapper86_copies2160 a h).2.1
  have c69122 := (publicBatchWrapper86_copies2160 a h).2.2.1
  have e_1120_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_18
  simp only [← c69120, ← c69121, ← c69122] at e_1120_18
  have hr := e_1120_18
  linear_combination hr

theorem publicBatchWrapper86_f18666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1120 79) = a (.wire 62 71) * a (.virt 12400) := by
  have c69123 := (publicBatchWrapper86_copies2160 a h).2.2.2.1
  have c69124 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.1
  have c69125 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.1
  have e_1120_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1120_19
  simp only [← c69123, ← c69124, ← c69125] at e_1120_19
  have hr := e_1120_19
  linear_combination hr

theorem publicBatchWrapper86_f18667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 3) = a (.wire 62 71) * a (.virt 12401) := by
  have c69126 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.1
  have c69127 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.1
  have c69128 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.1
  have e_1121_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_0
  simp only [← c69126, ← c69127, ← c69128] at e_1121_0
  have hr := e_1121_0
  linear_combination hr

theorem publicBatchWrapper86_f18668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 7) = a (.wire 64 27) * a (.virt 12570) := by
  have c69129 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.1
  have c69130 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69131 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_1
  simp only [← c69129, ← c69130, ← c69131] at e_1121_1
  have hr := e_1121_1
  linear_combination hr

theorem publicBatchWrapper86_f18669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 11) = a (.wire 64 27) * a (.virt 12571) := by
  have c69132 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69133 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69134 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_2
  simp only [← c69132, ← c69133, ← c69134] at e_1121_2
  have hr := e_1121_2
  linear_combination hr

theorem publicBatchWrapper86_f18670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 15) = a (.wire 64 27) * a (.virt 12572) := by
  have c69135 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69136 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69137 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_3
  simp only [← c69135, ← c69136, ← c69137] at e_1121_3
  have hr := e_1121_3
  linear_combination hr

theorem publicBatchWrapper86_f18671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 19) = a (.wire 64 27) * a (.virt 12573) := by
  have c69138 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69139 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69140 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_4
  simp only [← c69138, ← c69139, ← c69140] at e_1121_4
  have hr := e_1121_4
  linear_combination hr

theorem publicBatchWrapper86_f18672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 23) = a (.wire 64 27) * a (.virt 12574) := by
  have c69141 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69142 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69143 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_5
  simp only [← c69141, ← c69142, ← c69143] at e_1121_5
  have hr := e_1121_5
  linear_combination hr

theorem publicBatchWrapper86_f18673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 27) = a (.wire 64 27) * a (.virt 12575) := by
  have c69144 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69145 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69146 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_6
  simp only [← c69144, ← c69145, ← c69146] at e_1121_6
  have hr := e_1121_6
  linear_combination hr

theorem publicBatchWrapper86_f18674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 31) = a (.wire 64 27) * a (.virt 12576) := by
  have c69147 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69148 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69149 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_7
  simp only [← c69147, ← c69148, ← c69149] at e_1121_7
  have hr := e_1121_7
  linear_combination hr

theorem publicBatchWrapper86_f18675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 35) = a (.wire 64 27) * a (.virt 12577) := by
  have c69150 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69151 := (publicBatchWrapper86_copies2160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69152 := (publicBatchWrapper86_copies2161 a h).1
  have e_1121_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_8
  simp only [← c69150, ← c69151, ← c69152] at e_1121_8
  have hr := e_1121_8
  linear_combination hr

theorem publicBatchWrapper86_f18676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 39) = a (.wire 64 27) * a (.virt 12578) := by
  have c69153 := (publicBatchWrapper86_copies2161 a h).2.1
  have c69154 := (publicBatchWrapper86_copies2161 a h).2.2.1
  have c69155 := (publicBatchWrapper86_copies2161 a h).2.2.2.1
  have e_1121_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_9
  simp only [← c69153, ← c69154, ← c69155] at e_1121_9
  have hr := e_1121_9
  linear_combination hr

theorem publicBatchWrapper86_f18677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 43) = a (.wire 64 27) * a (.virt 12579) := by
  have c69156 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.1
  have c69157 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.1
  have c69158 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.1
  have e_1121_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_10
  simp only [← c69156, ← c69157, ← c69158] at e_1121_10
  have hr := e_1121_10
  linear_combination hr

theorem publicBatchWrapper86_f18678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 47) = a (.wire 64 27) * a (.virt 12580) := by
  have c69159 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.1
  have c69160 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.1
  have c69161 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.1
  have e_1121_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_11
  simp only [← c69159, ← c69160, ← c69161] at e_1121_11
  have hr := e_1121_11
  linear_combination hr

theorem publicBatchWrapper86_f18679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 51) = a (.wire 64 27) * a (.virt 12581) := by
  have c69162 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69163 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69164 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_12
  simp only [← c69162, ← c69163, ← c69164] at e_1121_12
  have hr := e_1121_12
  linear_combination hr

theorem publicBatchWrapper86_f18680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 55) = a (.wire 64 27) * a (.virt 12582) := by
  have c69165 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69166 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69167 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_13
  simp only [← c69165, ← c69166, ← c69167] at e_1121_13
  have hr := e_1121_13
  linear_combination hr

theorem publicBatchWrapper86_f18681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 59) = a (.wire 64 27) * a (.virt 12583) := by
  have c69168 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69169 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69170 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_14
  simp only [← c69168, ← c69169, ← c69170] at e_1121_14
  have hr := e_1121_14
  linear_combination hr

theorem publicBatchWrapper86_f18682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 63) = a (.wire 64 27) * a (.virt 12584) := by
  have c69171 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69172 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69173 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_15
  simp only [← c69171, ← c69172, ← c69173] at e_1121_15
  have hr := e_1121_15
  linear_combination hr

theorem publicBatchWrapper86_f18683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 67) = a (.wire 64 27) * a (.virt 12585) := by
  have c69174 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69175 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69176 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_16
  simp only [← c69174, ← c69175, ← c69176] at e_1121_16
  have hr := e_1121_16
  linear_combination hr

theorem publicBatchWrapper86_f18684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 71) = a (.wire 64 27) * a (.virt 12586) := by
  have c69177 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69178 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69179 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_17
  simp only [← c69177, ← c69178, ← c69179] at e_1121_17
  have hr := e_1121_17
  linear_combination hr

theorem publicBatchWrapper86_f18685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 75) = a (.wire 64 27) * a (.virt 12587) := by
  have c69180 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69181 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69182 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1121_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_18
  simp only [← c69180, ← c69181, ← c69182] at e_1121_18
  have hr := e_1121_18
  linear_combination hr

theorem publicBatchWrapper86_f18686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1121 79) = a (.wire 64 27) * a (.virt 12588) := by
  have c69183 := (publicBatchWrapper86_copies2161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69184 := (publicBatchWrapper86_copies2162 a h).1
  have c69185 := (publicBatchWrapper86_copies2162 a h).2.1
  have e_1121_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1121_19
  simp only [← c69183, ← c69184, ← c69185] at e_1121_19
  have hr := e_1121_19
  linear_combination hr

theorem publicBatchWrapper86_f18687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 3) = a (.wire 64 27) * a (.virt 12589) := by
  have c69186 := (publicBatchWrapper86_copies2162 a h).2.2.1
  have c69187 := (publicBatchWrapper86_copies2162 a h).2.2.2.1
  have c69188 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.1
  have e_1122_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_0
  simp only [← c69186, ← c69187, ← c69188] at e_1122_0
  have hr := e_1122_0
  linear_combination hr

theorem publicBatchWrapper86_f18688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 7) = a (.wire 64 27) * a (.virt 12590) := by
  have c69189 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.1
  have c69190 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.1
  have c69191 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.1
  have e_1122_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_1
  simp only [← c69189, ← c69190, ← c69191] at e_1122_1
  have hr := e_1122_1
  linear_combination hr

theorem publicBatchWrapper86_f18689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 11) = a (.wire 64 27) * a (.virt 12591) := by
  have c69192 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.1
  have c69193 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.1
  have c69194 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1122_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_2
  simp only [← c69192, ← c69193, ← c69194] at e_1122_2
  have hr := e_1122_2
  linear_combination hr

theorem publicBatchWrapper86_f18690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 15) = a (.wire 64 27) * a (.virt 12592) := by
  have c69195 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69196 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69197 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_3
  simp only [← c69195, ← c69196, ← c69197] at e_1122_3
  have hr := e_1122_3
  linear_combination hr

theorem publicBatchWrapper86_f18691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 19) = a (.wire 64 27) * a (.virt 12593) := by
  have c69198 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69199 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69200 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_4
  simp only [← c69198, ← c69199, ← c69200] at e_1122_4
  have hr := e_1122_4
  linear_combination hr

theorem publicBatchWrapper86_f18692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 23) = a (.wire 64 27) * a (.virt 12594) := by
  have c69201 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69202 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69203 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_5
  simp only [← c69201, ← c69202, ← c69203] at e_1122_5
  have hr := e_1122_5
  linear_combination hr

theorem publicBatchWrapper86_f18693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 27) = a (.wire 64 27) * a (.virt 12595) := by
  have c69204 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69205 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69206 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_6
  simp only [← c69204, ← c69205, ← c69206] at e_1122_6
  have hr := e_1122_6
  linear_combination hr

theorem publicBatchWrapper86_f18694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 31) = a (.wire 64 27) * a (.virt 12596) := by
  have c69207 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69208 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69209 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_7
  simp only [← c69207, ← c69208, ← c69209] at e_1122_7
  have hr := e_1122_7
  linear_combination hr

theorem publicBatchWrapper86_f18695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 35) = a (.wire 64 27) * a (.virt 12597) := by
  have c69210 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69211 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69212 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_8
  simp only [← c69210, ← c69211, ← c69212] at e_1122_8
  have hr := e_1122_8
  linear_combination hr

theorem publicBatchWrapper86_f18696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 39) = a (.wire 64 27) * a (.virt 12598) := by
  have c69213 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69214 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69215 := (publicBatchWrapper86_copies2162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1122_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_9
  simp only [← c69213, ← c69214, ← c69215] at e_1122_9
  have hr := e_1122_9
  linear_combination hr

theorem publicBatchWrapper86_f18697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 43) = a (.wire 64 27) * a (.virt 12599) := by
  have c69216 := (publicBatchWrapper86_copies2163 a h).1
  have c69217 := (publicBatchWrapper86_copies2163 a h).2.1
  have c69218 := (publicBatchWrapper86_copies2163 a h).2.2.1
  have e_1122_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_10
  simp only [← c69216, ← c69217, ← c69218] at e_1122_10
  have hr := e_1122_10
  linear_combination hr

theorem publicBatchWrapper86_f18698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 47) = a (.wire 64 27) * a (.virt 12600) := by
  have c69219 := (publicBatchWrapper86_copies2163 a h).2.2.2.1
  have c69220 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.1
  have c69221 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.1
  have e_1122_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_11
  simp only [← c69219, ← c69220, ← c69221] at e_1122_11
  have hr := e_1122_11
  linear_combination hr

theorem publicBatchWrapper86_f18699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 51) = a (.wire 64 27) * a (.virt 12601) := by
  have c69222 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.1
  have c69223 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.1
  have c69224 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.1
  have e_1122_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_12
  simp only [← c69222, ← c69223, ← c69224] at e_1122_12
  have hr := e_1122_12
  linear_combination hr

theorem publicBatchWrapper86_f18700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 55) = a (.wire 64 63) * a (.virt 12770) := by
  have c69225 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.1
  have c69226 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69227 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_13
  simp only [← c69225, ← c69226, ← c69227] at e_1122_13
  have hr := e_1122_13
  linear_combination hr

theorem publicBatchWrapper86_f18701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 59) = a (.wire 64 63) * a (.virt 12771) := by
  have c69228 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69229 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69230 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_14
  simp only [← c69228, ← c69229, ← c69230] at e_1122_14
  have hr := e_1122_14
  linear_combination hr

theorem publicBatchWrapper86_f18702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 63) = a (.wire 64 63) * a (.virt 12772) := by
  have c69231 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69232 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69233 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_15
  simp only [← c69231, ← c69232, ← c69233] at e_1122_15
  have hr := e_1122_15
  linear_combination hr

theorem publicBatchWrapper86_f18703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 67) = a (.wire 64 63) * a (.virt 12773) := by
  have c69234 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69235 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69236 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_16
  simp only [← c69234, ← c69235, ← c69236] at e_1122_16
  have hr := e_1122_16
  linear_combination hr

theorem publicBatchWrapper86_f18704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 71) = a (.wire 64 63) * a (.virt 12774) := by
  have c69237 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69238 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69239 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_17
  simp only [← c69237, ← c69238, ← c69239] at e_1122_17
  have hr := e_1122_17
  linear_combination hr

theorem publicBatchWrapper86_f18705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 75) = a (.wire 64 63) * a (.virt 12775) := by
  have c69240 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69241 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69242 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_18
  simp only [← c69240, ← c69241, ← c69242] at e_1122_18
  have hr := e_1122_18
  linear_combination hr

theorem publicBatchWrapper86_f18706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1122 79) = a (.wire 64 63) * a (.virt 12776) := by
  have c69243 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69244 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69245 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1122_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1122_19
  simp only [← c69243, ← c69244, ← c69245] at e_1122_19
  have hr := e_1122_19
  linear_combination hr

theorem publicBatchWrapper86_f18707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 3) = a (.wire 64 63) * a (.virt 12777) := by
  have c69246 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69247 := (publicBatchWrapper86_copies2163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69248 := (publicBatchWrapper86_copies2164 a h).1
  have e_1123_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_0
  simp only [← c69246, ← c69247, ← c69248] at e_1123_0
  have hr := e_1123_0
  linear_combination hr

theorem publicBatchWrapper86_f18708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 7) = a (.wire 64 63) * a (.virt 12778) := by
  have c69249 := (publicBatchWrapper86_copies2164 a h).2.1
  have c69250 := (publicBatchWrapper86_copies2164 a h).2.2.1
  have c69251 := (publicBatchWrapper86_copies2164 a h).2.2.2.1
  have e_1123_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_1
  simp only [← c69249, ← c69250, ← c69251] at e_1123_1
  have hr := e_1123_1
  linear_combination hr

theorem publicBatchWrapper86_f18709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 11) = a (.wire 64 63) * a (.virt 12779) := by
  have c69252 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.1
  have c69253 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.1
  have c69254 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.1
  have e_1123_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_2
  simp only [← c69252, ← c69253, ← c69254] at e_1123_2
  have hr := e_1123_2
  linear_combination hr

theorem publicBatchWrapper86_f18710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 15) = a (.wire 64 63) * a (.virt 12780) := by
  have c69255 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.1
  have c69256 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.1
  have c69257 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.1
  have e_1123_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_3
  simp only [← c69255, ← c69256, ← c69257] at e_1123_3
  have hr := e_1123_3
  linear_combination hr

theorem publicBatchWrapper86_f18711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 19) = a (.wire 64 63) * a (.virt 12781) := by
  have c69258 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69259 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69260 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_4
  simp only [← c69258, ← c69259, ← c69260] at e_1123_4
  have hr := e_1123_4
  linear_combination hr

theorem publicBatchWrapper86_f18712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 23) = a (.wire 64 63) * a (.virt 12782) := by
  have c69261 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69262 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69263 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_5
  simp only [← c69261, ← c69262, ← c69263] at e_1123_5
  have hr := e_1123_5
  linear_combination hr

theorem publicBatchWrapper86_f18713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 27) = a (.wire 64 63) * a (.virt 12783) := by
  have c69264 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69265 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69266 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_6
  simp only [← c69264, ← c69265, ← c69266] at e_1123_6
  have hr := e_1123_6
  linear_combination hr

theorem publicBatchWrapper86_f18714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 31) = a (.wire 64 63) * a (.virt 12784) := by
  have c69267 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69268 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69269 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_7
  simp only [← c69267, ← c69268, ← c69269] at e_1123_7
  have hr := e_1123_7
  linear_combination hr

theorem publicBatchWrapper86_f18715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 35) = a (.wire 64 63) * a (.virt 12785) := by
  have c69270 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69271 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69272 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_8
  simp only [← c69270, ← c69271, ← c69272] at e_1123_8
  have hr := e_1123_8
  linear_combination hr

theorem publicBatchWrapper86_f18716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 39) = a (.wire 64 63) * a (.virt 12786) := by
  have c69273 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69274 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69275 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_9
  simp only [← c69273, ← c69274, ← c69275] at e_1123_9
  have hr := e_1123_9
  linear_combination hr

theorem publicBatchWrapper86_f18717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 43) = a (.wire 64 63) * a (.virt 12787) := by
  have c69276 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69277 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69278 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_10
  simp only [← c69276, ← c69277, ← c69278] at e_1123_10
  have hr := e_1123_10
  linear_combination hr

theorem publicBatchWrapper86_f18718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 47) = a (.wire 64 63) * a (.virt 12788) := by
  have c69279 := (publicBatchWrapper86_copies2164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69280 := (publicBatchWrapper86_copies2165 a h).1
  have c69281 := (publicBatchWrapper86_copies2165 a h).2.1
  have e_1123_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_11
  simp only [← c69279, ← c69280, ← c69281] at e_1123_11
  have hr := e_1123_11
  linear_combination hr

theorem publicBatchWrapper86_f18719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 51) = a (.wire 64 63) * a (.virt 12789) := by
  have c69282 := (publicBatchWrapper86_copies2165 a h).2.2.1
  have c69283 := (publicBatchWrapper86_copies2165 a h).2.2.2.1
  have c69284 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.1
  have e_1123_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_12
  simp only [← c69282, ← c69283, ← c69284] at e_1123_12
  have hr := e_1123_12
  linear_combination hr

theorem publicBatchWrapper86_f18720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 55) = a (.wire 64 63) * a (.virt 12790) := by
  have c69285 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.1
  have c69286 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.1
  have c69287 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.1
  have e_1123_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_13
  simp only [← c69285, ← c69286, ← c69287] at e_1123_13
  have hr := e_1123_13
  linear_combination hr

theorem publicBatchWrapper86_f18721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 59) = a (.wire 64 63) * a (.virt 12791) := by
  have c69288 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.1
  have c69289 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.1
  have c69290 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1123_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_14
  simp only [← c69288, ← c69289, ← c69290] at e_1123_14
  have hr := e_1123_14
  linear_combination hr

theorem publicBatchWrapper86_f18722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 63) = a (.wire 64 63) * a (.virt 12792) := by
  have c69291 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69292 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69293 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_15
  simp only [← c69291, ← c69292, ← c69293] at e_1123_15
  have hr := e_1123_15
  linear_combination hr

theorem publicBatchWrapper86_f18723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 67) = a (.wire 64 63) * a (.virt 12793) := by
  have c69294 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69295 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69296 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_16
  simp only [← c69294, ← c69295, ← c69296] at e_1123_16
  have hr := e_1123_16
  linear_combination hr

theorem publicBatchWrapper86_f18724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 71) = a (.wire 64 63) * a (.virt 12794) := by
  have c69297 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69298 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69299 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_17
  simp only [← c69297, ← c69298, ← c69299] at e_1123_17
  have hr := e_1123_17
  linear_combination hr

theorem publicBatchWrapper86_f18725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 75) = a (.wire 64 63) * a (.virt 12795) := by
  have c69300 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69301 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69302 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_18
  simp only [← c69300, ← c69301, ← c69302] at e_1123_18
  have hr := e_1123_18
  linear_combination hr

theorem publicBatchWrapper86_f18726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1123 79) = a (.wire 64 63) * a (.virt 12796) := by
  have c69303 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69304 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69305 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1123_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1123_19
  simp only [← c69303, ← c69304, ← c69305] at e_1123_19
  have hr := e_1123_19
  linear_combination hr

theorem publicBatchWrapper86_f18727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 3) = a (.wire 64 63) * a (.virt 12797) := by
  have c69306 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69307 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69308 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_0
  simp only [← c69306, ← c69307, ← c69308] at e_1124_0
  have hr := e_1124_0
  linear_combination hr

theorem publicBatchWrapper86_f18728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 7) = a (.wire 64 63) * a (.virt 12798) := by
  have c69309 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69310 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69311 := (publicBatchWrapper86_copies2165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1124_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_1
  simp only [← c69309, ← c69310, ← c69311] at e_1124_1
  have hr := e_1124_1
  linear_combination hr

theorem publicBatchWrapper86_f18729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 11) = a (.wire 64 63) * a (.virt 12799) := by
  have c69312 := (publicBatchWrapper86_copies2166 a h).1
  have c69313 := (publicBatchWrapper86_copies2166 a h).2.1
  have c69314 := (publicBatchWrapper86_copies2166 a h).2.2.1
  have e_1124_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_2
  simp only [← c69312, ← c69313, ← c69314] at e_1124_2
  have hr := e_1124_2
  linear_combination hr

theorem publicBatchWrapper86_f18730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 15) = a (.wire 64 63) * a (.virt 12800) := by
  have c69315 := (publicBatchWrapper86_copies2166 a h).2.2.2.1
  have c69316 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.1
  have c69317 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.1
  have e_1124_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_3
  simp only [← c69315, ← c69316, ← c69317] at e_1124_3
  have hr := e_1124_3
  linear_combination hr

theorem publicBatchWrapper86_f18731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 19) = a (.wire 64 63) * a (.virt 12801) := by
  have c69318 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.1
  have c69319 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.1
  have c69320 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.1
  have e_1124_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_4
  simp only [← c69318, ← c69319, ← c69320] at e_1124_4
  have hr := e_1124_4
  linear_combination hr

theorem publicBatchWrapper86_f18732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 23) = a (.wire 67 19) * a (.virt 12970) := by
  have c69321 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.1
  have c69322 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69323 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_5
  simp only [← c69321, ← c69322, ← c69323] at e_1124_5
  have hr := e_1124_5
  linear_combination hr

theorem publicBatchWrapper86_f18733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 27) = a (.wire 67 19) * a (.virt 12971) := by
  have c69324 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69325 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69326 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_6
  simp only [← c69324, ← c69325, ← c69326] at e_1124_6
  have hr := e_1124_6
  linear_combination hr

theorem publicBatchWrapper86_f18734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 31) = a (.wire 67 19) * a (.virt 12972) := by
  have c69327 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69328 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69329 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_7
  simp only [← c69327, ← c69328, ← c69329] at e_1124_7
  have hr := e_1124_7
  linear_combination hr

theorem publicBatchWrapper86_f18735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 35) = a (.wire 67 19) * a (.virt 12973) := by
  have c69330 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69331 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69332 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_8
  simp only [← c69330, ← c69331, ← c69332] at e_1124_8
  have hr := e_1124_8
  linear_combination hr

theorem publicBatchWrapper86_f18736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 39) = a (.wire 67 19) * a (.virt 12974) := by
  have c69333 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69334 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69335 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_9
  simp only [← c69333, ← c69334, ← c69335] at e_1124_9
  have hr := e_1124_9
  linear_combination hr

theorem publicBatchWrapper86_f18737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 43) = a (.wire 67 19) * a (.virt 12975) := by
  have c69336 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69337 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69338 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_10
  simp only [← c69336, ← c69337, ← c69338] at e_1124_10
  have hr := e_1124_10
  linear_combination hr

theorem publicBatchWrapper86_f18738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 47) = a (.wire 67 19) * a (.virt 12976) := by
  have c69339 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69340 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69341 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_11
  simp only [← c69339, ← c69340, ← c69341] at e_1124_11
  have hr := e_1124_11
  linear_combination hr

theorem publicBatchWrapper86_f18739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 51) = a (.wire 67 19) * a (.virt 12977) := by
  have c69342 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69343 := (publicBatchWrapper86_copies2166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69344 := (publicBatchWrapper86_copies2167 a h).1
  have e_1124_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_12
  simp only [← c69342, ← c69343, ← c69344] at e_1124_12
  have hr := e_1124_12
  linear_combination hr

theorem publicBatchWrapper86_f18740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 55) = a (.wire 67 19) * a (.virt 12978) := by
  have c69345 := (publicBatchWrapper86_copies2167 a h).2.1
  have c69346 := (publicBatchWrapper86_copies2167 a h).2.2.1
  have c69347 := (publicBatchWrapper86_copies2167 a h).2.2.2.1
  have e_1124_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_13
  simp only [← c69345, ← c69346, ← c69347] at e_1124_13
  have hr := e_1124_13
  linear_combination hr

theorem publicBatchWrapper86_f18741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 59) = a (.wire 67 19) * a (.virt 12979) := by
  have c69348 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.1
  have c69349 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.1
  have c69350 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.1
  have e_1124_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_14
  simp only [← c69348, ← c69349, ← c69350] at e_1124_14
  have hr := e_1124_14
  linear_combination hr

theorem publicBatchWrapper86_f18742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 63) = a (.wire 67 19) * a (.virt 12980) := by
  have c69351 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.1
  have c69352 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.1
  have c69353 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.1
  have e_1124_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_15
  simp only [← c69351, ← c69352, ← c69353] at e_1124_15
  have hr := e_1124_15
  linear_combination hr

theorem publicBatchWrapper86_f18743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 67) = a (.wire 67 19) * a (.virt 12981) := by
  have c69354 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69355 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69356 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_16
  simp only [← c69354, ← c69355, ← c69356] at e_1124_16
  have hr := e_1124_16
  linear_combination hr

theorem publicBatchWrapper86_f18744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 71) = a (.wire 67 19) * a (.virt 12982) := by
  have c69357 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69358 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69359 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_17
  simp only [← c69357, ← c69358, ← c69359] at e_1124_17
  have hr := e_1124_17
  linear_combination hr

theorem publicBatchWrapper86_f18745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 75) = a (.wire 67 19) * a (.virt 12983) := by
  have c69360 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69361 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69362 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_18
  simp only [← c69360, ← c69361, ← c69362] at e_1124_18
  have hr := e_1124_18
  linear_combination hr

theorem publicBatchWrapper86_f18746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1124 79) = a (.wire 67 19) * a (.virt 12984) := by
  have c69363 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69364 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69365 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1124_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1124_19
  simp only [← c69363, ← c69364, ← c69365] at e_1124_19
  have hr := e_1124_19
  linear_combination hr

theorem publicBatchWrapper86_f18747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 3) = a (.wire 67 19) * a (.virt 12985) := by
  have c69366 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69367 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69368 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_0
  simp only [← c69366, ← c69367, ← c69368] at e_1125_0
  have hr := e_1125_0
  linear_combination hr

theorem publicBatchWrapper86_f18748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 7) = a (.wire 67 19) * a (.virt 12986) := by
  have c69369 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69370 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69371 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_1
  simp only [← c69369, ← c69370, ← c69371] at e_1125_1
  have hr := e_1125_1
  linear_combination hr

theorem publicBatchWrapper86_f18749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 11) = a (.wire 67 19) * a (.virt 12987) := by
  have c69372 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69373 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69374 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_2
  simp only [← c69372, ← c69373, ← c69374] at e_1125_2
  have hr := e_1125_2
  linear_combination hr

theorem publicBatchWrapper86_f18750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 15) = a (.wire 67 19) * a (.virt 12988) := by
  have c69375 := (publicBatchWrapper86_copies2167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69376 := (publicBatchWrapper86_copies2168 a h).1
  have c69377 := (publicBatchWrapper86_copies2168 a h).2.1
  have e_1125_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_3
  simp only [← c69375, ← c69376, ← c69377] at e_1125_3
  have hr := e_1125_3
  linear_combination hr

theorem publicBatchWrapper86_f18751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 19) = a (.wire 67 19) * a (.virt 12989) := by
  have c69378 := (publicBatchWrapper86_copies2168 a h).2.2.1
  have c69379 := (publicBatchWrapper86_copies2168 a h).2.2.2.1
  have c69380 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.1
  have e_1125_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_4
  simp only [← c69378, ← c69379, ← c69380] at e_1125_4
  have hr := e_1125_4
  linear_combination hr

theorem publicBatchWrapper86_f18752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 23) = a (.wire 67 19) * a (.virt 12990) := by
  have c69381 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.1
  have c69382 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.1
  have c69383 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.1
  have e_1125_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_5
  simp only [← c69381, ← c69382, ← c69383] at e_1125_5
  have hr := e_1125_5
  linear_combination hr

theorem publicBatchWrapper86_f18753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 27) = a (.wire 67 19) * a (.virt 12991) := by
  have c69384 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.1
  have c69385 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.1
  have c69386 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1125_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_6
  simp only [← c69384, ← c69385, ← c69386] at e_1125_6
  have hr := e_1125_6
  linear_combination hr

theorem publicBatchWrapper86_f18754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 31) = a (.wire 67 19) * a (.virt 12992) := by
  have c69387 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69388 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69389 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_7
  simp only [← c69387, ← c69388, ← c69389] at e_1125_7
  have hr := e_1125_7
  linear_combination hr

theorem publicBatchWrapper86_f18755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 35) = a (.wire 67 19) * a (.virt 12993) := by
  have c69390 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69391 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69392 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_8
  simp only [← c69390, ← c69391, ← c69392] at e_1125_8
  have hr := e_1125_8
  linear_combination hr

theorem publicBatchWrapper86_f18756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 39) = a (.wire 67 19) * a (.virt 12994) := by
  have c69393 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69394 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69395 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_9
  simp only [← c69393, ← c69394, ← c69395] at e_1125_9
  have hr := e_1125_9
  linear_combination hr

theorem publicBatchWrapper86_f18757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 43) = a (.wire 67 19) * a (.virt 12995) := by
  have c69396 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69397 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69398 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_10
  simp only [← c69396, ← c69397, ← c69398] at e_1125_10
  have hr := e_1125_10
  linear_combination hr

theorem publicBatchWrapper86_f18758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 47) = a (.wire 67 19) * a (.virt 12996) := by
  have c69399 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69400 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69401 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_11
  simp only [← c69399, ← c69400, ← c69401] at e_1125_11
  have hr := e_1125_11
  linear_combination hr

theorem publicBatchWrapper86_f18759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 51) = a (.wire 67 19) * a (.virt 12997) := by
  have c69402 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69403 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69404 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_12
  simp only [← c69402, ← c69403, ← c69404] at e_1125_12
  have hr := e_1125_12
  linear_combination hr

theorem publicBatchWrapper86_f18760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 55) = a (.wire 67 19) * a (.virt 12998) := by
  have c69405 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69406 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69407 := (publicBatchWrapper86_copies2168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1125_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_13
  simp only [← c69405, ← c69406, ← c69407] at e_1125_13
  have hr := e_1125_13
  linear_combination hr

theorem publicBatchWrapper86_f18761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 59) = a (.wire 67 19) * a (.virt 12999) := by
  have c69408 := (publicBatchWrapper86_copies2169 a h).1
  have c69409 := (publicBatchWrapper86_copies2169 a h).2.1
  have c69410 := (publicBatchWrapper86_copies2169 a h).2.2.1
  have e_1125_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_14
  simp only [← c69408, ← c69409, ← c69410] at e_1125_14
  have hr := e_1125_14
  linear_combination hr

theorem publicBatchWrapper86_f18762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 63) = a (.wire 67 19) * a (.virt 13000) := by
  have c69411 := (publicBatchWrapper86_copies2169 a h).2.2.2.1
  have c69412 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.1
  have c69413 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.1
  have e_1125_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_15
  simp only [← c69411, ← c69412, ← c69413] at e_1125_15
  have hr := e_1125_15
  linear_combination hr

theorem publicBatchWrapper86_f18763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 67) = a (.wire 67 19) * a (.virt 13001) := by
  have c69414 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.1
  have c69415 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.1
  have c69416 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.1
  have e_1125_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_16
  simp only [← c69414, ← c69415, ← c69416] at e_1125_16
  have hr := e_1125_16
  linear_combination hr

theorem publicBatchWrapper86_f18764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 71) = a (.wire 67 55) * a (.virt 13170) := by
  have c69417 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.1
  have c69418 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69419 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_17
  simp only [← c69417, ← c69418, ← c69419] at e_1125_17
  have hr := e_1125_17
  linear_combination hr

theorem publicBatchWrapper86_f18765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 75) = a (.wire 67 55) * a (.virt 13171) := by
  have c69420 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69421 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69422 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_18
  simp only [← c69420, ← c69421, ← c69422] at e_1125_18
  have hr := e_1125_18
  linear_combination hr

theorem publicBatchWrapper86_f18766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1125 79) = a (.wire 67 55) * a (.virt 13172) := by
  have c69423 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69424 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69425 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1125_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1125_19
  simp only [← c69423, ← c69424, ← c69425] at e_1125_19
  have hr := e_1125_19
  linear_combination hr

theorem publicBatchWrapper86_f18767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 3) = a (.wire 67 55) * a (.virt 13173) := by
  have c69426 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69427 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69428 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_0
  simp only [← c69426, ← c69427, ← c69428] at e_1126_0
  have hr := e_1126_0
  linear_combination hr

theorem publicBatchWrapper86_f18768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 7) = a (.wire 67 55) * a (.virt 13174) := by
  have c69429 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69430 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69431 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_1
  simp only [← c69429, ← c69430, ← c69431] at e_1126_1
  have hr := e_1126_1
  linear_combination hr

theorem publicBatchWrapper86_f18769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 11) = a (.wire 67 55) * a (.virt 13175) := by
  have c69432 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69433 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69434 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_2
  simp only [← c69432, ← c69433, ← c69434] at e_1126_2
  have hr := e_1126_2
  linear_combination hr

theorem publicBatchWrapper86_f18770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 15) = a (.wire 67 55) * a (.virt 13176) := by
  have c69435 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69436 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69437 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_3
  simp only [← c69435, ← c69436, ← c69437] at e_1126_3
  have hr := e_1126_3
  linear_combination hr

theorem publicBatchWrapper86_f18771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 19) = a (.wire 67 55) * a (.virt 13177) := by
  have c69438 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69439 := (publicBatchWrapper86_copies2169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69440 := (publicBatchWrapper86_copies2170 a h).1
  have e_1126_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_4
  simp only [← c69438, ← c69439, ← c69440] at e_1126_4
  have hr := e_1126_4
  linear_combination hr

theorem publicBatchWrapper86_f18772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 23) = a (.wire 67 55) * a (.virt 13178) := by
  have c69441 := (publicBatchWrapper86_copies2170 a h).2.1
  have c69442 := (publicBatchWrapper86_copies2170 a h).2.2.1
  have c69443 := (publicBatchWrapper86_copies2170 a h).2.2.2.1
  have e_1126_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_5
  simp only [← c69441, ← c69442, ← c69443] at e_1126_5
  have hr := e_1126_5
  linear_combination hr

theorem publicBatchWrapper86_f18773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 27) = a (.wire 67 55) * a (.virt 13179) := by
  have c69444 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.1
  have c69445 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.1
  have c69446 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.1
  have e_1126_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_6
  simp only [← c69444, ← c69445, ← c69446] at e_1126_6
  have hr := e_1126_6
  linear_combination hr

theorem publicBatchWrapper86_f18774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 31) = a (.wire 67 55) * a (.virt 13180) := by
  have c69447 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.1
  have c69448 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.1
  have c69449 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.1
  have e_1126_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_7
  simp only [← c69447, ← c69448, ← c69449] at e_1126_7
  have hr := e_1126_7
  linear_combination hr

theorem publicBatchWrapper86_f18775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 35) = a (.wire 67 55) * a (.virt 13181) := by
  have c69450 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69451 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69452 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_8
  simp only [← c69450, ← c69451, ← c69452] at e_1126_8
  have hr := e_1126_8
  linear_combination hr

theorem publicBatchWrapper86_f18776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 39) = a (.wire 67 55) * a (.virt 13182) := by
  have c69453 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69454 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69455 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_9
  simp only [← c69453, ← c69454, ← c69455] at e_1126_9
  have hr := e_1126_9
  linear_combination hr

theorem publicBatchWrapper86_f18777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 43) = a (.wire 67 55) * a (.virt 13183) := by
  have c69456 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69457 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69458 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_10
  simp only [← c69456, ← c69457, ← c69458] at e_1126_10
  have hr := e_1126_10
  linear_combination hr

theorem publicBatchWrapper86_f18778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 47) = a (.wire 67 55) * a (.virt 13184) := by
  have c69459 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69460 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69461 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_11
  simp only [← c69459, ← c69460, ← c69461] at e_1126_11
  have hr := e_1126_11
  linear_combination hr

theorem publicBatchWrapper86_f18779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 51) = a (.wire 67 55) * a (.virt 13185) := by
  have c69462 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69463 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69464 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_12
  simp only [← c69462, ← c69463, ← c69464] at e_1126_12
  have hr := e_1126_12
  linear_combination hr

theorem publicBatchWrapper86_f18780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 55) = a (.wire 67 55) * a (.virt 13186) := by
  have c69465 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69466 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69467 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_13
  simp only [← c69465, ← c69466, ← c69467] at e_1126_13
  have hr := e_1126_13
  linear_combination hr

theorem publicBatchWrapper86_f18781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 59) = a (.wire 67 55) * a (.virt 13187) := by
  have c69468 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69469 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69470 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_14
  simp only [← c69468, ← c69469, ← c69470] at e_1126_14
  have hr := e_1126_14
  linear_combination hr

theorem publicBatchWrapper86_f18782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 63) = a (.wire 67 55) * a (.virt 13188) := by
  have c69471 := (publicBatchWrapper86_copies2170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69472 := (publicBatchWrapper86_copies2171 a h).1
  have c69473 := (publicBatchWrapper86_copies2171 a h).2.1
  have e_1126_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_15
  simp only [← c69471, ← c69472, ← c69473] at e_1126_15
  have hr := e_1126_15
  linear_combination hr

theorem publicBatchWrapper86_f18783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 67) = a (.wire 67 55) * a (.virt 13189) := by
  have c69474 := (publicBatchWrapper86_copies2171 a h).2.2.1
  have c69475 := (publicBatchWrapper86_copies2171 a h).2.2.2.1
  have c69476 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.1
  have e_1126_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_16
  simp only [← c69474, ← c69475, ← c69476] at e_1126_16
  have hr := e_1126_16
  linear_combination hr

theorem publicBatchWrapper86_f18784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 71) = a (.wire 67 55) * a (.virt 13190) := by
  have c69477 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.1
  have c69478 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.1
  have c69479 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.1
  have e_1126_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_17
  simp only [← c69477, ← c69478, ← c69479] at e_1126_17
  have hr := e_1126_17
  linear_combination hr

theorem publicBatchWrapper86_f18785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 75) = a (.wire 67 55) * a (.virt 13191) := by
  have c69480 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.1
  have c69481 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.1
  have c69482 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1126_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_18
  simp only [← c69480, ← c69481, ← c69482] at e_1126_18
  have hr := e_1126_18
  linear_combination hr

theorem publicBatchWrapper86_f18786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1126 79) = a (.wire 67 55) * a (.virt 13192) := by
  have c69483 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69484 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69485 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1126_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1126_19
  simp only [← c69483, ← c69484, ← c69485] at e_1126_19
  have hr := e_1126_19
  linear_combination hr

theorem publicBatchWrapper86_f18787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 3) = a (.wire 67 55) * a (.virt 13193) := by
  have c69486 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69487 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69488 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_0
  simp only [← c69486, ← c69487, ← c69488] at e_1127_0
  have hr := e_1127_0
  linear_combination hr

theorem publicBatchWrapper86_f18788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 7) = a (.wire 67 55) * a (.virt 13194) := by
  have c69489 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69490 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69491 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_1
  simp only [← c69489, ← c69490, ← c69491] at e_1127_1
  have hr := e_1127_1
  linear_combination hr

theorem publicBatchWrapper86_f18789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 11) = a (.wire 67 55) * a (.virt 13195) := by
  have c69492 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69493 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69494 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_2
  simp only [← c69492, ← c69493, ← c69494] at e_1127_2
  have hr := e_1127_2
  linear_combination hr

theorem publicBatchWrapper86_f18790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 15) = a (.wire 67 55) * a (.virt 13196) := by
  have c69495 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69496 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69497 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_3
  simp only [← c69495, ← c69496, ← c69497] at e_1127_3
  have hr := e_1127_3
  linear_combination hr

theorem publicBatchWrapper86_f18791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 19) = a (.wire 67 55) * a (.virt 13197) := by
  have c69498 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69499 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69500 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_4
  simp only [← c69498, ← c69499, ← c69500] at e_1127_4
  have hr := e_1127_4
  linear_combination hr

theorem publicBatchWrapper86_f18792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 23) = a (.wire 67 55) * a (.virt 13198) := by
  have c69501 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69502 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69503 := (publicBatchWrapper86_copies2171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1127_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_5
  simp only [← c69501, ← c69502, ← c69503] at e_1127_5
  have hr := e_1127_5
  linear_combination hr

theorem publicBatchWrapper86_f18793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 27) = a (.wire 67 55) * a (.virt 13199) := by
  have c69504 := (publicBatchWrapper86_copies2172 a h).1
  have c69505 := (publicBatchWrapper86_copies2172 a h).2.1
  have c69506 := (publicBatchWrapper86_copies2172 a h).2.2.1
  have e_1127_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_6
  simp only [← c69504, ← c69505, ← c69506] at e_1127_6
  have hr := e_1127_6
  linear_combination hr

theorem publicBatchWrapper86_f18794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 31) = a (.wire 67 55) * a (.virt 13200) := by
  have c69507 := (publicBatchWrapper86_copies2172 a h).2.2.2.1
  have c69508 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.1
  have c69509 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.1
  have e_1127_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_7
  simp only [← c69507, ← c69508, ← c69509] at e_1127_7
  have hr := e_1127_7
  linear_combination hr

theorem publicBatchWrapper86_f18795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 35) = a (.wire 67 55) * a (.virt 13201) := by
  have c69510 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.1
  have c69511 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.1
  have c69512 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.1
  have e_1127_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_8
  simp only [← c69510, ← c69511, ← c69512] at e_1127_8
  have hr := e_1127_8
  linear_combination hr

theorem publicBatchWrapper86_f18796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 39) = a (.wire 69 11) * a (.virt 13370) := by
  have c69513 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.1
  have c69514 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69515 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_9
  simp only [← c69513, ← c69514, ← c69515] at e_1127_9
  have hr := e_1127_9
  linear_combination hr

theorem publicBatchWrapper86_f18797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 43) = a (.wire 69 11) * a (.virt 13371) := by
  have c69516 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69517 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69518 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_10
  simp only [← c69516, ← c69517, ← c69518] at e_1127_10
  have hr := e_1127_10
  linear_combination hr

theorem publicBatchWrapper86_f18798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 47) = a (.wire 69 11) * a (.virt 13372) := by
  have c69519 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69520 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69521 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_11
  simp only [← c69519, ← c69520, ← c69521] at e_1127_11
  have hr := e_1127_11
  linear_combination hr

theorem publicBatchWrapper86_f18799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 51) = a (.wire 69 11) * a (.virt 13373) := by
  have c69522 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69523 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69524 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_12
  simp only [← c69522, ← c69523, ← c69524] at e_1127_12
  have hr := e_1127_12
  linear_combination hr

theorem publicBatchWrapper86_f18800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 55) = a (.wire 69 11) * a (.virt 13374) := by
  have c69525 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69526 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69527 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_13
  simp only [← c69525, ← c69526, ← c69527] at e_1127_13
  have hr := e_1127_13
  linear_combination hr

theorem publicBatchWrapper86_f18801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 59) = a (.wire 69 11) * a (.virt 13375) := by
  have c69528 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69529 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69530 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_14
  simp only [← c69528, ← c69529, ← c69530] at e_1127_14
  have hr := e_1127_14
  linear_combination hr

theorem publicBatchWrapper86_f18802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 63) = a (.wire 69 11) * a (.virt 13376) := by
  have c69531 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69532 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69533 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1127_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_15
  simp only [← c69531, ← c69532, ← c69533] at e_1127_15
  have hr := e_1127_15
  linear_combination hr

theorem publicBatchWrapper86_f18803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 67) = a (.wire 69 11) * a (.virt 13377) := by
  have c69534 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69535 := (publicBatchWrapper86_copies2172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69536 := (publicBatchWrapper86_copies2173 a h).1
  have e_1127_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_16
  simp only [← c69534, ← c69535, ← c69536] at e_1127_16
  have hr := e_1127_16
  linear_combination hr

theorem publicBatchWrapper86_f18804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 71) = a (.wire 69 11) * a (.virt 13378) := by
  have c69537 := (publicBatchWrapper86_copies2173 a h).2.1
  have c69538 := (publicBatchWrapper86_copies2173 a h).2.2.1
  have c69539 := (publicBatchWrapper86_copies2173 a h).2.2.2.1
  have e_1127_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_17
  simp only [← c69537, ← c69538, ← c69539] at e_1127_17
  have hr := e_1127_17
  linear_combination hr

theorem publicBatchWrapper86_f18805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 75) = a (.wire 69 11) * a (.virt 13379) := by
  have c69540 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.1
  have c69541 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.1
  have c69542 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.1
  have e_1127_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_18
  simp only [← c69540, ← c69541, ← c69542] at e_1127_18
  have hr := e_1127_18
  linear_combination hr

theorem publicBatchWrapper86_f18806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1127 79) = a (.wire 69 11) * a (.virt 13380) := by
  have c69543 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.1
  have c69544 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.1
  have c69545 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.1
  have e_1127_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1127_19
  simp only [← c69543, ← c69544, ← c69545] at e_1127_19
  have hr := e_1127_19
  linear_combination hr

theorem publicBatchWrapper86_f18807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 3) = a (.wire 69 11) * a (.virt 13381) := by
  have c69546 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.1
  have c69547 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69548 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_0
  simp only [← c69546, ← c69547, ← c69548] at e_1128_0
  have hr := e_1128_0
  linear_combination hr

theorem publicBatchWrapper86_f18808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 7) = a (.wire 69 11) * a (.virt 13382) := by
  have c69549 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69550 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69551 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_1
  simp only [← c69549, ← c69550, ← c69551] at e_1128_1
  have hr := e_1128_1
  linear_combination hr

theorem publicBatchWrapper86_f18809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 11) = a (.wire 69 11) * a (.virt 13383) := by
  have c69552 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69553 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69554 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_2
  simp only [← c69552, ← c69553, ← c69554] at e_1128_2
  have hr := e_1128_2
  linear_combination hr

theorem publicBatchWrapper86_f18810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 15) = a (.wire 69 11) * a (.virt 13384) := by
  have c69555 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69556 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69557 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_3
  simp only [← c69555, ← c69556, ← c69557] at e_1128_3
  have hr := e_1128_3
  linear_combination hr

theorem publicBatchWrapper86_f18811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 19) = a (.wire 69 11) * a (.virt 13385) := by
  have c69558 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69559 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69560 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_4
  simp only [← c69558, ← c69559, ← c69560] at e_1128_4
  have hr := e_1128_4
  linear_combination hr

theorem publicBatchWrapper86_f18812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 23) = a (.wire 69 11) * a (.virt 13386) := by
  have c69561 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69562 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69563 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_5
  simp only [← c69561, ← c69562, ← c69563] at e_1128_5
  have hr := e_1128_5
  linear_combination hr

theorem publicBatchWrapper86_f18813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 27) = a (.wire 69 11) * a (.virt 13387) := by
  have c69564 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69565 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69566 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_6
  simp only [← c69564, ← c69565, ← c69566] at e_1128_6
  have hr := e_1128_6
  linear_combination hr

theorem publicBatchWrapper86_f18814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 31) = a (.wire 69 11) * a (.virt 13388) := by
  have c69567 := (publicBatchWrapper86_copies2173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c69568 := (publicBatchWrapper86_copies2174 a h).1
  have c69569 := (publicBatchWrapper86_copies2174 a h).2.1
  have e_1128_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_7
  simp only [← c69567, ← c69568, ← c69569] at e_1128_7
  have hr := e_1128_7
  linear_combination hr

theorem publicBatchWrapper86_f18815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 35) = a (.wire 69 11) * a (.virt 13389) := by
  have c69570 := (publicBatchWrapper86_copies2174 a h).2.2.1
  have c69571 := (publicBatchWrapper86_copies2174 a h).2.2.2.1
  have c69572 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.1
  have e_1128_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_8
  simp only [← c69570, ← c69571, ← c69572] at e_1128_8
  have hr := e_1128_8
  linear_combination hr

theorem publicBatchWrapper86_f18816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 39) = a (.wire 69 11) * a (.virt 13390) := by
  have c69573 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.1
  have c69574 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.1
  have c69575 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.1
  have e_1128_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_9
  simp only [← c69573, ← c69574, ← c69575] at e_1128_9
  have hr := e_1128_9
  linear_combination hr

theorem publicBatchWrapper86_f18817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 43) = a (.wire 69 11) * a (.virt 13391) := by
  have c69576 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.1
  have c69577 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.1
  have c69578 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1128_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_10
  simp only [← c69576, ← c69577, ← c69578] at e_1128_10
  have hr := e_1128_10
  linear_combination hr

theorem publicBatchWrapper86_f18818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 47) = a (.wire 69 11) * a (.virt 13392) := by
  have c69579 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c69580 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69581 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_11
  simp only [← c69579, ← c69580, ← c69581] at e_1128_11
  have hr := e_1128_11
  linear_combination hr

theorem publicBatchWrapper86_f18819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 51) = a (.wire 69 11) * a (.virt 13393) := by
  have c69582 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69583 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69584 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_12
  simp only [← c69582, ← c69583, ← c69584] at e_1128_12
  have hr := e_1128_12
  linear_combination hr

theorem publicBatchWrapper86_f18820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 55) = a (.wire 69 11) * a (.virt 13394) := by
  have c69585 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69586 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69587 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_13
  simp only [← c69585, ← c69586, ← c69587] at e_1128_13
  have hr := e_1128_13
  linear_combination hr

theorem publicBatchWrapper86_f18821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 59) = a (.wire 69 11) * a (.virt 13395) := by
  have c69588 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69589 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69590 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_14
  simp only [← c69588, ← c69589, ← c69590] at e_1128_14
  have hr := e_1128_14
  linear_combination hr

theorem publicBatchWrapper86_f18822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 63) = a (.wire 69 11) * a (.virt 13396) := by
  have c69591 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69592 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69593 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_15
  simp only [← c69591, ← c69592, ← c69593] at e_1128_15
  have hr := e_1128_15
  linear_combination hr

theorem publicBatchWrapper86_f18823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 67) = a (.wire 69 11) * a (.virt 13397) := by
  have c69594 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69595 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69596 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1128_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_16
  simp only [← c69594, ← c69595, ← c69596] at e_1128_16
  have hr := e_1128_16
  linear_combination hr

theorem publicBatchWrapper86_f18824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 71) = a (.wire 69 11) * a (.virt 13398) := by
  have c69597 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69598 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c69599 := (publicBatchWrapper86_copies2174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1128_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_17
  simp only [← c69597, ← c69598, ← c69599] at e_1128_17
  have hr := e_1128_17
  linear_combination hr

theorem publicBatchWrapper86_f18825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1128 75) = a (.wire 69 11) * a (.virt 13399) := by
  have c69600 := (publicBatchWrapper86_copies2175 a h).1
  have c69601 := (publicBatchWrapper86_copies2175 a h).2.1
  have c69602 := (publicBatchWrapper86_copies2175 a h).2.2.1
  have e_1128_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1128_18
  simp only [← c69600, ← c69601, ← c69602] at e_1128_18
  have hr := e_1128_18
  linear_combination hr

end Plonky2Spec.Generated
