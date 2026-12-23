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

theorem publicBatchWrapper86_f18711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 35) = a (.wire 72 31) * a (.virt 14370) := by
  have c58527 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58528 := (publicBatchWrapper86_copies1829 a h).1
  have c58529 := (publicBatchWrapper86_copies1829 a h).2.1
  have e_953_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_8
  simp only [← c58527, ← c58528, ← c58529] at e_953_8
  have hr := e_953_8
  linear_combination hr

theorem publicBatchWrapper86_f18712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 39) = a (.wire 72 31) * a (.virt 14371) := by
  have c58530 := (publicBatchWrapper86_copies1829 a h).2.2.1
  have c58531 := (publicBatchWrapper86_copies1829 a h).2.2.2.1
  have c58532 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.1
  have e_953_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_9
  simp only [← c58530, ← c58531, ← c58532] at e_953_9
  have hr := e_953_9
  linear_combination hr

theorem publicBatchWrapper86_f18713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 43) = a (.wire 72 31) * a (.virt 14372) := by
  have c58533 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.1
  have c58534 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.1
  have c58535 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.1
  have e_953_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_10
  simp only [← c58533, ← c58534, ← c58535] at e_953_10
  have hr := e_953_10
  linear_combination hr

theorem publicBatchWrapper86_f18714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 47) = a (.wire 72 31) * a (.virt 14373) := by
  have c58536 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.1
  have c58537 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.1
  have c58538 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_953_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_11
  simp only [← c58536, ← c58537, ← c58538] at e_953_11
  have hr := e_953_11
  linear_combination hr

theorem publicBatchWrapper86_f18715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 51) = a (.wire 72 31) * a (.virt 14374) := by
  have c58539 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58540 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58541 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_12
  simp only [← c58539, ← c58540, ← c58541] at e_953_12
  have hr := e_953_12
  linear_combination hr

theorem publicBatchWrapper86_f18716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 55) = a (.wire 72 31) * a (.virt 14375) := by
  have c58542 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58543 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58544 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_13
  simp only [← c58542, ← c58543, ← c58544] at e_953_13
  have hr := e_953_13
  linear_combination hr

theorem publicBatchWrapper86_f18717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 59) = a (.wire 72 31) * a (.virt 14376) := by
  have c58545 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58546 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58547 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_14
  simp only [← c58545, ← c58546, ← c58547] at e_953_14
  have hr := e_953_14
  linear_combination hr

theorem publicBatchWrapper86_f18718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 63) = a (.wire 72 31) * a (.virt 14377) := by
  have c58548 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58549 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58550 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_15
  simp only [← c58548, ← c58549, ← c58550] at e_953_15
  have hr := e_953_15
  linear_combination hr

theorem publicBatchWrapper86_f18719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 67) = a (.wire 72 31) * a (.virt 14378) := by
  have c58551 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58552 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58553 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_16
  simp only [← c58551, ← c58552, ← c58553] at e_953_16
  have hr := e_953_16
  linear_combination hr

theorem publicBatchWrapper86_f18720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 71) = a (.wire 72 31) * a (.virt 14379) := by
  have c58554 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58555 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58556 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_17
  simp only [← c58554, ← c58555, ← c58556] at e_953_17
  have hr := e_953_17
  linear_combination hr

theorem publicBatchWrapper86_f18721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 75) = a (.wire 72 31) * a (.virt 14380) := by
  have c58557 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58558 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58559 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_953_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_18
  simp only [← c58557, ← c58558, ← c58559] at e_953_18
  have hr := e_953_18
  linear_combination hr

theorem publicBatchWrapper86_f18722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 79) = a (.wire 72 31) * a (.virt 14381) := by
  have c58560 := (publicBatchWrapper86_copies1830 a h).1
  have c58561 := (publicBatchWrapper86_copies1830 a h).2.1
  have c58562 := (publicBatchWrapper86_copies1830 a h).2.2.1
  have e_953_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_19
  simp only [← c58560, ← c58561, ← c58562] at e_953_19
  have hr := e_953_19
  linear_combination hr

theorem publicBatchWrapper86_f18723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 3) = a (.wire 72 31) * a (.virt 14382) := by
  have c58563 := (publicBatchWrapper86_copies1830 a h).2.2.2.1
  have c58564 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.1
  have c58565 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.1
  have e_954_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_0
  simp only [← c58563, ← c58564, ← c58565] at e_954_0
  have hr := e_954_0
  linear_combination hr

theorem publicBatchWrapper86_f18724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 7) = a (.wire 72 31) * a (.virt 14383) := by
  have c58566 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.1
  have c58567 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.1
  have c58568 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.1
  have e_954_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_1
  simp only [← c58566, ← c58567, ← c58568] at e_954_1
  have hr := e_954_1
  linear_combination hr

theorem publicBatchWrapper86_f18725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 11) = a (.wire 72 31) * a (.virt 14384) := by
  have c58569 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.1
  have c58570 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58571 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_2
  simp only [← c58569, ← c58570, ← c58571] at e_954_2
  have hr := e_954_2
  linear_combination hr

theorem publicBatchWrapper86_f18726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 15) = a (.wire 72 31) * a (.virt 14385) := by
  have c58572 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58573 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58574 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_3
  simp only [← c58572, ← c58573, ← c58574] at e_954_3
  have hr := e_954_3
  linear_combination hr

theorem publicBatchWrapper86_f18727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 19) = a (.wire 72 31) * a (.virt 14386) := by
  have c58575 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58576 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58577 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_4
  simp only [← c58575, ← c58576, ← c58577] at e_954_4
  have hr := e_954_4
  linear_combination hr

theorem publicBatchWrapper86_f18728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 23) = a (.wire 72 31) * a (.virt 14387) := by
  have c58578 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58579 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58580 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_5
  simp only [← c58578, ← c58579, ← c58580] at e_954_5
  have hr := e_954_5
  linear_combination hr

theorem publicBatchWrapper86_f18729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 27) = a (.wire 72 31) * a (.virt 14388) := by
  have c58581 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58582 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58583 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_6
  simp only [← c58581, ← c58582, ← c58583] at e_954_6
  have hr := e_954_6
  linear_combination hr

theorem publicBatchWrapper86_f18730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 31) = a (.wire 72 31) * a (.virt 14389) := by
  have c58584 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58585 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58586 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_7
  simp only [← c58584, ← c58585, ← c58586] at e_954_7
  have hr := e_954_7
  linear_combination hr

theorem publicBatchWrapper86_f18731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 35) = a (.wire 72 31) * a (.virt 14390) := by
  have c58587 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58588 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58589 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_8
  simp only [← c58587, ← c58588, ← c58589] at e_954_8
  have hr := e_954_8
  linear_combination hr

theorem publicBatchWrapper86_f18732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 39) = a (.wire 72 31) * a (.virt 14391) := by
  have c58590 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58591 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58592 := (publicBatchWrapper86_copies1831 a h).1
  have e_954_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_9
  simp only [← c58590, ← c58591, ← c58592] at e_954_9
  have hr := e_954_9
  linear_combination hr

theorem publicBatchWrapper86_f18733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 43) = a (.wire 72 31) * a (.virt 14392) := by
  have c58593 := (publicBatchWrapper86_copies1831 a h).2.1
  have c58594 := (publicBatchWrapper86_copies1831 a h).2.2.1
  have c58595 := (publicBatchWrapper86_copies1831 a h).2.2.2.1
  have e_954_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_10
  simp only [← c58593, ← c58594, ← c58595] at e_954_10
  have hr := e_954_10
  linear_combination hr

theorem publicBatchWrapper86_f18734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 47) = a (.wire 72 31) * a (.virt 14393) := by
  have c58596 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.1
  have c58597 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.1
  have c58598 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.1
  have e_954_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_11
  simp only [← c58596, ← c58597, ← c58598] at e_954_11
  have hr := e_954_11
  linear_combination hr

theorem publicBatchWrapper86_f18735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 51) = a (.wire 72 31) * a (.virt 14394) := by
  have c58599 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.1
  have c58600 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.1
  have c58601 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.1
  have e_954_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_12
  simp only [← c58599, ← c58600, ← c58601] at e_954_12
  have hr := e_954_12
  linear_combination hr

theorem publicBatchWrapper86_f18736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 55) = a (.wire 72 31) * a (.virt 14395) := by
  have c58602 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58603 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58604 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_13
  simp only [← c58602, ← c58603, ← c58604] at e_954_13
  have hr := e_954_13
  linear_combination hr

theorem publicBatchWrapper86_f18737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 59) = a (.wire 72 31) * a (.virt 14396) := by
  have c58605 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58606 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58607 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_14
  simp only [← c58605, ← c58606, ← c58607] at e_954_14
  have hr := e_954_14
  linear_combination hr

theorem publicBatchWrapper86_f18738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 63) = a (.wire 72 31) * a (.virt 14397) := by
  have c58608 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58609 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58610 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_15
  simp only [← c58608, ← c58609, ← c58610] at e_954_15
  have hr := e_954_15
  linear_combination hr

theorem publicBatchWrapper86_f18739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 67) = a (.wire 72 31) * a (.virt 14398) := by
  have c58611 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58612 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58613 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_16
  simp only [← c58611, ← c58612, ← c58613] at e_954_16
  have hr := e_954_16
  linear_combination hr

theorem publicBatchWrapper86_f18740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 71) = a (.wire 72 31) * a (.virt 14399) := by
  have c58614 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58615 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58616 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_17
  simp only [← c58614, ← c58615, ← c58616] at e_954_17
  have hr := e_954_17
  linear_combination hr

theorem publicBatchWrapper86_f18741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 75) = a (.wire 72 31) * a (.virt 14400) := by
  have c58617 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58618 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58619 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_18
  simp only [← c58617, ← c58618, ← c58619] at e_954_18
  have hr := e_954_18
  linear_combination hr

theorem publicBatchWrapper86_f18742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 79) = a (.wire 72 31) * a (.virt 14401) := by
  have c58620 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58621 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58622 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_19
  simp only [← c58620, ← c58621, ← c58622] at e_954_19
  have hr := e_954_19
  linear_combination hr

theorem publicBatchWrapper86_f18743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 3) = a (.wire 72 67) * a (.virt 14570) := by
  have c58623 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58624 := (publicBatchWrapper86_copies1832 a h).1
  have c58625 := (publicBatchWrapper86_copies1832 a h).2.1
  have e_955_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_0
  simp only [← c58623, ← c58624, ← c58625] at e_955_0
  have hr := e_955_0
  linear_combination hr

theorem publicBatchWrapper86_f18744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 7) = a (.wire 72 67) * a (.virt 14571) := by
  have c58626 := (publicBatchWrapper86_copies1832 a h).2.2.1
  have c58627 := (publicBatchWrapper86_copies1832 a h).2.2.2.1
  have c58628 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.1
  have e_955_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_1
  simp only [← c58626, ← c58627, ← c58628] at e_955_1
  have hr := e_955_1
  linear_combination hr

theorem publicBatchWrapper86_f18745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 11) = a (.wire 72 67) * a (.virt 14572) := by
  have c58629 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.1
  have c58630 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.1
  have c58631 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.1
  have e_955_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_2
  simp only [← c58629, ← c58630, ← c58631] at e_955_2
  have hr := e_955_2
  linear_combination hr

theorem publicBatchWrapper86_f18746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 15) = a (.wire 72 67) * a (.virt 14573) := by
  have c58632 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.1
  have c58633 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.1
  have c58634 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_955_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_3
  simp only [← c58632, ← c58633, ← c58634] at e_955_3
  have hr := e_955_3
  linear_combination hr

theorem publicBatchWrapper86_f18747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 19) = a (.wire 72 67) * a (.virt 14574) := by
  have c58635 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58636 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58637 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_4
  simp only [← c58635, ← c58636, ← c58637] at e_955_4
  have hr := e_955_4
  linear_combination hr

theorem publicBatchWrapper86_f18748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 23) = a (.wire 72 67) * a (.virt 14575) := by
  have c58638 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58639 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58640 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_5
  simp only [← c58638, ← c58639, ← c58640] at e_955_5
  have hr := e_955_5
  linear_combination hr

theorem publicBatchWrapper86_f18749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 27) = a (.wire 72 67) * a (.virt 14576) := by
  have c58641 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58642 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58643 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_6
  simp only [← c58641, ← c58642, ← c58643] at e_955_6
  have hr := e_955_6
  linear_combination hr

theorem publicBatchWrapper86_f18750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 31) = a (.wire 72 67) * a (.virt 14577) := by
  have c58644 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58645 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58646 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_7
  simp only [← c58644, ← c58645, ← c58646] at e_955_7
  have hr := e_955_7
  linear_combination hr

theorem publicBatchWrapper86_f18751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 35) = a (.wire 72 67) * a (.virt 14578) := by
  have c58647 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58648 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58649 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_8
  simp only [← c58647, ← c58648, ← c58649] at e_955_8
  have hr := e_955_8
  linear_combination hr

theorem publicBatchWrapper86_f18752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 39) = a (.wire 72 67) * a (.virt 14579) := by
  have c58650 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58651 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58652 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_9
  simp only [← c58650, ← c58651, ← c58652] at e_955_9
  have hr := e_955_9
  linear_combination hr

theorem publicBatchWrapper86_f18753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 43) = a (.wire 72 67) * a (.virt 14580) := by
  have c58653 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58654 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58655 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_955_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_10
  simp only [← c58653, ← c58654, ← c58655] at e_955_10
  have hr := e_955_10
  linear_combination hr

theorem publicBatchWrapper86_f18754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 47) = a (.wire 72 67) * a (.virt 14581) := by
  have c58656 := (publicBatchWrapper86_copies1833 a h).1
  have c58657 := (publicBatchWrapper86_copies1833 a h).2.1
  have c58658 := (publicBatchWrapper86_copies1833 a h).2.2.1
  have e_955_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_11
  simp only [← c58656, ← c58657, ← c58658] at e_955_11
  have hr := e_955_11
  linear_combination hr

theorem publicBatchWrapper86_f18755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 51) = a (.wire 72 67) * a (.virt 14582) := by
  have c58659 := (publicBatchWrapper86_copies1833 a h).2.2.2.1
  have c58660 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.1
  have c58661 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.1
  have e_955_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_12
  simp only [← c58659, ← c58660, ← c58661] at e_955_12
  have hr := e_955_12
  linear_combination hr

theorem publicBatchWrapper86_f18756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 55) = a (.wire 72 67) * a (.virt 14583) := by
  have c58662 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.1
  have c58663 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.1
  have c58664 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.1
  have e_955_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_13
  simp only [← c58662, ← c58663, ← c58664] at e_955_13
  have hr := e_955_13
  linear_combination hr

theorem publicBatchWrapper86_f18757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 59) = a (.wire 72 67) * a (.virt 14584) := by
  have c58665 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.1
  have c58666 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58667 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_14
  simp only [← c58665, ← c58666, ← c58667] at e_955_14
  have hr := e_955_14
  linear_combination hr

theorem publicBatchWrapper86_f18758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 63) = a (.wire 72 67) * a (.virt 14585) := by
  have c58668 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58669 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58670 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_15
  simp only [← c58668, ← c58669, ← c58670] at e_955_15
  have hr := e_955_15
  linear_combination hr

theorem publicBatchWrapper86_f18759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 67) = a (.wire 72 67) * a (.virt 14586) := by
  have c58671 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58672 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58673 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_16
  simp only [← c58671, ← c58672, ← c58673] at e_955_16
  have hr := e_955_16
  linear_combination hr

theorem publicBatchWrapper86_f18760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 71) = a (.wire 72 67) * a (.virt 14587) := by
  have c58674 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58675 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58676 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_17
  simp only [← c58674, ← c58675, ← c58676] at e_955_17
  have hr := e_955_17
  linear_combination hr

theorem publicBatchWrapper86_f18761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 75) = a (.wire 72 67) * a (.virt 14588) := by
  have c58677 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58678 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58679 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_18
  simp only [← c58677, ← c58678, ← c58679] at e_955_18
  have hr := e_955_18
  linear_combination hr

theorem publicBatchWrapper86_f18762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 79) = a (.wire 72 67) * a (.virt 14589) := by
  have c58680 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58681 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58682 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_19
  simp only [← c58680, ← c58681, ← c58682] at e_955_19
  have hr := e_955_19
  linear_combination hr

theorem publicBatchWrapper86_f18763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 3) = a (.wire 72 67) * a (.virt 14590) := by
  have c58683 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58684 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58685 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_0
  simp only [← c58683, ← c58684, ← c58685] at e_956_0
  have hr := e_956_0
  linear_combination hr

theorem publicBatchWrapper86_f18764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 7) = a (.wire 72 67) * a (.virt 14591) := by
  have c58686 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58687 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58688 := (publicBatchWrapper86_copies1834 a h).1
  have e_956_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_1
  simp only [← c58686, ← c58687, ← c58688] at e_956_1
  have hr := e_956_1
  linear_combination hr

theorem publicBatchWrapper86_f18765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 11) = a (.wire 72 67) * a (.virt 14592) := by
  have c58689 := (publicBatchWrapper86_copies1834 a h).2.1
  have c58690 := (publicBatchWrapper86_copies1834 a h).2.2.1
  have c58691 := (publicBatchWrapper86_copies1834 a h).2.2.2.1
  have e_956_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_2
  simp only [← c58689, ← c58690, ← c58691] at e_956_2
  have hr := e_956_2
  linear_combination hr

theorem publicBatchWrapper86_f18766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 15) = a (.wire 72 67) * a (.virt 14593) := by
  have c58692 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.1
  have c58693 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.1
  have c58694 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.1
  have e_956_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_3
  simp only [← c58692, ← c58693, ← c58694] at e_956_3
  have hr := e_956_3
  linear_combination hr

theorem publicBatchWrapper86_f18767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 19) = a (.wire 72 67) * a (.virt 14594) := by
  have c58695 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.1
  have c58696 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.1
  have c58697 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.1
  have e_956_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_4
  simp only [← c58695, ← c58696, ← c58697] at e_956_4
  have hr := e_956_4
  linear_combination hr

theorem publicBatchWrapper86_f18768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 23) = a (.wire 72 67) * a (.virt 14595) := by
  have c58698 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58699 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58700 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_5
  simp only [← c58698, ← c58699, ← c58700] at e_956_5
  have hr := e_956_5
  linear_combination hr

theorem publicBatchWrapper86_f18769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 27) = a (.wire 72 67) * a (.virt 14596) := by
  have c58701 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58702 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58703 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_6
  simp only [← c58701, ← c58702, ← c58703] at e_956_6
  have hr := e_956_6
  linear_combination hr

theorem publicBatchWrapper86_f18770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 31) = a (.wire 72 67) * a (.virt 14597) := by
  have c58704 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58705 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58706 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_7
  simp only [← c58704, ← c58705, ← c58706] at e_956_7
  have hr := e_956_7
  linear_combination hr

theorem publicBatchWrapper86_f18771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 35) = a (.wire 72 67) * a (.virt 14598) := by
  have c58707 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58708 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58709 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_8
  simp only [← c58707, ← c58708, ← c58709] at e_956_8
  have hr := e_956_8
  linear_combination hr

theorem publicBatchWrapper86_f18772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 39) = a (.wire 72 67) * a (.virt 14599) := by
  have c58710 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58711 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58712 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_9
  simp only [← c58710, ← c58711, ← c58712] at e_956_9
  have hr := e_956_9
  linear_combination hr

theorem publicBatchWrapper86_f18773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 43) = a (.wire 72 67) * a (.virt 14600) := by
  have c58713 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58714 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58715 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_10
  simp only [← c58713, ← c58714, ← c58715] at e_956_10
  have hr := e_956_10
  linear_combination hr

theorem publicBatchWrapper86_f18774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 47) = a (.wire 72 67) * a (.virt 14601) := by
  have c58716 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58717 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58718 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_11
  simp only [← c58716, ← c58717, ← c58718] at e_956_11
  have hr := e_956_11
  linear_combination hr

theorem publicBatchWrapper86_f18775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 51) = a (.wire 75 23) * a (.virt 14770) := by
  have c58719 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58720 := (publicBatchWrapper86_copies1835 a h).1
  have c58721 := (publicBatchWrapper86_copies1835 a h).2.1
  have e_956_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_12
  simp only [← c58719, ← c58720, ← c58721] at e_956_12
  have hr := e_956_12
  linear_combination hr

theorem publicBatchWrapper86_f18776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 55) = a (.wire 75 23) * a (.virt 14771) := by
  have c58722 := (publicBatchWrapper86_copies1835 a h).2.2.1
  have c58723 := (publicBatchWrapper86_copies1835 a h).2.2.2.1
  have c58724 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.1
  have e_956_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_13
  simp only [← c58722, ← c58723, ← c58724] at e_956_13
  have hr := e_956_13
  linear_combination hr

theorem publicBatchWrapper86_f18777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 59) = a (.wire 75 23) * a (.virt 14772) := by
  have c58725 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.1
  have c58726 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.1
  have c58727 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.1
  have e_956_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_14
  simp only [← c58725, ← c58726, ← c58727] at e_956_14
  have hr := e_956_14
  linear_combination hr

theorem publicBatchWrapper86_f18778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 63) = a (.wire 75 23) * a (.virt 14773) := by
  have c58728 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.1
  have c58729 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.1
  have c58730 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_956_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_15
  simp only [← c58728, ← c58729, ← c58730] at e_956_15
  have hr := e_956_15
  linear_combination hr

theorem publicBatchWrapper86_f18779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 67) = a (.wire 75 23) * a (.virt 14774) := by
  have c58731 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58732 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58733 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_16
  simp only [← c58731, ← c58732, ← c58733] at e_956_16
  have hr := e_956_16
  linear_combination hr

theorem publicBatchWrapper86_f18780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 71) = a (.wire 75 23) * a (.virt 14775) := by
  have c58734 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58735 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58736 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_17
  simp only [← c58734, ← c58735, ← c58736] at e_956_17
  have hr := e_956_17
  linear_combination hr

theorem publicBatchWrapper86_f18781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 75) = a (.wire 75 23) * a (.virt 14776) := by
  have c58737 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58738 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58739 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_18
  simp only [← c58737, ← c58738, ← c58739] at e_956_18
  have hr := e_956_18
  linear_combination hr

theorem publicBatchWrapper86_f18782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 79) = a (.wire 75 23) * a (.virt 14777) := by
  have c58740 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58741 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58742 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_19
  simp only [← c58740, ← c58741, ← c58742] at e_956_19
  have hr := e_956_19
  linear_combination hr

theorem publicBatchWrapper86_f18783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 3) = a (.wire 75 23) * a (.virt 14778) := by
  have c58743 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58744 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58745 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_0
  simp only [← c58743, ← c58744, ← c58745] at e_957_0
  have hr := e_957_0
  linear_combination hr

theorem publicBatchWrapper86_f18784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 7) = a (.wire 75 23) * a (.virt 14779) := by
  have c58746 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58747 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58748 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_1
  simp only [← c58746, ← c58747, ← c58748] at e_957_1
  have hr := e_957_1
  linear_combination hr

theorem publicBatchWrapper86_f18785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 11) = a (.wire 75 23) * a (.virt 14780) := by
  have c58749 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58750 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58751 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_957_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_2
  simp only [← c58749, ← c58750, ← c58751] at e_957_2
  have hr := e_957_2
  linear_combination hr

theorem publicBatchWrapper86_f18786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 15) = a (.wire 75 23) * a (.virt 14781) := by
  have c58752 := (publicBatchWrapper86_copies1836 a h).1
  have c58753 := (publicBatchWrapper86_copies1836 a h).2.1
  have c58754 := (publicBatchWrapper86_copies1836 a h).2.2.1
  have e_957_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_3
  simp only [← c58752, ← c58753, ← c58754] at e_957_3
  have hr := e_957_3
  linear_combination hr

theorem publicBatchWrapper86_f18787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 19) = a (.wire 75 23) * a (.virt 14782) := by
  have c58755 := (publicBatchWrapper86_copies1836 a h).2.2.2.1
  have c58756 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.1
  have c58757 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.1
  have e_957_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_4
  simp only [← c58755, ← c58756, ← c58757] at e_957_4
  have hr := e_957_4
  linear_combination hr

theorem publicBatchWrapper86_f18788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 23) = a (.wire 75 23) * a (.virt 14783) := by
  have c58758 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.1
  have c58759 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.1
  have c58760 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.1
  have e_957_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_5
  simp only [← c58758, ← c58759, ← c58760] at e_957_5
  have hr := e_957_5
  linear_combination hr

theorem publicBatchWrapper86_f18789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 27) = a (.wire 75 23) * a (.virt 14784) := by
  have c58761 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.1
  have c58762 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58763 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_6
  simp only [← c58761, ← c58762, ← c58763] at e_957_6
  have hr := e_957_6
  linear_combination hr

theorem publicBatchWrapper86_f18790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 31) = a (.wire 75 23) * a (.virt 14785) := by
  have c58764 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58765 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58766 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_7
  simp only [← c58764, ← c58765, ← c58766] at e_957_7
  have hr := e_957_7
  linear_combination hr

theorem publicBatchWrapper86_f18791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 35) = a (.wire 75 23) * a (.virt 14786) := by
  have c58767 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58768 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58769 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_8
  simp only [← c58767, ← c58768, ← c58769] at e_957_8
  have hr := e_957_8
  linear_combination hr

theorem publicBatchWrapper86_f18792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 39) = a (.wire 75 23) * a (.virt 14787) := by
  have c58770 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58771 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58772 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_9
  simp only [← c58770, ← c58771, ← c58772] at e_957_9
  have hr := e_957_9
  linear_combination hr

theorem publicBatchWrapper86_f18793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 43) = a (.wire 75 23) * a (.virt 14788) := by
  have c58773 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58774 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58775 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_10
  simp only [← c58773, ← c58774, ← c58775] at e_957_10
  have hr := e_957_10
  linear_combination hr

theorem publicBatchWrapper86_f18794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 47) = a (.wire 75 23) * a (.virt 14789) := by
  have c58776 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58777 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58778 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_11
  simp only [← c58776, ← c58777, ← c58778] at e_957_11
  have hr := e_957_11
  linear_combination hr

theorem publicBatchWrapper86_f18795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 51) = a (.wire 75 23) * a (.virt 14790) := by
  have c58779 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58780 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58781 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_12
  simp only [← c58779, ← c58780, ← c58781] at e_957_12
  have hr := e_957_12
  linear_combination hr

theorem publicBatchWrapper86_f18796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 55) = a (.wire 75 23) * a (.virt 14791) := by
  have c58782 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58783 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58784 := (publicBatchWrapper86_copies1837 a h).1
  have e_957_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_13
  simp only [← c58782, ← c58783, ← c58784] at e_957_13
  have hr := e_957_13
  linear_combination hr

theorem publicBatchWrapper86_f18797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 59) = a (.wire 75 23) * a (.virt 14792) := by
  have c58785 := (publicBatchWrapper86_copies1837 a h).2.1
  have c58786 := (publicBatchWrapper86_copies1837 a h).2.2.1
  have c58787 := (publicBatchWrapper86_copies1837 a h).2.2.2.1
  have e_957_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_14
  simp only [← c58785, ← c58786, ← c58787] at e_957_14
  have hr := e_957_14
  linear_combination hr

theorem publicBatchWrapper86_f18798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 63) = a (.wire 75 23) * a (.virt 14793) := by
  have c58788 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.1
  have c58789 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.1
  have c58790 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.1
  have e_957_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_15
  simp only [← c58788, ← c58789, ← c58790] at e_957_15
  have hr := e_957_15
  linear_combination hr

theorem publicBatchWrapper86_f18799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 67) = a (.wire 75 23) * a (.virt 14794) := by
  have c58791 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.1
  have c58792 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.1
  have c58793 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.1
  have e_957_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_16
  simp only [← c58791, ← c58792, ← c58793] at e_957_16
  have hr := e_957_16
  linear_combination hr

theorem publicBatchWrapper86_f18800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 71) = a (.wire 75 23) * a (.virt 14795) := by
  have c58794 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58795 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58796 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_17
  simp only [← c58794, ← c58795, ← c58796] at e_957_17
  have hr := e_957_17
  linear_combination hr

theorem publicBatchWrapper86_f18801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 75) = a (.wire 75 23) * a (.virt 14796) := by
  have c58797 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58798 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58799 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_18
  simp only [← c58797, ← c58798, ← c58799] at e_957_18
  have hr := e_957_18
  linear_combination hr

theorem publicBatchWrapper86_f18802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 79) = a (.wire 75 23) * a (.virt 14797) := by
  have c58800 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58801 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58802 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_19
  simp only [← c58800, ← c58801, ← c58802] at e_957_19
  have hr := e_957_19
  linear_combination hr

theorem publicBatchWrapper86_f18803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 3) = a (.wire 75 23) * a (.virt 14798) := by
  have c58803 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58804 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58805 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_0
  simp only [← c58803, ← c58804, ← c58805] at e_958_0
  have hr := e_958_0
  linear_combination hr

theorem publicBatchWrapper86_f18804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 7) = a (.wire 75 23) * a (.virt 14799) := by
  have c58806 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58807 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58808 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_1
  simp only [← c58806, ← c58807, ← c58808] at e_958_1
  have hr := e_958_1
  linear_combination hr

theorem publicBatchWrapper86_f18805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 11) = a (.wire 75 23) * a (.virt 14800) := by
  have c58809 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58810 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58811 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_2
  simp only [← c58809, ← c58810, ← c58811] at e_958_2
  have hr := e_958_2
  linear_combination hr

theorem publicBatchWrapper86_f18806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 15) = a (.wire 75 23) * a (.virt 14801) := by
  have c58812 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58813 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58814 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_3
  simp only [← c58812, ← c58813, ← c58814] at e_958_3
  have hr := e_958_3
  linear_combination hr

theorem publicBatchWrapper86_f18807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 19) = a (.wire 75 59) * a (.virt 14970) := by
  have c58815 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58816 := (publicBatchWrapper86_copies1838 a h).1
  have c58817 := (publicBatchWrapper86_copies1838 a h).2.1
  have e_958_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_4
  simp only [← c58815, ← c58816, ← c58817] at e_958_4
  have hr := e_958_4
  linear_combination hr

theorem publicBatchWrapper86_f18808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 23) = a (.wire 75 59) * a (.virt 14971) := by
  have c58818 := (publicBatchWrapper86_copies1838 a h).2.2.1
  have c58819 := (publicBatchWrapper86_copies1838 a h).2.2.2.1
  have c58820 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.1
  have e_958_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_5
  simp only [← c58818, ← c58819, ← c58820] at e_958_5
  have hr := e_958_5
  linear_combination hr

theorem publicBatchWrapper86_f18809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 27) = a (.wire 75 59) * a (.virt 14972) := by
  have c58821 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.1
  have c58822 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.1
  have c58823 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.1
  have e_958_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_6
  simp only [← c58821, ← c58822, ← c58823] at e_958_6
  have hr := e_958_6
  linear_combination hr

theorem publicBatchWrapper86_f18810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 31) = a (.wire 75 59) * a (.virt 14973) := by
  have c58824 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.1
  have c58825 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.1
  have c58826 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_958_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_7
  simp only [← c58824, ← c58825, ← c58826] at e_958_7
  have hr := e_958_7
  linear_combination hr

theorem publicBatchWrapper86_f18811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 35) = a (.wire 75 59) * a (.virt 14974) := by
  have c58827 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58828 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58829 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_8
  simp only [← c58827, ← c58828, ← c58829] at e_958_8
  have hr := e_958_8
  linear_combination hr

theorem publicBatchWrapper86_f18812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 39) = a (.wire 75 59) * a (.virt 14975) := by
  have c58830 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58831 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58832 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_9
  simp only [← c58830, ← c58831, ← c58832] at e_958_9
  have hr := e_958_9
  linear_combination hr

theorem publicBatchWrapper86_f18813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 43) = a (.wire 75 59) * a (.virt 14976) := by
  have c58833 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58834 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58835 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_10
  simp only [← c58833, ← c58834, ← c58835] at e_958_10
  have hr := e_958_10
  linear_combination hr

theorem publicBatchWrapper86_f18814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 47) = a (.wire 75 59) * a (.virt 14977) := by
  have c58836 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58837 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58838 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_11
  simp only [← c58836, ← c58837, ← c58838] at e_958_11
  have hr := e_958_11
  linear_combination hr

theorem publicBatchWrapper86_f18815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 51) = a (.wire 75 59) * a (.virt 14978) := by
  have c58839 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58840 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58841 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_12
  simp only [← c58839, ← c58840, ← c58841] at e_958_12
  have hr := e_958_12
  linear_combination hr

theorem publicBatchWrapper86_f18816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 55) = a (.wire 75 59) * a (.virt 14979) := by
  have c58842 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58843 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58844 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_13
  simp only [← c58842, ← c58843, ← c58844] at e_958_13
  have hr := e_958_13
  linear_combination hr

theorem publicBatchWrapper86_f18817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 59) = a (.wire 75 59) * a (.virt 14980) := by
  have c58845 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58846 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58847 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_958_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_14
  simp only [← c58845, ← c58846, ← c58847] at e_958_14
  have hr := e_958_14
  linear_combination hr

theorem publicBatchWrapper86_f18818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 63) = a (.wire 75 59) * a (.virt 14981) := by
  have c58848 := (publicBatchWrapper86_copies1839 a h).1
  have c58849 := (publicBatchWrapper86_copies1839 a h).2.1
  have c58850 := (publicBatchWrapper86_copies1839 a h).2.2.1
  have e_958_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_15
  simp only [← c58848, ← c58849, ← c58850] at e_958_15
  have hr := e_958_15
  linear_combination hr

theorem publicBatchWrapper86_f18819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 67) = a (.wire 75 59) * a (.virt 14982) := by
  have c58851 := (publicBatchWrapper86_copies1839 a h).2.2.2.1
  have c58852 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.1
  have c58853 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.1
  have e_958_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_16
  simp only [← c58851, ← c58852, ← c58853] at e_958_16
  have hr := e_958_16
  linear_combination hr

theorem publicBatchWrapper86_f18820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 71) = a (.wire 75 59) * a (.virt 14983) := by
  have c58854 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.1
  have c58855 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.1
  have c58856 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.1
  have e_958_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_17
  simp only [← c58854, ← c58855, ← c58856] at e_958_17
  have hr := e_958_17
  linear_combination hr

theorem publicBatchWrapper86_f18821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 75) = a (.wire 75 59) * a (.virt 14984) := by
  have c58857 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.1
  have c58858 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58859 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_18
  simp only [← c58857, ← c58858, ← c58859] at e_958_18
  have hr := e_958_18
  linear_combination hr

theorem publicBatchWrapper86_f18822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 79) = a (.wire 75 59) * a (.virt 14985) := by
  have c58860 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58861 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58862 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_19
  simp only [← c58860, ← c58861, ← c58862] at e_958_19
  have hr := e_958_19
  linear_combination hr

theorem publicBatchWrapper86_f18823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 3) = a (.wire 75 59) * a (.virt 14986) := by
  have c58863 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58864 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58865 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_0
  simp only [← c58863, ← c58864, ← c58865] at e_959_0
  have hr := e_959_0
  linear_combination hr

theorem publicBatchWrapper86_f18824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 7) = a (.wire 75 59) * a (.virt 14987) := by
  have c58866 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58867 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58868 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_1
  simp only [← c58866, ← c58867, ← c58868] at e_959_1
  have hr := e_959_1
  linear_combination hr

theorem publicBatchWrapper86_f18825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 11) = a (.wire 75 59) * a (.virt 14988) := by
  have c58869 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58870 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58871 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_2
  simp only [← c58869, ← c58870, ← c58871] at e_959_2
  have hr := e_959_2
  linear_combination hr

theorem publicBatchWrapper86_f18826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 15) = a (.wire 75 59) * a (.virt 14989) := by
  have c58872 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58873 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58874 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_3
  simp only [← c58872, ← c58873, ← c58874] at e_959_3
  have hr := e_959_3
  linear_combination hr

theorem publicBatchWrapper86_f18827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 19) = a (.wire 75 59) * a (.virt 14990) := by
  have c58875 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58876 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58877 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_4
  simp only [← c58875, ← c58876, ← c58877] at e_959_4
  have hr := e_959_4
  linear_combination hr

theorem publicBatchWrapper86_f18828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 23) = a (.wire 75 59) * a (.virt 14991) := by
  have c58878 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58879 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58880 := (publicBatchWrapper86_copies1840 a h).1
  have e_959_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_5
  simp only [← c58878, ← c58879, ← c58880] at e_959_5
  have hr := e_959_5
  linear_combination hr

theorem publicBatchWrapper86_f18829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 27) = a (.wire 75 59) * a (.virt 14992) := by
  have c58881 := (publicBatchWrapper86_copies1840 a h).2.1
  have c58882 := (publicBatchWrapper86_copies1840 a h).2.2.1
  have c58883 := (publicBatchWrapper86_copies1840 a h).2.2.2.1
  have e_959_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_6
  simp only [← c58881, ← c58882, ← c58883] at e_959_6
  have hr := e_959_6
  linear_combination hr

theorem publicBatchWrapper86_f18830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 31) = a (.wire 75 59) * a (.virt 14993) := by
  have c58884 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.1
  have c58885 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.1
  have c58886 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.1
  have e_959_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_7
  simp only [← c58884, ← c58885, ← c58886] at e_959_7
  have hr := e_959_7
  linear_combination hr

theorem publicBatchWrapper86_f18831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 35) = a (.wire 75 59) * a (.virt 14994) := by
  have c58887 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.1
  have c58888 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.1
  have c58889 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.1
  have e_959_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_8
  simp only [← c58887, ← c58888, ← c58889] at e_959_8
  have hr := e_959_8
  linear_combination hr

theorem publicBatchWrapper86_f18832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 39) = a (.wire 75 59) * a (.virt 14995) := by
  have c58890 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58891 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58892 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_9
  simp only [← c58890, ← c58891, ← c58892] at e_959_9
  have hr := e_959_9
  linear_combination hr

theorem publicBatchWrapper86_f18833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 43) = a (.wire 75 59) * a (.virt 14996) := by
  have c58893 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58894 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58895 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_10
  simp only [← c58893, ← c58894, ← c58895] at e_959_10
  have hr := e_959_10
  linear_combination hr

theorem publicBatchWrapper86_f18834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 47) = a (.wire 75 59) * a (.virt 14997) := by
  have c58896 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58897 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58898 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_11
  simp only [← c58896, ← c58897, ← c58898] at e_959_11
  have hr := e_959_11
  linear_combination hr

theorem publicBatchWrapper86_f18835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 51) = a (.wire 75 59) * a (.virt 14998) := by
  have c58899 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58900 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58901 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_12
  simp only [← c58899, ← c58900, ← c58901] at e_959_12
  have hr := e_959_12
  linear_combination hr

theorem publicBatchWrapper86_f18836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 55) = a (.wire 75 59) * a (.virt 14999) := by
  have c58902 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58903 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58904 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_13
  simp only [← c58902, ← c58903, ← c58904] at e_959_13
  have hr := e_959_13
  linear_combination hr

theorem publicBatchWrapper86_f18837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 59) = a (.wire 75 59) * a (.virt 15000) := by
  have c58905 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58906 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58907 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_14
  simp only [← c58905, ← c58906, ← c58907] at e_959_14
  have hr := e_959_14
  linear_combination hr

theorem publicBatchWrapper86_f18838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 63) = a (.wire 75 59) * a (.virt 15001) := by
  have c58908 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58909 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58910 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_15
  simp only [← c58908, ← c58909, ← c58910] at e_959_15
  have hr := e_959_15
  linear_combination hr

theorem publicBatchWrapper86_f18839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 67) = a (.wire 77 15) * a (.virt 15170) := by
  have c58911 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58912 := (publicBatchWrapper86_copies1841 a h).1
  have c58913 := (publicBatchWrapper86_copies1841 a h).2.1
  have e_959_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_16
  simp only [← c58911, ← c58912, ← c58913] at e_959_16
  have hr := e_959_16
  linear_combination hr

theorem publicBatchWrapper86_f18840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 71) = a (.wire 77 15) * a (.virt 15171) := by
  have c58914 := (publicBatchWrapper86_copies1841 a h).2.2.1
  have c58915 := (publicBatchWrapper86_copies1841 a h).2.2.2.1
  have c58916 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.1
  have e_959_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_17
  simp only [← c58914, ← c58915, ← c58916] at e_959_17
  have hr := e_959_17
  linear_combination hr

theorem publicBatchWrapper86_f18841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 75) = a (.wire 77 15) * a (.virt 15172) := by
  have c58917 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.1
  have c58918 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.1
  have c58919 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.1
  have e_959_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_18
  simp only [← c58917, ← c58918, ← c58919] at e_959_18
  have hr := e_959_18
  linear_combination hr

theorem publicBatchWrapper86_f18842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 79) = a (.wire 77 15) * a (.virt 15173) := by
  have c58920 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.1
  have c58921 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.1
  have c58922 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_959_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_19
  simp only [← c58920, ← c58921, ← c58922] at e_959_19
  have hr := e_959_19
  linear_combination hr

theorem publicBatchWrapper86_f18843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 3) = a (.wire 77 15) * a (.virt 15174) := by
  have c58923 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58924 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58925 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_0
  simp only [← c58923, ← c58924, ← c58925] at e_960_0
  have hr := e_960_0
  linear_combination hr

theorem publicBatchWrapper86_f18844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 7) = a (.wire 77 15) * a (.virt 15175) := by
  have c58926 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58927 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58928 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_1
  simp only [← c58926, ← c58927, ← c58928] at e_960_1
  have hr := e_960_1
  linear_combination hr

theorem publicBatchWrapper86_f18845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 11) = a (.wire 77 15) * a (.virt 15176) := by
  have c58929 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58930 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58931 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_2
  simp only [← c58929, ← c58930, ← c58931] at e_960_2
  have hr := e_960_2
  linear_combination hr

theorem publicBatchWrapper86_f18846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 15) = a (.wire 77 15) * a (.virt 15177) := by
  have c58932 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58933 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58934 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_3
  simp only [← c58932, ← c58933, ← c58934] at e_960_3
  have hr := e_960_3
  linear_combination hr

theorem publicBatchWrapper86_f18847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 19) = a (.wire 77 15) * a (.virt 15178) := by
  have c58935 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58936 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58937 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_4
  simp only [← c58935, ← c58936, ← c58937] at e_960_4
  have hr := e_960_4
  linear_combination hr

theorem publicBatchWrapper86_f18848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 23) = a (.wire 77 15) * a (.virt 15179) := by
  have c58938 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58939 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58940 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_5
  simp only [← c58938, ← c58939, ← c58940] at e_960_5
  have hr := e_960_5
  linear_combination hr

theorem publicBatchWrapper86_f18849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 27) = a (.wire 77 15) * a (.virt 15180) := by
  have c58941 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58942 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58943 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_960_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_6
  simp only [← c58941, ← c58942, ← c58943] at e_960_6
  have hr := e_960_6
  linear_combination hr

theorem publicBatchWrapper86_f18850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 31) = a (.wire 77 15) * a (.virt 15181) := by
  have c58944 := (publicBatchWrapper86_copies1842 a h).1
  have c58945 := (publicBatchWrapper86_copies1842 a h).2.1
  have c58946 := (publicBatchWrapper86_copies1842 a h).2.2.1
  have e_960_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_7
  simp only [← c58944, ← c58945, ← c58946] at e_960_7
  have hr := e_960_7
  linear_combination hr

theorem publicBatchWrapper86_f18851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 35) = a (.wire 77 15) * a (.virt 15182) := by
  have c58947 := (publicBatchWrapper86_copies1842 a h).2.2.2.1
  have c58948 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.1
  have c58949 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.1
  have e_960_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_8
  simp only [← c58947, ← c58948, ← c58949] at e_960_8
  have hr := e_960_8
  linear_combination hr

theorem publicBatchWrapper86_f18852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 39) = a (.wire 77 15) * a (.virt 15183) := by
  have c58950 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.1
  have c58951 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.1
  have c58952 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.1
  have e_960_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_9
  simp only [← c58950, ← c58951, ← c58952] at e_960_9
  have hr := e_960_9
  linear_combination hr

theorem publicBatchWrapper86_f18853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 43) = a (.wire 77 15) * a (.virt 15184) := by
  have c58953 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.1
  have c58954 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58955 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_10
  simp only [← c58953, ← c58954, ← c58955] at e_960_10
  have hr := e_960_10
  linear_combination hr

theorem publicBatchWrapper86_f18854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 47) = a (.wire 77 15) * a (.virt 15185) := by
  have c58956 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58957 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58958 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_11
  simp only [← c58956, ← c58957, ← c58958] at e_960_11
  have hr := e_960_11
  linear_combination hr

theorem publicBatchWrapper86_f18855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 51) = a (.wire 77 15) * a (.virt 15186) := by
  have c58959 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58960 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58961 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_12
  simp only [← c58959, ← c58960, ← c58961] at e_960_12
  have hr := e_960_12
  linear_combination hr

theorem publicBatchWrapper86_f18856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 55) = a (.wire 77 15) * a (.virt 15187) := by
  have c58962 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58963 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58964 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_13
  simp only [← c58962, ← c58963, ← c58964] at e_960_13
  have hr := e_960_13
  linear_combination hr

theorem publicBatchWrapper86_f18857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 59) = a (.wire 77 15) * a (.virt 15188) := by
  have c58965 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58966 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58967 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_14
  simp only [← c58965, ← c58966, ← c58967] at e_960_14
  have hr := e_960_14
  linear_combination hr

theorem publicBatchWrapper86_f18858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 63) = a (.wire 77 15) * a (.virt 15189) := by
  have c58968 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58969 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58970 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_15
  simp only [← c58968, ← c58969, ← c58970] at e_960_15
  have hr := e_960_15
  linear_combination hr

theorem publicBatchWrapper86_f18859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 67) = a (.wire 77 15) * a (.virt 15190) := by
  have c58971 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58972 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58973 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_16
  simp only [← c58971, ← c58972, ← c58973] at e_960_16
  have hr := e_960_16
  linear_combination hr

theorem publicBatchWrapper86_f18860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 71) = a (.wire 77 15) * a (.virt 15191) := by
  have c58974 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58975 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58976 := (publicBatchWrapper86_copies1843 a h).1
  have e_960_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_17
  simp only [← c58974, ← c58975, ← c58976] at e_960_17
  have hr := e_960_17
  linear_combination hr

theorem publicBatchWrapper86_f18861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 75) = a (.wire 77 15) * a (.virt 15192) := by
  have c58977 := (publicBatchWrapper86_copies1843 a h).2.1
  have c58978 := (publicBatchWrapper86_copies1843 a h).2.2.1
  have c58979 := (publicBatchWrapper86_copies1843 a h).2.2.2.1
  have e_960_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_18
  simp only [← c58977, ← c58978, ← c58979] at e_960_18
  have hr := e_960_18
  linear_combination hr

theorem publicBatchWrapper86_f18862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 79) = a (.wire 77 15) * a (.virt 15193) := by
  have c58980 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.1
  have c58981 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.1
  have c58982 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.1
  have e_960_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_19
  simp only [← c58980, ← c58981, ← c58982] at e_960_19
  have hr := e_960_19
  linear_combination hr

theorem publicBatchWrapper86_f18863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 3) = a (.wire 77 15) * a (.virt 15194) := by
  have c58983 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.1
  have c58984 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.1
  have c58985 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.1
  have e_961_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_0
  simp only [← c58983, ← c58984, ← c58985] at e_961_0
  have hr := e_961_0
  linear_combination hr

theorem publicBatchWrapper86_f18864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 7) = a (.wire 77 15) * a (.virt 15195) := by
  have c58986 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58987 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58988 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_1
  simp only [← c58986, ← c58987, ← c58988] at e_961_1
  have hr := e_961_1
  linear_combination hr

theorem publicBatchWrapper86_f18865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 11) = a (.wire 77 15) * a (.virt 15196) := by
  have c58989 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58990 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58991 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_2
  simp only [← c58989, ← c58990, ← c58991] at e_961_2
  have hr := e_961_2
  linear_combination hr

theorem publicBatchWrapper86_f18866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 15) = a (.wire 77 15) * a (.virt 15197) := by
  have c58992 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58993 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58994 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_3
  simp only [← c58992, ← c58993, ← c58994] at e_961_3
  have hr := e_961_3
  linear_combination hr

theorem publicBatchWrapper86_f18867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 19) = a (.wire 77 15) * a (.virt 15198) := by
  have c58995 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58996 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58997 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_4
  simp only [← c58995, ← c58996, ← c58997] at e_961_4
  have hr := e_961_4
  linear_combination hr

theorem publicBatchWrapper86_f18868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 23) = a (.wire 77 15) * a (.virt 15199) := by
  have c58998 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58999 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59000 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_5
  simp only [← c58998, ← c58999, ← c59000] at e_961_5
  have hr := e_961_5
  linear_combination hr

theorem publicBatchWrapper86_f18869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 27) = a (.wire 77 15) * a (.virt 15200) := by
  have c59001 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59002 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59003 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_6
  simp only [← c59001, ← c59002, ← c59003] at e_961_6
  have hr := e_961_6
  linear_combination hr

theorem publicBatchWrapper86_f18870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 31) = a (.wire 77 15) * a (.virt 15201) := by
  have c59004 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59005 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59006 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_7
  simp only [← c59004, ← c59005, ← c59006] at e_961_7
  have hr := e_961_7
  linear_combination hr

theorem publicBatchWrapper86_f18871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 35) = a (.wire 77 51) * a (.virt 15370) := by
  have c59007 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59008 := (publicBatchWrapper86_copies1844 a h).1
  have c59009 := (publicBatchWrapper86_copies1844 a h).2.1
  have e_961_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_8
  simp only [← c59007, ← c59008, ← c59009] at e_961_8
  have hr := e_961_8
  linear_combination hr

theorem publicBatchWrapper86_f18872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 39) = a (.wire 77 51) * a (.virt 15371) := by
  have c59010 := (publicBatchWrapper86_copies1844 a h).2.2.1
  have c59011 := (publicBatchWrapper86_copies1844 a h).2.2.2.1
  have c59012 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.1
  have e_961_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_9
  simp only [← c59010, ← c59011, ← c59012] at e_961_9
  have hr := e_961_9
  linear_combination hr

theorem publicBatchWrapper86_f18873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 43) = a (.wire 77 51) * a (.virt 15372) := by
  have c59013 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.1
  have c59014 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.1
  have c59015 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.1
  have e_961_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_10
  simp only [← c59013, ← c59014, ← c59015] at e_961_10
  have hr := e_961_10
  linear_combination hr

theorem publicBatchWrapper86_f18874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 47) = a (.wire 77 51) * a (.virt 15373) := by
  have c59016 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.1
  have c59017 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.1
  have c59018 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_961_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_11
  simp only [← c59016, ← c59017, ← c59018] at e_961_11
  have hr := e_961_11
  linear_combination hr

theorem publicBatchWrapper86_f18875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 51) = a (.wire 77 51) * a (.virt 15374) := by
  have c59019 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59020 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59021 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_12
  simp only [← c59019, ← c59020, ← c59021] at e_961_12
  have hr := e_961_12
  linear_combination hr

theorem publicBatchWrapper86_f18876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 55) = a (.wire 77 51) * a (.virt 15375) := by
  have c59022 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59023 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59024 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_13
  simp only [← c59022, ← c59023, ← c59024] at e_961_13
  have hr := e_961_13
  linear_combination hr

theorem publicBatchWrapper86_f18877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 59) = a (.wire 77 51) * a (.virt 15376) := by
  have c59025 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59026 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59027 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_14
  simp only [← c59025, ← c59026, ← c59027] at e_961_14
  have hr := e_961_14
  linear_combination hr

theorem publicBatchWrapper86_f18878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 63) = a (.wire 77 51) * a (.virt 15377) := by
  have c59028 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59029 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59030 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_15
  simp only [← c59028, ← c59029, ← c59030] at e_961_15
  have hr := e_961_15
  linear_combination hr

theorem publicBatchWrapper86_f18879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 67) = a (.wire 77 51) * a (.virt 15378) := by
  have c59031 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59032 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59033 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_16
  simp only [← c59031, ← c59032, ← c59033] at e_961_16
  have hr := e_961_16
  linear_combination hr

theorem publicBatchWrapper86_f18880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 71) = a (.wire 77 51) * a (.virt 15379) := by
  have c59034 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59035 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59036 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_17
  simp only [← c59034, ← c59035, ← c59036] at e_961_17
  have hr := e_961_17
  linear_combination hr

theorem publicBatchWrapper86_f18881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 75) = a (.wire 77 51) * a (.virt 15380) := by
  have c59037 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59038 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59039 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_961_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_18
  simp only [← c59037, ← c59038, ← c59039] at e_961_18
  have hr := e_961_18
  linear_combination hr

theorem publicBatchWrapper86_f18882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 79) = a (.wire 77 51) * a (.virt 15381) := by
  have c59040 := (publicBatchWrapper86_copies1845 a h).1
  have c59041 := (publicBatchWrapper86_copies1845 a h).2.1
  have c59042 := (publicBatchWrapper86_copies1845 a h).2.2.1
  have e_961_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_19
  simp only [← c59040, ← c59041, ← c59042] at e_961_19
  have hr := e_961_19
  linear_combination hr

theorem publicBatchWrapper86_f18883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 3) = a (.wire 77 51) * a (.virt 15382) := by
  have c59043 := (publicBatchWrapper86_copies1845 a h).2.2.2.1
  have c59044 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.1
  have c59045 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.1
  have e_962_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_0
  simp only [← c59043, ← c59044, ← c59045] at e_962_0
  have hr := e_962_0
  linear_combination hr

theorem publicBatchWrapper86_f18884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 7) = a (.wire 77 51) * a (.virt 15383) := by
  have c59046 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.1
  have c59047 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.1
  have c59048 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.1
  have e_962_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_1
  simp only [← c59046, ← c59047, ← c59048] at e_962_1
  have hr := e_962_1
  linear_combination hr

theorem publicBatchWrapper86_f18885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 11) = a (.wire 77 51) * a (.virt 15384) := by
  have c59049 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.1
  have c59050 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59051 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_2
  simp only [← c59049, ← c59050, ← c59051] at e_962_2
  have hr := e_962_2
  linear_combination hr

theorem publicBatchWrapper86_f18886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 15) = a (.wire 77 51) * a (.virt 15385) := by
  have c59052 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59053 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59054 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_3
  simp only [← c59052, ← c59053, ← c59054] at e_962_3
  have hr := e_962_3
  linear_combination hr

theorem publicBatchWrapper86_f18887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 19) = a (.wire 77 51) * a (.virt 15386) := by
  have c59055 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59056 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59057 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_4
  simp only [← c59055, ← c59056, ← c59057] at e_962_4
  have hr := e_962_4
  linear_combination hr

theorem publicBatchWrapper86_f18888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 23) = a (.wire 77 51) * a (.virt 15387) := by
  have c59058 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59059 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59060 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_5
  simp only [← c59058, ← c59059, ← c59060] at e_962_5
  have hr := e_962_5
  linear_combination hr

theorem publicBatchWrapper86_f18889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 27) = a (.wire 77 51) * a (.virt 15388) := by
  have c59061 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59062 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59063 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_6
  simp only [← c59061, ← c59062, ← c59063] at e_962_6
  have hr := e_962_6
  linear_combination hr

theorem publicBatchWrapper86_f18890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 31) = a (.wire 77 51) * a (.virt 15389) := by
  have c59064 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59065 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59066 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_7
  simp only [← c59064, ← c59065, ← c59066] at e_962_7
  have hr := e_962_7
  linear_combination hr

theorem publicBatchWrapper86_f18891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 35) = a (.wire 77 51) * a (.virt 15390) := by
  have c59067 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59068 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59069 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_8
  simp only [← c59067, ← c59068, ← c59069] at e_962_8
  have hr := e_962_8
  linear_combination hr

theorem publicBatchWrapper86_f18892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 39) = a (.wire 77 51) * a (.virt 15391) := by
  have c59070 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59071 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59072 := (publicBatchWrapper86_copies1846 a h).1
  have e_962_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_9
  simp only [← c59070, ← c59071, ← c59072] at e_962_9
  have hr := e_962_9
  linear_combination hr

theorem publicBatchWrapper86_f18893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 43) = a (.wire 77 51) * a (.virt 15392) := by
  have c59073 := (publicBatchWrapper86_copies1846 a h).2.1
  have c59074 := (publicBatchWrapper86_copies1846 a h).2.2.1
  have c59075 := (publicBatchWrapper86_copies1846 a h).2.2.2.1
  have e_962_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_10
  simp only [← c59073, ← c59074, ← c59075] at e_962_10
  have hr := e_962_10
  linear_combination hr

theorem publicBatchWrapper86_f18894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 47) = a (.wire 77 51) * a (.virt 15393) := by
  have c59076 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.1
  have c59077 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.1
  have c59078 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.1
  have e_962_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_11
  simp only [← c59076, ← c59077, ← c59078] at e_962_11
  have hr := e_962_11
  linear_combination hr

theorem publicBatchWrapper86_f18895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 51) = a (.wire 77 51) * a (.virt 15394) := by
  have c59079 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.1
  have c59080 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.1
  have c59081 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.1
  have e_962_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_12
  simp only [← c59079, ← c59080, ← c59081] at e_962_12
  have hr := e_962_12
  linear_combination hr

theorem publicBatchWrapper86_f18896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 55) = a (.wire 77 51) * a (.virt 15395) := by
  have c59082 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59083 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59084 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_13
  simp only [← c59082, ← c59083, ← c59084] at e_962_13
  have hr := e_962_13
  linear_combination hr

theorem publicBatchWrapper86_f18897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 59) = a (.wire 77 51) * a (.virt 15396) := by
  have c59085 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59086 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59087 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_14
  simp only [← c59085, ← c59086, ← c59087] at e_962_14
  have hr := e_962_14
  linear_combination hr

theorem publicBatchWrapper86_f18898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 63) = a (.wire 77 51) * a (.virt 15397) := by
  have c59088 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59089 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59090 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_15
  simp only [← c59088, ← c59089, ← c59090] at e_962_15
  have hr := e_962_15
  linear_combination hr

theorem publicBatchWrapper86_f18899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 67) = a (.wire 77 51) * a (.virt 15398) := by
  have c59091 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59092 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59093 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_16
  simp only [← c59091, ← c59092, ← c59093] at e_962_16
  have hr := e_962_16
  linear_combination hr

theorem publicBatchWrapper86_f18900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 71) = a (.wire 77 51) * a (.virt 15399) := by
  have c59094 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59095 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59096 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_17
  simp only [← c59094, ← c59095, ← c59096] at e_962_17
  have hr := e_962_17
  linear_combination hr

theorem publicBatchWrapper86_f18901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 75) = a (.wire 77 51) * a (.virt 15400) := by
  have c59097 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59098 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59099 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_18
  simp only [← c59097, ← c59098, ← c59099] at e_962_18
  have hr := e_962_18
  linear_combination hr

theorem publicBatchWrapper86_f18902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 79) = a (.wire 77 51) * a (.virt 15401) := by
  have c59100 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59101 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59102 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_19
  simp only [← c59100, ← c59101, ← c59102] at e_962_19
  have hr := e_962_19
  linear_combination hr

theorem publicBatchWrapper86_f18903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 3) = a (.wire 79 7) * a (.virt 15570) := by
  have c59103 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59104 := (publicBatchWrapper86_copies1847 a h).1
  have c59105 := (publicBatchWrapper86_copies1847 a h).2.1
  have e_963_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_0
  simp only [← c59103, ← c59104, ← c59105] at e_963_0
  have hr := e_963_0
  linear_combination hr

theorem publicBatchWrapper86_f18904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 7) = a (.wire 79 7) * a (.virt 15571) := by
  have c59106 := (publicBatchWrapper86_copies1847 a h).2.2.1
  have c59107 := (publicBatchWrapper86_copies1847 a h).2.2.2.1
  have c59108 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.1
  have e_963_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_1
  simp only [← c59106, ← c59107, ← c59108] at e_963_1
  have hr := e_963_1
  linear_combination hr

theorem publicBatchWrapper86_f18905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 11) = a (.wire 79 7) * a (.virt 15572) := by
  have c59109 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.1
  have c59110 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.1
  have c59111 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.1
  have e_963_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_2
  simp only [← c59109, ← c59110, ← c59111] at e_963_2
  have hr := e_963_2
  linear_combination hr

theorem publicBatchWrapper86_f18906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 15) = a (.wire 79 7) * a (.virt 15573) := by
  have c59112 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.1
  have c59113 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.1
  have c59114 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_963_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_3
  simp only [← c59112, ← c59113, ← c59114] at e_963_3
  have hr := e_963_3
  linear_combination hr

theorem publicBatchWrapper86_f18907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 19) = a (.wire 79 7) * a (.virt 15574) := by
  have c59115 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59116 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59117 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_4
  simp only [← c59115, ← c59116, ← c59117] at e_963_4
  have hr := e_963_4
  linear_combination hr

theorem publicBatchWrapper86_f18908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 23) = a (.wire 79 7) * a (.virt 15575) := by
  have c59118 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59119 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59120 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_5
  simp only [← c59118, ← c59119, ← c59120] at e_963_5
  have hr := e_963_5
  linear_combination hr

theorem publicBatchWrapper86_f18909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 27) = a (.wire 79 7) * a (.virt 15576) := by
  have c59121 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59122 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59123 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_6
  simp only [← c59121, ← c59122, ← c59123] at e_963_6
  have hr := e_963_6
  linear_combination hr

theorem publicBatchWrapper86_f18910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 31) = a (.wire 79 7) * a (.virt 15577) := by
  have c59124 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59125 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59126 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_7
  simp only [← c59124, ← c59125, ← c59126] at e_963_7
  have hr := e_963_7
  linear_combination hr

theorem publicBatchWrapper86_f18911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 35) = a (.wire 79 7) * a (.virt 15578) := by
  have c59127 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59128 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59129 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_8
  simp only [← c59127, ← c59128, ← c59129] at e_963_8
  have hr := e_963_8
  linear_combination hr

theorem publicBatchWrapper86_f18912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 39) = a (.wire 79 7) * a (.virt 15579) := by
  have c59130 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59131 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59132 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_9
  simp only [← c59130, ← c59131, ← c59132] at e_963_9
  have hr := e_963_9
  linear_combination hr

theorem publicBatchWrapper86_f18913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 43) = a (.wire 79 7) * a (.virt 15580) := by
  have c59133 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59134 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59135 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_963_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_10
  simp only [← c59133, ← c59134, ← c59135] at e_963_10
  have hr := e_963_10
  linear_combination hr

theorem publicBatchWrapper86_f18914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 47) = a (.wire 79 7) * a (.virt 15581) := by
  have c59136 := (publicBatchWrapper86_copies1848 a h).1
  have c59137 := (publicBatchWrapper86_copies1848 a h).2.1
  have c59138 := (publicBatchWrapper86_copies1848 a h).2.2.1
  have e_963_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_11
  simp only [← c59136, ← c59137, ← c59138] at e_963_11
  have hr := e_963_11
  linear_combination hr

theorem publicBatchWrapper86_f18915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 51) = a (.wire 79 7) * a (.virt 15582) := by
  have c59139 := (publicBatchWrapper86_copies1848 a h).2.2.2.1
  have c59140 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.1
  have c59141 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.1
  have e_963_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_12
  simp only [← c59139, ← c59140, ← c59141] at e_963_12
  have hr := e_963_12
  linear_combination hr

theorem publicBatchWrapper86_f18916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 55) = a (.wire 79 7) * a (.virt 15583) := by
  have c59142 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.1
  have c59143 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.1
  have c59144 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.1
  have e_963_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_13
  simp only [← c59142, ← c59143, ← c59144] at e_963_13
  have hr := e_963_13
  linear_combination hr

theorem publicBatchWrapper86_f18917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 59) = a (.wire 79 7) * a (.virt 15584) := by
  have c59145 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.1
  have c59146 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59147 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_14
  simp only [← c59145, ← c59146, ← c59147] at e_963_14
  have hr := e_963_14
  linear_combination hr

theorem publicBatchWrapper86_f18918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 63) = a (.wire 79 7) * a (.virt 15585) := by
  have c59148 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59149 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59150 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_15
  simp only [← c59148, ← c59149, ← c59150] at e_963_15
  have hr := e_963_15
  linear_combination hr

theorem publicBatchWrapper86_f18919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 67) = a (.wire 79 7) * a (.virt 15586) := by
  have c59151 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59152 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59153 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_16
  simp only [← c59151, ← c59152, ← c59153] at e_963_16
  have hr := e_963_16
  linear_combination hr

theorem publicBatchWrapper86_f18920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 71) = a (.wire 79 7) * a (.virt 15587) := by
  have c59154 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59155 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59156 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_17
  simp only [← c59154, ← c59155, ← c59156] at e_963_17
  have hr := e_963_17
  linear_combination hr

theorem publicBatchWrapper86_f18921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 75) = a (.wire 79 7) * a (.virt 15588) := by
  have c59157 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59158 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59159 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_18
  simp only [← c59157, ← c59158, ← c59159] at e_963_18
  have hr := e_963_18
  linear_combination hr

theorem publicBatchWrapper86_f18922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 79) = a (.wire 79 7) * a (.virt 15589) := by
  have c59160 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59161 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59162 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_19
  simp only [← c59160, ← c59161, ← c59162] at e_963_19
  have hr := e_963_19
  linear_combination hr

theorem publicBatchWrapper86_f18923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 3) = a (.wire 79 7) * a (.virt 15590) := by
  have c59163 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59164 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59165 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_0
  simp only [← c59163, ← c59164, ← c59165] at e_964_0
  have hr := e_964_0
  linear_combination hr

theorem publicBatchWrapper86_f18924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 7) = a (.wire 79 7) * a (.virt 15591) := by
  have c59166 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59167 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59168 := (publicBatchWrapper86_copies1849 a h).1
  have e_964_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_1
  simp only [← c59166, ← c59167, ← c59168] at e_964_1
  have hr := e_964_1
  linear_combination hr

theorem publicBatchWrapper86_f18925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 11) = a (.wire 79 7) * a (.virt 15592) := by
  have c59169 := (publicBatchWrapper86_copies1849 a h).2.1
  have c59170 := (publicBatchWrapper86_copies1849 a h).2.2.1
  have c59171 := (publicBatchWrapper86_copies1849 a h).2.2.2.1
  have e_964_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_2
  simp only [← c59169, ← c59170, ← c59171] at e_964_2
  have hr := e_964_2
  linear_combination hr

theorem publicBatchWrapper86_f18926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 15) = a (.wire 79 7) * a (.virt 15593) := by
  have c59172 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.1
  have c59173 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.1
  have c59174 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.1
  have e_964_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_3
  simp only [← c59172, ← c59173, ← c59174] at e_964_3
  have hr := e_964_3
  linear_combination hr

theorem publicBatchWrapper86_f18927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 19) = a (.wire 79 7) * a (.virt 15594) := by
  have c59175 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.1
  have c59176 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.1
  have c59177 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.1
  have e_964_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_4
  simp only [← c59175, ← c59176, ← c59177] at e_964_4
  have hr := e_964_4
  linear_combination hr

theorem publicBatchWrapper86_f18928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 23) = a (.wire 79 7) * a (.virt 15595) := by
  have c59178 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59179 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59180 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_5
  simp only [← c59178, ← c59179, ← c59180] at e_964_5
  have hr := e_964_5
  linear_combination hr

theorem publicBatchWrapper86_f18929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 27) = a (.wire 79 7) * a (.virt 15596) := by
  have c59181 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59182 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59183 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_6
  simp only [← c59181, ← c59182, ← c59183] at e_964_6
  have hr := e_964_6
  linear_combination hr

theorem publicBatchWrapper86_f18930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 31) = a (.wire 79 7) * a (.virt 15597) := by
  have c59184 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59185 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59186 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_7
  simp only [← c59184, ← c59185, ← c59186] at e_964_7
  have hr := e_964_7
  linear_combination hr

theorem publicBatchWrapper86_f18931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 35) = a (.wire 79 7) * a (.virt 15598) := by
  have c59187 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59188 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59189 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_8
  simp only [← c59187, ← c59188, ← c59189] at e_964_8
  have hr := e_964_8
  linear_combination hr

theorem publicBatchWrapper86_f18932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 39) = a (.wire 79 7) * a (.virt 15599) := by
  have c59190 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59191 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59192 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_9
  simp only [← c59190, ← c59191, ← c59192] at e_964_9
  have hr := e_964_9
  linear_combination hr

theorem publicBatchWrapper86_f18933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 43) = a (.wire 79 7) * a (.virt 15600) := by
  have c59193 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59194 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59195 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_10
  simp only [← c59193, ← c59194, ← c59195] at e_964_10
  have hr := e_964_10
  linear_combination hr

theorem publicBatchWrapper86_f18934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 47) = a (.wire 79 7) * a (.virt 15601) := by
  have c59196 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59197 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59198 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_11
  simp only [← c59196, ← c59197, ← c59198] at e_964_11
  have hr := e_964_11
  linear_combination hr

theorem publicBatchWrapper86_f18935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 51) = a (.wire 79 43) * a (.virt 15770) := by
  have c59199 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59200 := (publicBatchWrapper86_copies1850 a h).1
  have c59201 := (publicBatchWrapper86_copies1850 a h).2.1
  have e_964_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_12
  simp only [← c59199, ← c59200, ← c59201] at e_964_12
  have hr := e_964_12
  linear_combination hr

theorem publicBatchWrapper86_f18936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 55) = a (.wire 79 43) * a (.virt 15771) := by
  have c59202 := (publicBatchWrapper86_copies1850 a h).2.2.1
  have c59203 := (publicBatchWrapper86_copies1850 a h).2.2.2.1
  have c59204 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.1
  have e_964_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_13
  simp only [← c59202, ← c59203, ← c59204] at e_964_13
  have hr := e_964_13
  linear_combination hr

theorem publicBatchWrapper86_f18937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 59) = a (.wire 79 43) * a (.virt 15772) := by
  have c59205 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.1
  have c59206 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.1
  have c59207 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.1
  have e_964_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_14
  simp only [← c59205, ← c59206, ← c59207] at e_964_14
  have hr := e_964_14
  linear_combination hr

theorem publicBatchWrapper86_f18938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 63) = a (.wire 79 43) * a (.virt 15773) := by
  have c59208 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.1
  have c59209 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.1
  have c59210 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_964_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_15
  simp only [← c59208, ← c59209, ← c59210] at e_964_15
  have hr := e_964_15
  linear_combination hr

theorem publicBatchWrapper86_f18939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 67) = a (.wire 79 43) * a (.virt 15774) := by
  have c59211 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59212 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59213 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_16
  simp only [← c59211, ← c59212, ← c59213] at e_964_16
  have hr := e_964_16
  linear_combination hr

theorem publicBatchWrapper86_f18940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 71) = a (.wire 79 43) * a (.virt 15775) := by
  have c59214 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59215 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59216 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_17
  simp only [← c59214, ← c59215, ← c59216] at e_964_17
  have hr := e_964_17
  linear_combination hr

theorem publicBatchWrapper86_f18941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 75) = a (.wire 79 43) * a (.virt 15776) := by
  have c59217 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59218 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59219 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_18
  simp only [← c59217, ← c59218, ← c59219] at e_964_18
  have hr := e_964_18
  linear_combination hr

theorem publicBatchWrapper86_f18942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 79) = a (.wire 79 43) * a (.virt 15777) := by
  have c59220 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59221 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59222 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_19
  simp only [← c59220, ← c59221, ← c59222] at e_964_19
  have hr := e_964_19
  linear_combination hr

theorem publicBatchWrapper86_f18943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 3) = a (.wire 79 43) * a (.virt 15778) := by
  have c59223 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59224 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59225 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_0
  simp only [← c59223, ← c59224, ← c59225] at e_965_0
  have hr := e_965_0
  linear_combination hr

theorem publicBatchWrapper86_f18944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 7) = a (.wire 79 43) * a (.virt 15779) := by
  have c59226 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59227 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59228 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_1
  simp only [← c59226, ← c59227, ← c59228] at e_965_1
  have hr := e_965_1
  linear_combination hr

theorem publicBatchWrapper86_f18945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 11) = a (.wire 79 43) * a (.virt 15780) := by
  have c59229 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59230 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59231 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_965_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_2
  simp only [← c59229, ← c59230, ← c59231] at e_965_2
  have hr := e_965_2
  linear_combination hr

theorem publicBatchWrapper86_f18946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 15) = a (.wire 79 43) * a (.virt 15781) := by
  have c59232 := (publicBatchWrapper86_copies1851 a h).1
  have c59233 := (publicBatchWrapper86_copies1851 a h).2.1
  have c59234 := (publicBatchWrapper86_copies1851 a h).2.2.1
  have e_965_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_3
  simp only [← c59232, ← c59233, ← c59234] at e_965_3
  have hr := e_965_3
  linear_combination hr

theorem publicBatchWrapper86_f18947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 19) = a (.wire 79 43) * a (.virt 15782) := by
  have c59235 := (publicBatchWrapper86_copies1851 a h).2.2.2.1
  have c59236 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.1
  have c59237 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.1
  have e_965_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_4
  simp only [← c59235, ← c59236, ← c59237] at e_965_4
  have hr := e_965_4
  linear_combination hr

theorem publicBatchWrapper86_f18948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 23) = a (.wire 79 43) * a (.virt 15783) := by
  have c59238 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.1
  have c59239 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.1
  have c59240 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.1
  have e_965_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_5
  simp only [← c59238, ← c59239, ← c59240] at e_965_5
  have hr := e_965_5
  linear_combination hr

theorem publicBatchWrapper86_f18949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 27) = a (.wire 79 43) * a (.virt 15784) := by
  have c59241 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.1
  have c59242 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59243 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_6
  simp only [← c59241, ← c59242, ← c59243] at e_965_6
  have hr := e_965_6
  linear_combination hr

theorem publicBatchWrapper86_f18950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 31) = a (.wire 79 43) * a (.virt 15785) := by
  have c59244 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59245 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59246 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_7
  simp only [← c59244, ← c59245, ← c59246] at e_965_7
  have hr := e_965_7
  linear_combination hr

theorem publicBatchWrapper86_f18951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 35) = a (.wire 79 43) * a (.virt 15786) := by
  have c59247 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59248 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59249 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_8
  simp only [← c59247, ← c59248, ← c59249] at e_965_8
  have hr := e_965_8
  linear_combination hr

theorem publicBatchWrapper86_f18952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 39) = a (.wire 79 43) * a (.virt 15787) := by
  have c59250 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59251 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59252 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_9
  simp only [← c59250, ← c59251, ← c59252] at e_965_9
  have hr := e_965_9
  linear_combination hr

theorem publicBatchWrapper86_f18953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 43) = a (.wire 79 43) * a (.virt 15788) := by
  have c59253 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59254 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59255 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_10
  simp only [← c59253, ← c59254, ← c59255] at e_965_10
  have hr := e_965_10
  linear_combination hr

theorem publicBatchWrapper86_f18954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 47) = a (.wire 79 43) * a (.virt 15789) := by
  have c59256 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59257 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59258 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_11
  simp only [← c59256, ← c59257, ← c59258] at e_965_11
  have hr := e_965_11
  linear_combination hr

theorem publicBatchWrapper86_f18955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 51) = a (.wire 79 43) * a (.virt 15790) := by
  have c59259 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59260 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59261 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_12
  simp only [← c59259, ← c59260, ← c59261] at e_965_12
  have hr := e_965_12
  linear_combination hr

theorem publicBatchWrapper86_f18956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 55) = a (.wire 79 43) * a (.virt 15791) := by
  have c59262 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59263 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59264 := (publicBatchWrapper86_copies1852 a h).1
  have e_965_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_13
  simp only [← c59262, ← c59263, ← c59264] at e_965_13
  have hr := e_965_13
  linear_combination hr

theorem publicBatchWrapper86_f18957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 59) = a (.wire 79 43) * a (.virt 15792) := by
  have c59265 := (publicBatchWrapper86_copies1852 a h).2.1
  have c59266 := (publicBatchWrapper86_copies1852 a h).2.2.1
  have c59267 := (publicBatchWrapper86_copies1852 a h).2.2.2.1
  have e_965_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_14
  simp only [← c59265, ← c59266, ← c59267] at e_965_14
  have hr := e_965_14
  linear_combination hr

theorem publicBatchWrapper86_f18958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 63) = a (.wire 79 43) * a (.virt 15793) := by
  have c59268 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.1
  have c59269 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.1
  have c59270 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.1
  have e_965_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_15
  simp only [← c59268, ← c59269, ← c59270] at e_965_15
  have hr := e_965_15
  linear_combination hr

theorem publicBatchWrapper86_f18959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 67) = a (.wire 79 43) * a (.virt 15794) := by
  have c59271 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.1
  have c59272 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.1
  have c59273 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.1
  have e_965_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_16
  simp only [← c59271, ← c59272, ← c59273] at e_965_16
  have hr := e_965_16
  linear_combination hr

theorem publicBatchWrapper86_f18960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 71) = a (.wire 79 43) * a (.virt 15795) := by
  have c59274 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59275 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59276 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_17
  simp only [← c59274, ← c59275, ← c59276] at e_965_17
  have hr := e_965_17
  linear_combination hr

theorem publicBatchWrapper86_f18961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 75) = a (.wire 79 43) * a (.virt 15796) := by
  have c59277 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59278 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59279 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_18
  simp only [← c59277, ← c59278, ← c59279] at e_965_18
  have hr := e_965_18
  linear_combination hr

theorem publicBatchWrapper86_f18962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 79) = a (.wire 79 43) * a (.virt 15797) := by
  have c59280 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59281 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59282 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_19
  simp only [← c59280, ← c59281, ← c59282] at e_965_19
  have hr := e_965_19
  linear_combination hr

theorem publicBatchWrapper86_f18963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 3) = a (.wire 79 43) * a (.virt 15798) := by
  have c59283 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59284 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59285 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_0
  simp only [← c59283, ← c59284, ← c59285] at e_966_0
  have hr := e_966_0
  linear_combination hr

theorem publicBatchWrapper86_f18964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 7) = a (.wire 79 43) * a (.virt 15799) := by
  have c59286 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59287 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59288 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_1
  simp only [← c59286, ← c59287, ← c59288] at e_966_1
  have hr := e_966_1
  linear_combination hr

theorem publicBatchWrapper86_f18965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 11) = a (.wire 79 43) * a (.virt 15800) := by
  have c59289 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59290 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59291 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_2
  simp only [← c59289, ← c59290, ← c59291] at e_966_2
  have hr := e_966_2
  linear_combination hr

theorem publicBatchWrapper86_f18966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 15) = a (.wire 79 43) * a (.virt 15801) := by
  have c59292 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59293 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59294 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_3
  simp only [← c59292, ← c59293, ← c59294] at e_966_3
  have hr := e_966_3
  linear_combination hr

theorem publicBatchWrapper86_f18967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 19) = a (.wire 79 79) * a (.virt 15970) := by
  have c59295 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59296 := (publicBatchWrapper86_copies1853 a h).1
  have c59297 := (publicBatchWrapper86_copies1853 a h).2.1
  have e_966_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_4
  simp only [← c59295, ← c59296, ← c59297] at e_966_4
  have hr := e_966_4
  linear_combination hr

theorem publicBatchWrapper86_f18968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 23) = a (.wire 79 79) * a (.virt 15971) := by
  have c59298 := (publicBatchWrapper86_copies1853 a h).2.2.1
  have c59299 := (publicBatchWrapper86_copies1853 a h).2.2.2.1
  have c59300 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.1
  have e_966_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_5
  simp only [← c59298, ← c59299, ← c59300] at e_966_5
  have hr := e_966_5
  linear_combination hr

theorem publicBatchWrapper86_f18969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 27) = a (.wire 79 79) * a (.virt 15972) := by
  have c59301 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.1
  have c59302 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.1
  have c59303 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.1
  have e_966_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_6
  simp only [← c59301, ← c59302, ← c59303] at e_966_6
  have hr := e_966_6
  linear_combination hr

theorem publicBatchWrapper86_f18970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 31) = a (.wire 79 79) * a (.virt 15973) := by
  have c59304 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.1
  have c59305 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.1
  have c59306 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_966_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_7
  simp only [← c59304, ← c59305, ← c59306] at e_966_7
  have hr := e_966_7
  linear_combination hr

theorem publicBatchWrapper86_f18971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 35) = a (.wire 79 79) * a (.virt 15974) := by
  have c59307 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59308 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59309 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_8
  simp only [← c59307, ← c59308, ← c59309] at e_966_8
  have hr := e_966_8
  linear_combination hr

theorem publicBatchWrapper86_f18972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 39) = a (.wire 79 79) * a (.virt 15975) := by
  have c59310 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59311 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59312 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_9
  simp only [← c59310, ← c59311, ← c59312] at e_966_9
  have hr := e_966_9
  linear_combination hr

theorem publicBatchWrapper86_f18973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 43) = a (.wire 79 79) * a (.virt 15976) := by
  have c59313 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59314 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59315 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_10
  simp only [← c59313, ← c59314, ← c59315] at e_966_10
  have hr := e_966_10
  linear_combination hr

theorem publicBatchWrapper86_f18974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 47) = a (.wire 79 79) * a (.virt 15977) := by
  have c59316 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59317 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59318 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_11
  simp only [← c59316, ← c59317, ← c59318] at e_966_11
  have hr := e_966_11
  linear_combination hr

theorem publicBatchWrapper86_f18975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 51) = a (.wire 79 79) * a (.virt 15978) := by
  have c59319 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59320 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59321 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_12
  simp only [← c59319, ← c59320, ← c59321] at e_966_12
  have hr := e_966_12
  linear_combination hr

theorem publicBatchWrapper86_f18976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 55) = a (.wire 79 79) * a (.virt 15979) := by
  have c59322 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59323 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59324 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_13
  simp only [← c59322, ← c59323, ← c59324] at e_966_13
  have hr := e_966_13
  linear_combination hr

theorem publicBatchWrapper86_f18977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 59) = a (.wire 79 79) * a (.virt 15980) := by
  have c59325 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59326 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59327 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_966_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_14
  simp only [← c59325, ← c59326, ← c59327] at e_966_14
  have hr := e_966_14
  linear_combination hr

theorem publicBatchWrapper86_f18978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 63) = a (.wire 79 79) * a (.virt 15981) := by
  have c59328 := (publicBatchWrapper86_copies1854 a h).1
  have c59329 := (publicBatchWrapper86_copies1854 a h).2.1
  have c59330 := (publicBatchWrapper86_copies1854 a h).2.2.1
  have e_966_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_15
  simp only [← c59328, ← c59329, ← c59330] at e_966_15
  have hr := e_966_15
  linear_combination hr

theorem publicBatchWrapper86_f18979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 67) = a (.wire 79 79) * a (.virt 15982) := by
  have c59331 := (publicBatchWrapper86_copies1854 a h).2.2.2.1
  have c59332 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.1
  have c59333 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.1
  have e_966_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_16
  simp only [← c59331, ← c59332, ← c59333] at e_966_16
  have hr := e_966_16
  linear_combination hr

theorem publicBatchWrapper86_f18980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 71) = a (.wire 79 79) * a (.virt 15983) := by
  have c59334 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.1
  have c59335 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.1
  have c59336 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.1
  have e_966_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_17
  simp only [← c59334, ← c59335, ← c59336] at e_966_17
  have hr := e_966_17
  linear_combination hr

theorem publicBatchWrapper86_f18981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 75) = a (.wire 79 79) * a (.virt 15984) := by
  have c59337 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.1
  have c59338 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59339 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_18
  simp only [← c59337, ← c59338, ← c59339] at e_966_18
  have hr := e_966_18
  linear_combination hr

theorem publicBatchWrapper86_f18982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 79) = a (.wire 79 79) * a (.virt 15985) := by
  have c59340 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59341 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59342 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_19
  simp only [← c59340, ← c59341, ← c59342] at e_966_19
  have hr := e_966_19
  linear_combination hr

theorem publicBatchWrapper86_f18983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 3) = a (.wire 79 79) * a (.virt 15986) := by
  have c59343 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59344 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59345 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_0
  simp only [← c59343, ← c59344, ← c59345] at e_967_0
  have hr := e_967_0
  linear_combination hr

theorem publicBatchWrapper86_f18984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 7) = a (.wire 79 79) * a (.virt 15987) := by
  have c59346 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59347 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59348 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_1
  simp only [← c59346, ← c59347, ← c59348] at e_967_1
  have hr := e_967_1
  linear_combination hr

theorem publicBatchWrapper86_f18985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 11) = a (.wire 79 79) * a (.virt 15988) := by
  have c59349 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59350 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59351 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_2
  simp only [← c59349, ← c59350, ← c59351] at e_967_2
  have hr := e_967_2
  linear_combination hr

theorem publicBatchWrapper86_f18986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 15) = a (.wire 79 79) * a (.virt 15989) := by
  have c59352 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59353 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59354 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_3
  simp only [← c59352, ← c59353, ← c59354] at e_967_3
  have hr := e_967_3
  linear_combination hr

theorem publicBatchWrapper86_f18987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 19) = a (.wire 79 79) * a (.virt 15990) := by
  have c59355 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59356 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59357 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_4
  simp only [← c59355, ← c59356, ← c59357] at e_967_4
  have hr := e_967_4
  linear_combination hr

theorem publicBatchWrapper86_f18988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 23) = a (.wire 79 79) * a (.virt 15991) := by
  have c59358 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59359 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59360 := (publicBatchWrapper86_copies1855 a h).1
  have e_967_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_5
  simp only [← c59358, ← c59359, ← c59360] at e_967_5
  have hr := e_967_5
  linear_combination hr

theorem publicBatchWrapper86_f18989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 27) = a (.wire 79 79) * a (.virt 15992) := by
  have c59361 := (publicBatchWrapper86_copies1855 a h).2.1
  have c59362 := (publicBatchWrapper86_copies1855 a h).2.2.1
  have c59363 := (publicBatchWrapper86_copies1855 a h).2.2.2.1
  have e_967_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_6
  simp only [← c59361, ← c59362, ← c59363] at e_967_6
  have hr := e_967_6
  linear_combination hr

theorem publicBatchWrapper86_f18990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 31) = a (.wire 79 79) * a (.virt 15993) := by
  have c59364 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.1
  have c59365 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.1
  have c59366 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.1
  have e_967_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_7
  simp only [← c59364, ← c59365, ← c59366] at e_967_7
  have hr := e_967_7
  linear_combination hr

theorem publicBatchWrapper86_f18991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 35) = a (.wire 79 79) * a (.virt 15994) := by
  have c59367 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.1
  have c59368 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.1
  have c59369 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.1
  have e_967_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_8
  simp only [← c59367, ← c59368, ← c59369] at e_967_8
  have hr := e_967_8
  linear_combination hr

theorem publicBatchWrapper86_f18992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 39) = a (.wire 79 79) * a (.virt 15995) := by
  have c59370 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59371 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59372 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_9
  simp only [← c59370, ← c59371, ← c59372] at e_967_9
  have hr := e_967_9
  linear_combination hr

theorem publicBatchWrapper86_f18993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 43) = a (.wire 79 79) * a (.virt 15996) := by
  have c59373 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59374 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59375 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_10
  simp only [← c59373, ← c59374, ← c59375] at e_967_10
  have hr := e_967_10
  linear_combination hr

theorem publicBatchWrapper86_f18994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 47) = a (.wire 79 79) * a (.virt 15997) := by
  have c59376 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59377 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59378 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_11
  simp only [← c59376, ← c59377, ← c59378] at e_967_11
  have hr := e_967_11
  linear_combination hr

theorem publicBatchWrapper86_f18995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 51) = a (.wire 79 79) * a (.virt 15998) := by
  have c59379 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59380 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59381 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_12
  simp only [← c59379, ← c59380, ← c59381] at e_967_12
  have hr := e_967_12
  linear_combination hr

theorem publicBatchWrapper86_f18996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 55) = a (.wire 79 79) * a (.virt 15999) := by
  have c59382 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59383 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59384 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_13
  simp only [← c59382, ← c59383, ← c59384] at e_967_13
  have hr := e_967_13
  linear_combination hr

theorem publicBatchWrapper86_f18997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 59) = a (.wire 79 79) * a (.virt 16000) := by
  have c59385 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59386 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59387 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_14
  simp only [← c59385, ← c59386, ← c59387] at e_967_14
  have hr := e_967_14
  linear_combination hr

theorem publicBatchWrapper86_f18998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 63) = a (.wire 79 79) * a (.virt 16001) := by
  have c59388 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59389 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59390 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_15
  simp only [← c59388, ← c59389, ← c59390] at e_967_15
  have hr := e_967_15
  linear_combination hr

theorem publicBatchWrapper86_f18999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 67) = a (.wire 81 35) * a (.virt 16170) := by
  have c59391 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59392 := (publicBatchWrapper86_copies1856 a h).1
  have c59393 := (publicBatchWrapper86_copies1856 a h).2.1
  have e_967_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_16
  simp only [← c59391, ← c59392, ← c59393] at e_967_16
  have hr := e_967_16
  linear_combination hr

theorem publicBatchWrapper86_f19000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 71) = a (.wire 81 35) * a (.virt 16171) := by
  have c59394 := (publicBatchWrapper86_copies1856 a h).2.2.1
  have c59395 := (publicBatchWrapper86_copies1856 a h).2.2.2.1
  have c59396 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.1
  have e_967_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_17
  simp only [← c59394, ← c59395, ← c59396] at e_967_17
  have hr := e_967_17
  linear_combination hr

theorem publicBatchWrapper86_f19001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 75) = a (.wire 81 35) * a (.virt 16172) := by
  have c59397 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.1
  have c59398 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.1
  have c59399 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.1
  have e_967_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_18
  simp only [← c59397, ← c59398, ← c59399] at e_967_18
  have hr := e_967_18
  linear_combination hr

theorem publicBatchWrapper86_f19002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 79) = a (.wire 81 35) * a (.virt 16173) := by
  have c59400 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.1
  have c59401 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.1
  have c59402 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_967_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_19
  simp only [← c59400, ← c59401, ← c59402] at e_967_19
  have hr := e_967_19
  linear_combination hr

theorem publicBatchWrapper86_f19003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 3) = a (.wire 81 35) * a (.virt 16174) := by
  have c59403 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59404 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59405 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_0
  simp only [← c59403, ← c59404, ← c59405] at e_968_0
  have hr := e_968_0
  linear_combination hr

theorem publicBatchWrapper86_f19004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 7) = a (.wire 81 35) * a (.virt 16175) := by
  have c59406 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59407 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59408 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_1
  simp only [← c59406, ← c59407, ← c59408] at e_968_1
  have hr := e_968_1
  linear_combination hr

theorem publicBatchWrapper86_f19005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 11) = a (.wire 81 35) * a (.virt 16176) := by
  have c59409 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59410 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59411 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_2
  simp only [← c59409, ← c59410, ← c59411] at e_968_2
  have hr := e_968_2
  linear_combination hr

theorem publicBatchWrapper86_f19006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 15) = a (.wire 81 35) * a (.virt 16177) := by
  have c59412 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59413 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59414 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_3
  simp only [← c59412, ← c59413, ← c59414] at e_968_3
  have hr := e_968_3
  linear_combination hr

theorem publicBatchWrapper86_f19007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 19) = a (.wire 81 35) * a (.virt 16178) := by
  have c59415 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59416 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59417 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_4
  simp only [← c59415, ← c59416, ← c59417] at e_968_4
  have hr := e_968_4
  linear_combination hr

theorem publicBatchWrapper86_f19008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 23) = a (.wire 81 35) * a (.virt 16179) := by
  have c59418 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59419 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59420 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_5
  simp only [← c59418, ← c59419, ← c59420] at e_968_5
  have hr := e_968_5
  linear_combination hr

theorem publicBatchWrapper86_f19009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 27) = a (.wire 81 35) * a (.virt 16180) := by
  have c59421 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59422 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59423 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_968_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_6
  simp only [← c59421, ← c59422, ← c59423] at e_968_6
  have hr := e_968_6
  linear_combination hr

theorem publicBatchWrapper86_f19010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 31) = a (.wire 81 35) * a (.virt 16181) := by
  have c59424 := (publicBatchWrapper86_copies1857 a h).1
  have c59425 := (publicBatchWrapper86_copies1857 a h).2.1
  have c59426 := (publicBatchWrapper86_copies1857 a h).2.2.1
  have e_968_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_7
  simp only [← c59424, ← c59425, ← c59426] at e_968_7
  have hr := e_968_7
  linear_combination hr

theorem publicBatchWrapper86_f19011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 35) = a (.wire 81 35) * a (.virt 16182) := by
  have c59427 := (publicBatchWrapper86_copies1857 a h).2.2.2.1
  have c59428 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.1
  have c59429 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.1
  have e_968_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_8
  simp only [← c59427, ← c59428, ← c59429] at e_968_8
  have hr := e_968_8
  linear_combination hr

theorem publicBatchWrapper86_f19012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 39) = a (.wire 81 35) * a (.virt 16183) := by
  have c59430 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.1
  have c59431 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.1
  have c59432 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.1
  have e_968_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_9
  simp only [← c59430, ← c59431, ← c59432] at e_968_9
  have hr := e_968_9
  linear_combination hr

theorem publicBatchWrapper86_f19013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 43) = a (.wire 81 35) * a (.virt 16184) := by
  have c59433 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.1
  have c59434 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59435 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_10
  simp only [← c59433, ← c59434, ← c59435] at e_968_10
  have hr := e_968_10
  linear_combination hr

theorem publicBatchWrapper86_f19014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 47) = a (.wire 81 35) * a (.virt 16185) := by
  have c59436 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59437 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59438 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_11
  simp only [← c59436, ← c59437, ← c59438] at e_968_11
  have hr := e_968_11
  linear_combination hr

theorem publicBatchWrapper86_f19015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 51) = a (.wire 81 35) * a (.virt 16186) := by
  have c59439 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59440 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59441 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_12
  simp only [← c59439, ← c59440, ← c59441] at e_968_12
  have hr := e_968_12
  linear_combination hr

theorem publicBatchWrapper86_f19016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 55) = a (.wire 81 35) * a (.virt 16187) := by
  have c59442 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59443 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59444 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_13
  simp only [← c59442, ← c59443, ← c59444] at e_968_13
  have hr := e_968_13
  linear_combination hr

theorem publicBatchWrapper86_f19017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 59) = a (.wire 81 35) * a (.virt 16188) := by
  have c59445 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59446 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59447 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_14
  simp only [← c59445, ← c59446, ← c59447] at e_968_14
  have hr := e_968_14
  linear_combination hr

theorem publicBatchWrapper86_f19018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 63) = a (.wire 81 35) * a (.virt 16189) := by
  have c59448 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59449 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59450 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_15
  simp only [← c59448, ← c59449, ← c59450] at e_968_15
  have hr := e_968_15
  linear_combination hr

theorem publicBatchWrapper86_f19019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 67) = a (.wire 81 35) * a (.virt 16190) := by
  have c59451 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59452 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59453 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_16
  simp only [← c59451, ← c59452, ← c59453] at e_968_16
  have hr := e_968_16
  linear_combination hr

theorem publicBatchWrapper86_f19020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 71) = a (.wire 81 35) * a (.virt 16191) := by
  have c59454 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59455 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59456 := (publicBatchWrapper86_copies1858 a h).1
  have e_968_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_17
  simp only [← c59454, ← c59455, ← c59456] at e_968_17
  have hr := e_968_17
  linear_combination hr

theorem publicBatchWrapper86_f19021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 75) = a (.wire 81 35) * a (.virt 16192) := by
  have c59457 := (publicBatchWrapper86_copies1858 a h).2.1
  have c59458 := (publicBatchWrapper86_copies1858 a h).2.2.1
  have c59459 := (publicBatchWrapper86_copies1858 a h).2.2.2.1
  have e_968_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_18
  simp only [← c59457, ← c59458, ← c59459] at e_968_18
  have hr := e_968_18
  linear_combination hr

theorem publicBatchWrapper86_f19022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 79) = a (.wire 81 35) * a (.virt 16193) := by
  have c59460 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.1
  have c59461 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.1
  have c59462 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.1
  have e_968_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_19
  simp only [← c59460, ← c59461, ← c59462] at e_968_19
  have hr := e_968_19
  linear_combination hr

theorem publicBatchWrapper86_f19023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 3) = a (.wire 81 35) * a (.virt 16194) := by
  have c59463 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.1
  have c59464 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.1
  have c59465 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.1
  have e_969_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_0
  simp only [← c59463, ← c59464, ← c59465] at e_969_0
  have hr := e_969_0
  linear_combination hr

theorem publicBatchWrapper86_f19024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 7) = a (.wire 81 35) * a (.virt 16195) := by
  have c59466 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59467 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59468 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_1
  simp only [← c59466, ← c59467, ← c59468] at e_969_1
  have hr := e_969_1
  linear_combination hr

theorem publicBatchWrapper86_f19025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 11) = a (.wire 81 35) * a (.virt 16196) := by
  have c59469 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59470 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59471 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_2
  simp only [← c59469, ← c59470, ← c59471] at e_969_2
  have hr := e_969_2
  linear_combination hr

theorem publicBatchWrapper86_f19026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 15) = a (.wire 81 35) * a (.virt 16197) := by
  have c59472 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59473 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59474 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_3
  simp only [← c59472, ← c59473, ← c59474] at e_969_3
  have hr := e_969_3
  linear_combination hr

theorem publicBatchWrapper86_f19027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 19) = a (.wire 81 35) * a (.virt 16198) := by
  have c59475 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59476 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59477 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_4
  simp only [← c59475, ← c59476, ← c59477] at e_969_4
  have hr := e_969_4
  linear_combination hr

theorem publicBatchWrapper86_f19028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 23) = a (.wire 81 35) * a (.virt 16199) := by
  have c59478 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59479 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59480 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_5
  simp only [← c59478, ← c59479, ← c59480] at e_969_5
  have hr := e_969_5
  linear_combination hr

theorem publicBatchWrapper86_f19029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 27) = a (.wire 81 35) * a (.virt 16200) := by
  have c59481 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59482 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59483 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_6
  simp only [← c59481, ← c59482, ← c59483] at e_969_6
  have hr := e_969_6
  linear_combination hr

theorem publicBatchWrapper86_f19030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 31) = a (.wire 81 35) * a (.virt 16201) := by
  have c59484 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59485 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59486 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_7
  simp only [← c59484, ← c59485, ← c59486] at e_969_7
  have hr := e_969_7
  linear_combination hr

theorem publicBatchWrapper86_f19031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 35) = a (.wire 81 71) * a (.virt 16370) := by
  have c59487 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59488 := (publicBatchWrapper86_copies1859 a h).1
  have c59489 := (publicBatchWrapper86_copies1859 a h).2.1
  have e_969_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_8
  simp only [← c59487, ← c59488, ← c59489] at e_969_8
  have hr := e_969_8
  linear_combination hr

theorem publicBatchWrapper86_f19032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 39) = a (.wire 81 71) * a (.virt 16371) := by
  have c59490 := (publicBatchWrapper86_copies1859 a h).2.2.1
  have c59491 := (publicBatchWrapper86_copies1859 a h).2.2.2.1
  have c59492 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.1
  have e_969_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_9
  simp only [← c59490, ← c59491, ← c59492] at e_969_9
  have hr := e_969_9
  linear_combination hr

theorem publicBatchWrapper86_f19033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 43) = a (.wire 81 71) * a (.virt 16372) := by
  have c59493 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.1
  have c59494 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.1
  have c59495 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.1
  have e_969_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_10
  simp only [← c59493, ← c59494, ← c59495] at e_969_10
  have hr := e_969_10
  linear_combination hr

theorem publicBatchWrapper86_f19034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 47) = a (.wire 81 71) * a (.virt 16373) := by
  have c59496 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.1
  have c59497 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.1
  have c59498 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_969_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_11
  simp only [← c59496, ← c59497, ← c59498] at e_969_11
  have hr := e_969_11
  linear_combination hr

theorem publicBatchWrapper86_f19035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 51) = a (.wire 81 71) * a (.virt 16374) := by
  have c59499 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59500 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59501 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_12
  simp only [← c59499, ← c59500, ← c59501] at e_969_12
  have hr := e_969_12
  linear_combination hr

theorem publicBatchWrapper86_f19036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 55) = a (.wire 81 71) * a (.virt 16375) := by
  have c59502 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59503 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59504 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_13
  simp only [← c59502, ← c59503, ← c59504] at e_969_13
  have hr := e_969_13
  linear_combination hr

theorem publicBatchWrapper86_f19037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 59) = a (.wire 81 71) * a (.virt 16376) := by
  have c59505 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59506 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59507 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_14
  simp only [← c59505, ← c59506, ← c59507] at e_969_14
  have hr := e_969_14
  linear_combination hr

theorem publicBatchWrapper86_f19038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 63) = a (.wire 81 71) * a (.virt 16377) := by
  have c59508 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59509 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59510 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_15
  simp only [← c59508, ← c59509, ← c59510] at e_969_15
  have hr := e_969_15
  linear_combination hr

theorem publicBatchWrapper86_f19039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 67) = a (.wire 81 71) * a (.virt 16378) := by
  have c59511 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59512 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59513 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_16
  simp only [← c59511, ← c59512, ← c59513] at e_969_16
  have hr := e_969_16
  linear_combination hr

theorem publicBatchWrapper86_f19040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 71) = a (.wire 81 71) * a (.virt 16379) := by
  have c59514 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59515 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59516 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_17
  simp only [← c59514, ← c59515, ← c59516] at e_969_17
  have hr := e_969_17
  linear_combination hr

theorem publicBatchWrapper86_f19041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 75) = a (.wire 81 71) * a (.virt 16380) := by
  have c59517 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59518 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59519 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_969_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_18
  simp only [← c59517, ← c59518, ← c59519] at e_969_18
  have hr := e_969_18
  linear_combination hr

theorem publicBatchWrapper86_f19042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 79) = a (.wire 81 71) * a (.virt 16381) := by
  have c59520 := (publicBatchWrapper86_copies1860 a h).1
  have c59521 := (publicBatchWrapper86_copies1860 a h).2.1
  have c59522 := (publicBatchWrapper86_copies1860 a h).2.2.1
  have e_969_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_19
  simp only [← c59520, ← c59521, ← c59522] at e_969_19
  have hr := e_969_19
  linear_combination hr

theorem publicBatchWrapper86_f19043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 3) = a (.wire 81 71) * a (.virt 16382) := by
  have c59523 := (publicBatchWrapper86_copies1860 a h).2.2.2.1
  have c59524 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.1
  have c59525 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.1
  have e_970_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_0
  simp only [← c59523, ← c59524, ← c59525] at e_970_0
  have hr := e_970_0
  linear_combination hr

theorem publicBatchWrapper86_f19044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 7) = a (.wire 81 71) * a (.virt 16383) := by
  have c59526 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.1
  have c59527 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.1
  have c59528 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.1
  have e_970_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_1
  simp only [← c59526, ← c59527, ← c59528] at e_970_1
  have hr := e_970_1
  linear_combination hr

theorem publicBatchWrapper86_f19045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 11) = a (.wire 81 71) * a (.virt 16384) := by
  have c59529 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.1
  have c59530 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59531 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_2
  simp only [← c59529, ← c59530, ← c59531] at e_970_2
  have hr := e_970_2
  linear_combination hr

theorem publicBatchWrapper86_f19046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 15) = a (.wire 81 71) * a (.virt 16385) := by
  have c59532 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59533 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59534 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_3
  simp only [← c59532, ← c59533, ← c59534] at e_970_3
  have hr := e_970_3
  linear_combination hr

theorem publicBatchWrapper86_f19047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 19) = a (.wire 81 71) * a (.virt 16386) := by
  have c59535 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59536 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59537 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_4
  simp only [← c59535, ← c59536, ← c59537] at e_970_4
  have hr := e_970_4
  linear_combination hr

theorem publicBatchWrapper86_f19048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 23) = a (.wire 81 71) * a (.virt 16387) := by
  have c59538 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59539 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59540 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_5
  simp only [← c59538, ← c59539, ← c59540] at e_970_5
  have hr := e_970_5
  linear_combination hr

theorem publicBatchWrapper86_f19049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 27) = a (.wire 81 71) * a (.virt 16388) := by
  have c59541 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59542 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59543 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_6
  simp only [← c59541, ← c59542, ← c59543] at e_970_6
  have hr := e_970_6
  linear_combination hr

theorem publicBatchWrapper86_f19050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 31) = a (.wire 81 71) * a (.virt 16389) := by
  have c59544 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59545 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59546 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_7
  simp only [← c59544, ← c59545, ← c59546] at e_970_7
  have hr := e_970_7
  linear_combination hr

theorem publicBatchWrapper86_f19051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 35) = a (.wire 81 71) * a (.virt 16390) := by
  have c59547 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59548 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59549 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_8
  simp only [← c59547, ← c59548, ← c59549] at e_970_8
  have hr := e_970_8
  linear_combination hr

theorem publicBatchWrapper86_f19052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 39) = a (.wire 81 71) * a (.virt 16391) := by
  have c59550 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59551 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59552 := (publicBatchWrapper86_copies1861 a h).1
  have e_970_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_9
  simp only [← c59550, ← c59551, ← c59552] at e_970_9
  have hr := e_970_9
  linear_combination hr

theorem publicBatchWrapper86_f19053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 43) = a (.wire 81 71) * a (.virt 16392) := by
  have c59553 := (publicBatchWrapper86_copies1861 a h).2.1
  have c59554 := (publicBatchWrapper86_copies1861 a h).2.2.1
  have c59555 := (publicBatchWrapper86_copies1861 a h).2.2.2.1
  have e_970_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_10
  simp only [← c59553, ← c59554, ← c59555] at e_970_10
  have hr := e_970_10
  linear_combination hr

theorem publicBatchWrapper86_f19054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 47) = a (.wire 81 71) * a (.virt 16393) := by
  have c59556 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.1
  have c59557 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.1
  have c59558 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.1
  have e_970_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_11
  simp only [← c59556, ← c59557, ← c59558] at e_970_11
  have hr := e_970_11
  linear_combination hr

theorem publicBatchWrapper86_f19055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 51) = a (.wire 81 71) * a (.virt 16394) := by
  have c59559 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.1
  have c59560 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.1
  have c59561 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.1
  have e_970_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_12
  simp only [← c59559, ← c59560, ← c59561] at e_970_12
  have hr := e_970_12
  linear_combination hr

theorem publicBatchWrapper86_f19056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 55) = a (.wire 81 71) * a (.virt 16395) := by
  have c59562 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59563 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59564 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_13
  simp only [← c59562, ← c59563, ← c59564] at e_970_13
  have hr := e_970_13
  linear_combination hr

theorem publicBatchWrapper86_f19057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 59) = a (.wire 81 71) * a (.virt 16396) := by
  have c59565 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59566 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59567 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_14
  simp only [← c59565, ← c59566, ← c59567] at e_970_14
  have hr := e_970_14
  linear_combination hr

theorem publicBatchWrapper86_f19058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 63) = a (.wire 81 71) * a (.virt 16397) := by
  have c59568 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59569 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59570 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_15
  simp only [← c59568, ← c59569, ← c59570] at e_970_15
  have hr := e_970_15
  linear_combination hr

theorem publicBatchWrapper86_f19059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 67) = a (.wire 81 71) * a (.virt 16398) := by
  have c59571 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59572 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59573 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_16
  simp only [← c59571, ← c59572, ← c59573] at e_970_16
  have hr := e_970_16
  linear_combination hr

theorem publicBatchWrapper86_f19060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 71) = a (.wire 81 71) * a (.virt 16399) := by
  have c59574 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59575 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59576 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_17
  simp only [← c59574, ← c59575, ← c59576] at e_970_17
  have hr := e_970_17
  linear_combination hr

theorem publicBatchWrapper86_f19061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 75) = a (.wire 81 71) * a (.virt 16400) := by
  have c59577 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59578 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59579 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_18
  simp only [← c59577, ← c59578, ← c59579] at e_970_18
  have hr := e_970_18
  linear_combination hr

theorem publicBatchWrapper86_f19062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 79) = a (.wire 81 71) * a (.virt 16401) := by
  have c59580 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59581 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59582 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_19
  simp only [← c59580, ← c59581, ← c59582] at e_970_19
  have hr := e_970_19
  linear_combination hr

theorem publicBatchWrapper86_f19063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 3) = a (.wire 83 27) * a (.virt 16570) := by
  have c59583 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59584 := (publicBatchWrapper86_copies1862 a h).1
  have c59585 := (publicBatchWrapper86_copies1862 a h).2.1
  have e_971_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_0
  simp only [← c59583, ← c59584, ← c59585] at e_971_0
  have hr := e_971_0
  linear_combination hr

theorem publicBatchWrapper86_f19064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 7) = a (.wire 83 27) * a (.virt 16571) := by
  have c59586 := (publicBatchWrapper86_copies1862 a h).2.2.1
  have c59587 := (publicBatchWrapper86_copies1862 a h).2.2.2.1
  have c59588 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.1
  have e_971_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_1
  simp only [← c59586, ← c59587, ← c59588] at e_971_1
  have hr := e_971_1
  linear_combination hr

theorem publicBatchWrapper86_f19065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 11) = a (.wire 83 27) * a (.virt 16572) := by
  have c59589 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.1
  have c59590 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.1
  have c59591 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.1
  have e_971_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_2
  simp only [← c59589, ← c59590, ← c59591] at e_971_2
  have hr := e_971_2
  linear_combination hr

theorem publicBatchWrapper86_f19066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 15) = a (.wire 83 27) * a (.virt 16573) := by
  have c59592 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.1
  have c59593 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.1
  have c59594 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_971_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_3
  simp only [← c59592, ← c59593, ← c59594] at e_971_3
  have hr := e_971_3
  linear_combination hr

theorem publicBatchWrapper86_f19067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 19) = a (.wire 83 27) * a (.virt 16574) := by
  have c59595 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59596 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59597 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_4
  simp only [← c59595, ← c59596, ← c59597] at e_971_4
  have hr := e_971_4
  linear_combination hr

theorem publicBatchWrapper86_f19068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 23) = a (.wire 83 27) * a (.virt 16575) := by
  have c59598 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59599 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59600 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_5
  simp only [← c59598, ← c59599, ← c59600] at e_971_5
  have hr := e_971_5
  linear_combination hr

theorem publicBatchWrapper86_f19069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 27) = a (.wire 83 27) * a (.virt 16576) := by
  have c59601 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59602 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59603 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_6
  simp only [← c59601, ← c59602, ← c59603] at e_971_6
  have hr := e_971_6
  linear_combination hr

theorem publicBatchWrapper86_f19070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 31) = a (.wire 83 27) * a (.virt 16577) := by
  have c59604 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59605 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59606 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_7
  simp only [← c59604, ← c59605, ← c59606] at e_971_7
  have hr := e_971_7
  linear_combination hr

theorem publicBatchWrapper86_f19071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 35) = a (.wire 83 27) * a (.virt 16578) := by
  have c59607 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59608 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59609 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_8
  simp only [← c59607, ← c59608, ← c59609] at e_971_8
  have hr := e_971_8
  linear_combination hr

theorem publicBatchWrapper86_f19072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 39) = a (.wire 83 27) * a (.virt 16579) := by
  have c59610 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59611 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59612 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_9
  simp only [← c59610, ← c59611, ← c59612] at e_971_9
  have hr := e_971_9
  linear_combination hr

theorem publicBatchWrapper86_f19073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 43) = a (.wire 83 27) * a (.virt 16580) := by
  have c59613 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59614 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59615 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_971_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_10
  simp only [← c59613, ← c59614, ← c59615] at e_971_10
  have hr := e_971_10
  linear_combination hr

theorem publicBatchWrapper86_f19074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 47) = a (.wire 83 27) * a (.virt 16581) := by
  have c59616 := (publicBatchWrapper86_copies1863 a h).1
  have c59617 := (publicBatchWrapper86_copies1863 a h).2.1
  have c59618 := (publicBatchWrapper86_copies1863 a h).2.2.1
  have e_971_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_11
  simp only [← c59616, ← c59617, ← c59618] at e_971_11
  have hr := e_971_11
  linear_combination hr

theorem publicBatchWrapper86_f19075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 51) = a (.wire 83 27) * a (.virt 16582) := by
  have c59619 := (publicBatchWrapper86_copies1863 a h).2.2.2.1
  have c59620 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.1
  have c59621 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.1
  have e_971_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_12
  simp only [← c59619, ← c59620, ← c59621] at e_971_12
  have hr := e_971_12
  linear_combination hr

theorem publicBatchWrapper86_f19076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 55) = a (.wire 83 27) * a (.virt 16583) := by
  have c59622 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.1
  have c59623 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.1
  have c59624 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.1
  have e_971_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_13
  simp only [← c59622, ← c59623, ← c59624] at e_971_13
  have hr := e_971_13
  linear_combination hr

theorem publicBatchWrapper86_f19077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 59) = a (.wire 83 27) * a (.virt 16584) := by
  have c59625 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.1
  have c59626 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59627 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_14
  simp only [← c59625, ← c59626, ← c59627] at e_971_14
  have hr := e_971_14
  linear_combination hr

theorem publicBatchWrapper86_f19078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 63) = a (.wire 83 27) * a (.virt 16585) := by
  have c59628 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59629 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59630 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_15
  simp only [← c59628, ← c59629, ← c59630] at e_971_15
  have hr := e_971_15
  linear_combination hr

theorem publicBatchWrapper86_f19079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 67) = a (.wire 83 27) * a (.virt 16586) := by
  have c59631 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59632 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59633 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_16
  simp only [← c59631, ← c59632, ← c59633] at e_971_16
  have hr := e_971_16
  linear_combination hr

theorem publicBatchWrapper86_f19080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 71) = a (.wire 83 27) * a (.virt 16587) := by
  have c59634 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59635 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59636 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_17
  simp only [← c59634, ← c59635, ← c59636] at e_971_17
  have hr := e_971_17
  linear_combination hr

theorem publicBatchWrapper86_f19081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 75) = a (.wire 83 27) * a (.virt 16588) := by
  have c59637 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59638 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59639 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_18
  simp only [← c59637, ← c59638, ← c59639] at e_971_18
  have hr := e_971_18
  linear_combination hr

theorem publicBatchWrapper86_f19082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 79) = a (.wire 83 27) * a (.virt 16589) := by
  have c59640 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59641 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59642 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_19
  simp only [← c59640, ← c59641, ← c59642] at e_971_19
  have hr := e_971_19
  linear_combination hr

theorem publicBatchWrapper86_f19083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 3) = a (.wire 83 27) * a (.virt 16590) := by
  have c59643 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59644 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59645 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_0
  simp only [← c59643, ← c59644, ← c59645] at e_972_0
  have hr := e_972_0
  linear_combination hr

theorem publicBatchWrapper86_f19084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 7) = a (.wire 83 27) * a (.virt 16591) := by
  have c59646 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59647 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59648 := (publicBatchWrapper86_copies1864 a h).1
  have e_972_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_1
  simp only [← c59646, ← c59647, ← c59648] at e_972_1
  have hr := e_972_1
  linear_combination hr

theorem publicBatchWrapper86_f19085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 11) = a (.wire 83 27) * a (.virt 16592) := by
  have c59649 := (publicBatchWrapper86_copies1864 a h).2.1
  have c59650 := (publicBatchWrapper86_copies1864 a h).2.2.1
  have c59651 := (publicBatchWrapper86_copies1864 a h).2.2.2.1
  have e_972_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_2
  simp only [← c59649, ← c59650, ← c59651] at e_972_2
  have hr := e_972_2
  linear_combination hr

theorem publicBatchWrapper86_f19086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 15) = a (.wire 83 27) * a (.virt 16593) := by
  have c59652 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.1
  have c59653 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.1
  have c59654 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.1
  have e_972_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_3
  simp only [← c59652, ← c59653, ← c59654] at e_972_3
  have hr := e_972_3
  linear_combination hr

theorem publicBatchWrapper86_f19087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 19) = a (.wire 83 27) * a (.virt 16594) := by
  have c59655 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.1
  have c59656 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.1
  have c59657 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.1
  have e_972_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_4
  simp only [← c59655, ← c59656, ← c59657] at e_972_4
  have hr := e_972_4
  linear_combination hr

theorem publicBatchWrapper86_f19088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 23) = a (.wire 83 27) * a (.virt 16595) := by
  have c59658 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59659 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59660 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_5
  simp only [← c59658, ← c59659, ← c59660] at e_972_5
  have hr := e_972_5
  linear_combination hr

theorem publicBatchWrapper86_f19089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 27) = a (.wire 83 27) * a (.virt 16596) := by
  have c59661 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59662 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59663 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_6
  simp only [← c59661, ← c59662, ← c59663] at e_972_6
  have hr := e_972_6
  linear_combination hr

theorem publicBatchWrapper86_f19090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 31) = a (.wire 83 27) * a (.virt 16597) := by
  have c59664 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59665 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59666 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_7
  simp only [← c59664, ← c59665, ← c59666] at e_972_7
  have hr := e_972_7
  linear_combination hr

theorem publicBatchWrapper86_f19091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 35) = a (.wire 83 27) * a (.virt 16598) := by
  have c59667 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59668 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59669 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_8
  simp only [← c59667, ← c59668, ← c59669] at e_972_8
  have hr := e_972_8
  linear_combination hr

theorem publicBatchWrapper86_f19092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 39) = a (.wire 83 27) * a (.virt 16599) := by
  have c59670 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59671 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59672 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_9
  simp only [← c59670, ← c59671, ← c59672] at e_972_9
  have hr := e_972_9
  linear_combination hr

theorem publicBatchWrapper86_f19093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 43) = a (.wire 83 27) * a (.virt 16600) := by
  have c59673 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59674 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59675 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_10
  simp only [← c59673, ← c59674, ← c59675] at e_972_10
  have hr := e_972_10
  linear_combination hr

theorem publicBatchWrapper86_f19094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 47) = a (.wire 83 27) * a (.virt 16601) := by
  have c59676 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59677 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59678 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_11
  simp only [← c59676, ← c59677, ← c59678] at e_972_11
  have hr := e_972_11
  linear_combination hr

theorem publicBatchWrapper86_f19095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 51) = a (.wire 83 63) * a (.virt 16770) := by
  have c59679 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59680 := (publicBatchWrapper86_copies1865 a h).1
  have c59681 := (publicBatchWrapper86_copies1865 a h).2.1
  have e_972_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_12
  simp only [← c59679, ← c59680, ← c59681] at e_972_12
  have hr := e_972_12
  linear_combination hr

theorem publicBatchWrapper86_f19096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 55) = a (.wire 83 63) * a (.virt 16771) := by
  have c59682 := (publicBatchWrapper86_copies1865 a h).2.2.1
  have c59683 := (publicBatchWrapper86_copies1865 a h).2.2.2.1
  have c59684 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.1
  have e_972_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_13
  simp only [← c59682, ← c59683, ← c59684] at e_972_13
  have hr := e_972_13
  linear_combination hr

theorem publicBatchWrapper86_f19097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 59) = a (.wire 83 63) * a (.virt 16772) := by
  have c59685 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.1
  have c59686 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.1
  have c59687 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.1
  have e_972_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_14
  simp only [← c59685, ← c59686, ← c59687] at e_972_14
  have hr := e_972_14
  linear_combination hr

theorem publicBatchWrapper86_f19098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 63) = a (.wire 83 63) * a (.virt 16773) := by
  have c59688 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.1
  have c59689 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.1
  have c59690 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_972_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_15
  simp only [← c59688, ← c59689, ← c59690] at e_972_15
  have hr := e_972_15
  linear_combination hr

theorem publicBatchWrapper86_f19099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 67) = a (.wire 83 63) * a (.virt 16774) := by
  have c59691 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59692 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59693 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_16
  simp only [← c59691, ← c59692, ← c59693] at e_972_16
  have hr := e_972_16
  linear_combination hr

theorem publicBatchWrapper86_f19100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 71) = a (.wire 83 63) * a (.virt 16775) := by
  have c59694 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59695 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59696 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_17
  simp only [← c59694, ← c59695, ← c59696] at e_972_17
  have hr := e_972_17
  linear_combination hr

theorem publicBatchWrapper86_f19101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 75) = a (.wire 83 63) * a (.virt 16776) := by
  have c59697 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59698 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59699 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_18
  simp only [← c59697, ← c59698, ← c59699] at e_972_18
  have hr := e_972_18
  linear_combination hr

theorem publicBatchWrapper86_f19102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 79) = a (.wire 83 63) * a (.virt 16777) := by
  have c59700 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59701 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59702 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_19
  simp only [← c59700, ← c59701, ← c59702] at e_972_19
  have hr := e_972_19
  linear_combination hr

theorem publicBatchWrapper86_f19103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 3) = a (.wire 83 63) * a (.virt 16778) := by
  have c59703 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59704 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59705 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_0
  simp only [← c59703, ← c59704, ← c59705] at e_973_0
  have hr := e_973_0
  linear_combination hr

theorem publicBatchWrapper86_f19104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 7) = a (.wire 83 63) * a (.virt 16779) := by
  have c59706 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59707 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59708 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_1
  simp only [← c59706, ← c59707, ← c59708] at e_973_1
  have hr := e_973_1
  linear_combination hr

theorem publicBatchWrapper86_f19105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 11) = a (.wire 83 63) * a (.virt 16780) := by
  have c59709 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59710 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59711 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_973_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_2
  simp only [← c59709, ← c59710, ← c59711] at e_973_2
  have hr := e_973_2
  linear_combination hr

theorem publicBatchWrapper86_f19106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 15) = a (.wire 83 63) * a (.virt 16781) := by
  have c59712 := (publicBatchWrapper86_copies1866 a h).1
  have c59713 := (publicBatchWrapper86_copies1866 a h).2.1
  have c59714 := (publicBatchWrapper86_copies1866 a h).2.2.1
  have e_973_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_3
  simp only [← c59712, ← c59713, ← c59714] at e_973_3
  have hr := e_973_3
  linear_combination hr

theorem publicBatchWrapper86_f19107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 19) = a (.wire 83 63) * a (.virt 16782) := by
  have c59715 := (publicBatchWrapper86_copies1866 a h).2.2.2.1
  have c59716 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.1
  have c59717 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.1
  have e_973_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_4
  simp only [← c59715, ← c59716, ← c59717] at e_973_4
  have hr := e_973_4
  linear_combination hr

theorem publicBatchWrapper86_f19108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 23) = a (.wire 83 63) * a (.virt 16783) := by
  have c59718 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.1
  have c59719 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.1
  have c59720 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.1
  have e_973_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_5
  simp only [← c59718, ← c59719, ← c59720] at e_973_5
  have hr := e_973_5
  linear_combination hr

theorem publicBatchWrapper86_f19109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 27) = a (.wire 83 63) * a (.virt 16784) := by
  have c59721 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.1
  have c59722 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59723 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_6
  simp only [← c59721, ← c59722, ← c59723] at e_973_6
  have hr := e_973_6
  linear_combination hr

theorem publicBatchWrapper86_f19110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 31) = a (.wire 83 63) * a (.virt 16785) := by
  have c59724 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59725 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59726 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_7
  simp only [← c59724, ← c59725, ← c59726] at e_973_7
  have hr := e_973_7
  linear_combination hr

theorem publicBatchWrapper86_f19111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 35) = a (.wire 83 63) * a (.virt 16786) := by
  have c59727 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59728 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59729 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_8
  simp only [← c59727, ← c59728, ← c59729] at e_973_8
  have hr := e_973_8
  linear_combination hr

theorem publicBatchWrapper86_f19112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 39) = a (.wire 83 63) * a (.virt 16787) := by
  have c59730 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59731 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59732 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_9
  simp only [← c59730, ← c59731, ← c59732] at e_973_9
  have hr := e_973_9
  linear_combination hr

theorem publicBatchWrapper86_f19113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 43) = a (.wire 83 63) * a (.virt 16788) := by
  have c59733 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59734 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59735 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_10
  simp only [← c59733, ← c59734, ← c59735] at e_973_10
  have hr := e_973_10
  linear_combination hr

theorem publicBatchWrapper86_f19114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 47) = a (.wire 83 63) * a (.virt 16789) := by
  have c59736 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59737 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59738 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_11
  simp only [← c59736, ← c59737, ← c59738] at e_973_11
  have hr := e_973_11
  linear_combination hr

theorem publicBatchWrapper86_f19115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 51) = a (.wire 83 63) * a (.virt 16790) := by
  have c59739 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59740 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59741 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_12
  simp only [← c59739, ← c59740, ← c59741] at e_973_12
  have hr := e_973_12
  linear_combination hr

theorem publicBatchWrapper86_f19116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 55) = a (.wire 83 63) * a (.virt 16791) := by
  have c59742 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59743 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59744 := (publicBatchWrapper86_copies1867 a h).1
  have e_973_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_13
  simp only [← c59742, ← c59743, ← c59744] at e_973_13
  have hr := e_973_13
  linear_combination hr

theorem publicBatchWrapper86_f19117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 59) = a (.wire 83 63) * a (.virt 16792) := by
  have c59745 := (publicBatchWrapper86_copies1867 a h).2.1
  have c59746 := (publicBatchWrapper86_copies1867 a h).2.2.1
  have c59747 := (publicBatchWrapper86_copies1867 a h).2.2.2.1
  have e_973_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_14
  simp only [← c59745, ← c59746, ← c59747] at e_973_14
  have hr := e_973_14
  linear_combination hr

theorem publicBatchWrapper86_f19118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 63) = a (.wire 83 63) * a (.virt 16793) := by
  have c59748 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.1
  have c59749 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.1
  have c59750 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.1
  have e_973_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_15
  simp only [← c59748, ← c59749, ← c59750] at e_973_15
  have hr := e_973_15
  linear_combination hr

theorem publicBatchWrapper86_f19119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 67) = a (.wire 83 63) * a (.virt 16794) := by
  have c59751 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.1
  have c59752 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.1
  have c59753 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.1
  have e_973_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_16
  simp only [← c59751, ← c59752, ← c59753] at e_973_16
  have hr := e_973_16
  linear_combination hr

theorem publicBatchWrapper86_f19120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 71) = a (.wire 83 63) * a (.virt 16795) := by
  have c59754 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59755 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59756 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_17
  simp only [← c59754, ← c59755, ← c59756] at e_973_17
  have hr := e_973_17
  linear_combination hr

theorem publicBatchWrapper86_f19121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 75) = a (.wire 83 63) * a (.virt 16796) := by
  have c59757 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59758 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59759 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_18
  simp only [← c59757, ← c59758, ← c59759] at e_973_18
  have hr := e_973_18
  linear_combination hr

theorem publicBatchWrapper86_f19122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 79) = a (.wire 83 63) * a (.virt 16797) := by
  have c59760 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59761 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59762 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_19
  simp only [← c59760, ← c59761, ← c59762] at e_973_19
  have hr := e_973_19
  linear_combination hr

theorem publicBatchWrapper86_f19123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 3) = a (.wire 83 63) * a (.virt 16798) := by
  have c59763 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59764 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59765 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_0
  simp only [← c59763, ← c59764, ← c59765] at e_974_0
  have hr := e_974_0
  linear_combination hr

theorem publicBatchWrapper86_f19124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 7) = a (.wire 83 63) * a (.virt 16799) := by
  have c59766 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59767 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59768 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_1
  simp only [← c59766, ← c59767, ← c59768] at e_974_1
  have hr := e_974_1
  linear_combination hr

theorem publicBatchWrapper86_f19125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 11) = a (.wire 83 63) * a (.virt 16800) := by
  have c59769 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59770 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59771 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_2
  simp only [← c59769, ← c59770, ← c59771] at e_974_2
  have hr := e_974_2
  linear_combination hr

theorem publicBatchWrapper86_f19126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 15) = a (.wire 83 63) * a (.virt 16801) := by
  have c59772 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59773 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59774 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_3
  simp only [← c59772, ← c59773, ← c59774] at e_974_3
  have hr := e_974_3
  linear_combination hr

theorem publicBatchWrapper86_f19127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 19) = a (.wire 86 19) * a (.virt 16970) := by
  have c59775 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59776 := (publicBatchWrapper86_copies1868 a h).1
  have c59777 := (publicBatchWrapper86_copies1868 a h).2.1
  have e_974_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_4
  simp only [← c59775, ← c59776, ← c59777] at e_974_4
  have hr := e_974_4
  linear_combination hr

theorem publicBatchWrapper86_f19128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 23) = a (.wire 86 19) * a (.virt 16971) := by
  have c59778 := (publicBatchWrapper86_copies1868 a h).2.2.1
  have c59779 := (publicBatchWrapper86_copies1868 a h).2.2.2.1
  have c59780 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.1
  have e_974_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_5
  simp only [← c59778, ← c59779, ← c59780] at e_974_5
  have hr := e_974_5
  linear_combination hr

theorem publicBatchWrapper86_f19129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 27) = a (.wire 86 19) * a (.virt 16972) := by
  have c59781 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.1
  have c59782 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.1
  have c59783 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.1
  have e_974_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_6
  simp only [← c59781, ← c59782, ← c59783] at e_974_6
  have hr := e_974_6
  linear_combination hr

theorem publicBatchWrapper86_f19130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 31) = a (.wire 86 19) * a (.virt 16973) := by
  have c59784 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.1
  have c59785 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.1
  have c59786 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_974_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_7
  simp only [← c59784, ← c59785, ← c59786] at e_974_7
  have hr := e_974_7
  linear_combination hr

theorem publicBatchWrapper86_f19131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 35) = a (.wire 86 19) * a (.virt 16974) := by
  have c59787 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59788 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59789 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_8
  simp only [← c59787, ← c59788, ← c59789] at e_974_8
  have hr := e_974_8
  linear_combination hr

theorem publicBatchWrapper86_f19132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 39) = a (.wire 86 19) * a (.virt 16975) := by
  have c59790 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59791 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59792 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_9
  simp only [← c59790, ← c59791, ← c59792] at e_974_9
  have hr := e_974_9
  linear_combination hr

theorem publicBatchWrapper86_f19133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 43) = a (.wire 86 19) * a (.virt 16976) := by
  have c59793 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59794 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59795 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_10
  simp only [← c59793, ← c59794, ← c59795] at e_974_10
  have hr := e_974_10
  linear_combination hr

theorem publicBatchWrapper86_f19134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 47) = a (.wire 86 19) * a (.virt 16977) := by
  have c59796 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59797 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59798 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_11
  simp only [← c59796, ← c59797, ← c59798] at e_974_11
  have hr := e_974_11
  linear_combination hr

theorem publicBatchWrapper86_f19135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 51) = a (.wire 86 19) * a (.virt 16978) := by
  have c59799 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59800 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59801 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_12
  simp only [← c59799, ← c59800, ← c59801] at e_974_12
  have hr := e_974_12
  linear_combination hr

theorem publicBatchWrapper86_f19136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 55) = a (.wire 86 19) * a (.virt 16979) := by
  have c59802 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59803 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59804 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_13
  simp only [← c59802, ← c59803, ← c59804] at e_974_13
  have hr := e_974_13
  linear_combination hr

theorem publicBatchWrapper86_f19137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 59) = a (.wire 86 19) * a (.virt 16980) := by
  have c59805 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59806 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59807 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_974_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_14
  simp only [← c59805, ← c59806, ← c59807] at e_974_14
  have hr := e_974_14
  linear_combination hr

theorem publicBatchWrapper86_f19138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 63) = a (.wire 86 19) * a (.virt 16981) := by
  have c59808 := (publicBatchWrapper86_copies1869 a h).1
  have c59809 := (publicBatchWrapper86_copies1869 a h).2.1
  have c59810 := (publicBatchWrapper86_copies1869 a h).2.2.1
  have e_974_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_15
  simp only [← c59808, ← c59809, ← c59810] at e_974_15
  have hr := e_974_15
  linear_combination hr

theorem publicBatchWrapper86_f19139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 67) = a (.wire 86 19) * a (.virt 16982) := by
  have c59811 := (publicBatchWrapper86_copies1869 a h).2.2.2.1
  have c59812 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.1
  have c59813 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.1
  have e_974_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_16
  simp only [← c59811, ← c59812, ← c59813] at e_974_16
  have hr := e_974_16
  linear_combination hr

theorem publicBatchWrapper86_f19140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 71) = a (.wire 86 19) * a (.virt 16983) := by
  have c59814 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.1
  have c59815 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.1
  have c59816 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.1
  have e_974_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_17
  simp only [← c59814, ← c59815, ← c59816] at e_974_17
  have hr := e_974_17
  linear_combination hr

theorem publicBatchWrapper86_f19141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 75) = a (.wire 86 19) * a (.virt 16984) := by
  have c59817 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.1
  have c59818 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59819 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_18
  simp only [← c59817, ← c59818, ← c59819] at e_974_18
  have hr := e_974_18
  linear_combination hr

theorem publicBatchWrapper86_f19142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 79) = a (.wire 86 19) * a (.virt 16985) := by
  have c59820 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59821 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59822 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_19
  simp only [← c59820, ← c59821, ← c59822] at e_974_19
  have hr := e_974_19
  linear_combination hr

theorem publicBatchWrapper86_f19143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 3) = a (.wire 86 19) * a (.virt 16986) := by
  have c59823 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59824 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59825 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_0
  simp only [← c59823, ← c59824, ← c59825] at e_975_0
  have hr := e_975_0
  linear_combination hr

theorem publicBatchWrapper86_f19144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 7) = a (.wire 86 19) * a (.virt 16987) := by
  have c59826 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59827 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59828 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_1
  simp only [← c59826, ← c59827, ← c59828] at e_975_1
  have hr := e_975_1
  linear_combination hr

theorem publicBatchWrapper86_f19145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 11) = a (.wire 86 19) * a (.virt 16988) := by
  have c59829 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59830 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59831 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_2
  simp only [← c59829, ← c59830, ← c59831] at e_975_2
  have hr := e_975_2
  linear_combination hr

theorem publicBatchWrapper86_f19146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 15) = a (.wire 86 19) * a (.virt 16989) := by
  have c59832 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59833 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59834 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_3
  simp only [← c59832, ← c59833, ← c59834] at e_975_3
  have hr := e_975_3
  linear_combination hr

theorem publicBatchWrapper86_f19147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 19) = a (.wire 86 19) * a (.virt 16990) := by
  have c59835 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59836 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59837 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_4
  simp only [← c59835, ← c59836, ← c59837] at e_975_4
  have hr := e_975_4
  linear_combination hr

theorem publicBatchWrapper86_f19148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 23) = a (.wire 86 19) * a (.virt 16991) := by
  have c59838 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59839 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59840 := (publicBatchWrapper86_copies1870 a h).1
  have e_975_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_5
  simp only [← c59838, ← c59839, ← c59840] at e_975_5
  have hr := e_975_5
  linear_combination hr

theorem publicBatchWrapper86_f19149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 27) = a (.wire 86 19) * a (.virt 16992) := by
  have c59841 := (publicBatchWrapper86_copies1870 a h).2.1
  have c59842 := (publicBatchWrapper86_copies1870 a h).2.2.1
  have c59843 := (publicBatchWrapper86_copies1870 a h).2.2.2.1
  have e_975_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_6
  simp only [← c59841, ← c59842, ← c59843] at e_975_6
  have hr := e_975_6
  linear_combination hr

theorem publicBatchWrapper86_f19150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 31) = a (.wire 86 19) * a (.virt 16993) := by
  have c59844 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.1
  have c59845 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.1
  have c59846 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.1
  have e_975_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_7
  simp only [← c59844, ← c59845, ← c59846] at e_975_7
  have hr := e_975_7
  linear_combination hr

theorem publicBatchWrapper86_f19151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 35) = a (.wire 86 19) * a (.virt 16994) := by
  have c59847 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.1
  have c59848 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.1
  have c59849 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.1
  have e_975_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_8
  simp only [← c59847, ← c59848, ← c59849] at e_975_8
  have hr := e_975_8
  linear_combination hr

theorem publicBatchWrapper86_f19152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 39) = a (.wire 86 19) * a (.virt 16995) := by
  have c59850 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59851 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59852 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_9
  simp only [← c59850, ← c59851, ← c59852] at e_975_9
  have hr := e_975_9
  linear_combination hr

theorem publicBatchWrapper86_f19153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 43) = a (.wire 86 19) * a (.virt 16996) := by
  have c59853 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59854 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59855 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_10
  simp only [← c59853, ← c59854, ← c59855] at e_975_10
  have hr := e_975_10
  linear_combination hr

theorem publicBatchWrapper86_f19154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 47) = a (.wire 86 19) * a (.virt 16997) := by
  have c59856 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59857 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59858 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_11
  simp only [← c59856, ← c59857, ← c59858] at e_975_11
  have hr := e_975_11
  linear_combination hr

theorem publicBatchWrapper86_f19155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 51) = a (.wire 86 19) * a (.virt 16998) := by
  have c59859 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59860 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59861 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_12
  simp only [← c59859, ← c59860, ← c59861] at e_975_12
  have hr := e_975_12
  linear_combination hr

theorem publicBatchWrapper86_f19156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 55) = a (.wire 86 19) * a (.virt 16999) := by
  have c59862 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59863 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59864 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_13
  simp only [← c59862, ← c59863, ← c59864] at e_975_13
  have hr := e_975_13
  linear_combination hr

theorem publicBatchWrapper86_f19157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 59) = a (.wire 86 19) * a (.virt 17000) := by
  have c59865 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59866 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59867 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_14
  simp only [← c59865, ← c59866, ← c59867] at e_975_14
  have hr := e_975_14
  linear_combination hr

theorem publicBatchWrapper86_f19158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 63) = a (.wire 86 19) * a (.virt 17001) := by
  have c59868 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59869 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59870 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_15
  simp only [← c59868, ← c59869, ← c59870] at e_975_15
  have hr := e_975_15
  linear_combination hr

theorem publicBatchWrapper86_f19159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 67) = a (.wire 86 55) * a (.virt 17170) := by
  have c59871 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59872 := (publicBatchWrapper86_copies1871 a h).1
  have c59873 := (publicBatchWrapper86_copies1871 a h).2.1
  have e_975_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_16
  simp only [← c59871, ← c59872, ← c59873] at e_975_16
  have hr := e_975_16
  linear_combination hr

theorem publicBatchWrapper86_f19160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 71) = a (.wire 86 55) * a (.virt 17171) := by
  have c59874 := (publicBatchWrapper86_copies1871 a h).2.2.1
  have c59875 := (publicBatchWrapper86_copies1871 a h).2.2.2.1
  have c59876 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.1
  have e_975_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_17
  simp only [← c59874, ← c59875, ← c59876] at e_975_17
  have hr := e_975_17
  linear_combination hr

theorem publicBatchWrapper86_f19161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 75) = a (.wire 86 55) * a (.virt 17172) := by
  have c59877 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.1
  have c59878 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.1
  have c59879 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.1
  have e_975_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_18
  simp only [← c59877, ← c59878, ← c59879] at e_975_18
  have hr := e_975_18
  linear_combination hr

theorem publicBatchWrapper86_f19162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 79) = a (.wire 86 55) * a (.virt 17173) := by
  have c59880 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.1
  have c59881 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.1
  have c59882 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_975_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_19
  simp only [← c59880, ← c59881, ← c59882] at e_975_19
  have hr := e_975_19
  linear_combination hr

theorem publicBatchWrapper86_f19163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 3) = a (.wire 86 55) * a (.virt 17174) := by
  have c59883 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59884 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59885 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_0
  simp only [← c59883, ← c59884, ← c59885] at e_976_0
  have hr := e_976_0
  linear_combination hr

theorem publicBatchWrapper86_f19164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 7) = a (.wire 86 55) * a (.virt 17175) := by
  have c59886 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59887 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59888 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_1
  simp only [← c59886, ← c59887, ← c59888] at e_976_1
  have hr := e_976_1
  linear_combination hr

theorem publicBatchWrapper86_f19165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 11) = a (.wire 86 55) * a (.virt 17176) := by
  have c59889 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59890 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59891 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_2
  simp only [← c59889, ← c59890, ← c59891] at e_976_2
  have hr := e_976_2
  linear_combination hr

theorem publicBatchWrapper86_f19166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 15) = a (.wire 86 55) * a (.virt 17177) := by
  have c59892 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59893 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59894 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_3
  simp only [← c59892, ← c59893, ← c59894] at e_976_3
  have hr := e_976_3
  linear_combination hr

theorem publicBatchWrapper86_f19167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 19) = a (.wire 86 55) * a (.virt 17178) := by
  have c59895 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59896 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59897 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_4
  simp only [← c59895, ← c59896, ← c59897] at e_976_4
  have hr := e_976_4
  linear_combination hr

theorem publicBatchWrapper86_f19168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 23) = a (.wire 86 55) * a (.virt 17179) := by
  have c59898 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59899 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59900 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_5
  simp only [← c59898, ← c59899, ← c59900] at e_976_5
  have hr := e_976_5
  linear_combination hr

theorem publicBatchWrapper86_f19169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 27) = a (.wire 86 55) * a (.virt 17180) := by
  have c59901 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59902 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59903 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_976_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_6
  simp only [← c59901, ← c59902, ← c59903] at e_976_6
  have hr := e_976_6
  linear_combination hr

theorem publicBatchWrapper86_f19170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 31) = a (.wire 86 55) * a (.virt 17181) := by
  have c59904 := (publicBatchWrapper86_copies1872 a h).1
  have c59905 := (publicBatchWrapper86_copies1872 a h).2.1
  have c59906 := (publicBatchWrapper86_copies1872 a h).2.2.1
  have e_976_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_7
  simp only [← c59904, ← c59905, ← c59906] at e_976_7
  have hr := e_976_7
  linear_combination hr

theorem publicBatchWrapper86_f19171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 35) = a (.wire 86 55) * a (.virt 17182) := by
  have c59907 := (publicBatchWrapper86_copies1872 a h).2.2.2.1
  have c59908 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.1
  have c59909 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.1
  have e_976_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_8
  simp only [← c59907, ← c59908, ← c59909] at e_976_8
  have hr := e_976_8
  linear_combination hr

theorem publicBatchWrapper86_f19172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 39) = a (.wire 86 55) * a (.virt 17183) := by
  have c59910 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.1
  have c59911 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.1
  have c59912 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.1
  have e_976_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_9
  simp only [← c59910, ← c59911, ← c59912] at e_976_9
  have hr := e_976_9
  linear_combination hr

theorem publicBatchWrapper86_f19173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 43) = a (.wire 86 55) * a (.virt 17184) := by
  have c59913 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.1
  have c59914 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59915 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_10
  simp only [← c59913, ← c59914, ← c59915] at e_976_10
  have hr := e_976_10
  linear_combination hr

theorem publicBatchWrapper86_f19174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 47) = a (.wire 86 55) * a (.virt 17185) := by
  have c59916 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59917 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59918 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_11
  simp only [← c59916, ← c59917, ← c59918] at e_976_11
  have hr := e_976_11
  linear_combination hr

theorem publicBatchWrapper86_f19175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 51) = a (.wire 86 55) * a (.virt 17186) := by
  have c59919 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59920 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59921 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_12
  simp only [← c59919, ← c59920, ← c59921] at e_976_12
  have hr := e_976_12
  linear_combination hr

theorem publicBatchWrapper86_f19176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 55) = a (.wire 86 55) * a (.virt 17187) := by
  have c59922 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59923 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59924 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_13
  simp only [← c59922, ← c59923, ← c59924] at e_976_13
  have hr := e_976_13
  linear_combination hr

theorem publicBatchWrapper86_f19177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 59) = a (.wire 86 55) * a (.virt 17188) := by
  have c59925 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59926 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59927 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_14
  simp only [← c59925, ← c59926, ← c59927] at e_976_14
  have hr := e_976_14
  linear_combination hr

theorem publicBatchWrapper86_f19178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 63) = a (.wire 86 55) * a (.virt 17189) := by
  have c59928 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59929 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59930 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_15
  simp only [← c59928, ← c59929, ← c59930] at e_976_15
  have hr := e_976_15
  linear_combination hr

theorem publicBatchWrapper86_f19179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 67) = a (.wire 86 55) * a (.virt 17190) := by
  have c59931 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59932 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59933 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_16
  simp only [← c59931, ← c59932, ← c59933] at e_976_16
  have hr := e_976_16
  linear_combination hr

theorem publicBatchWrapper86_f19180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 71) = a (.wire 86 55) * a (.virt 17191) := by
  have c59934 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59935 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59936 := (publicBatchWrapper86_copies1873 a h).1
  have e_976_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_17
  simp only [← c59934, ← c59935, ← c59936] at e_976_17
  have hr := e_976_17
  linear_combination hr

theorem publicBatchWrapper86_f19181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 75) = a (.wire 86 55) * a (.virt 17192) := by
  have c59937 := (publicBatchWrapper86_copies1873 a h).2.1
  have c59938 := (publicBatchWrapper86_copies1873 a h).2.2.1
  have c59939 := (publicBatchWrapper86_copies1873 a h).2.2.2.1
  have e_976_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_18
  simp only [← c59937, ← c59938, ← c59939] at e_976_18
  have hr := e_976_18
  linear_combination hr

theorem publicBatchWrapper86_f19182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 79) = a (.wire 86 55) * a (.virt 17193) := by
  have c59940 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.1
  have c59941 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.1
  have c59942 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.1
  have e_976_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_19
  simp only [← c59940, ← c59941, ← c59942] at e_976_19
  have hr := e_976_19
  linear_combination hr

theorem publicBatchWrapper86_f19183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 3) = a (.wire 86 55) * a (.virt 17194) := by
  have c59943 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.1
  have c59944 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.1
  have c59945 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.1
  have e_977_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_0
  simp only [← c59943, ← c59944, ← c59945] at e_977_0
  have hr := e_977_0
  linear_combination hr

theorem publicBatchWrapper86_f19184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 7) = a (.wire 86 55) * a (.virt 17195) := by
  have c59946 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59947 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59948 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_1
  simp only [← c59946, ← c59947, ← c59948] at e_977_1
  have hr := e_977_1
  linear_combination hr

theorem publicBatchWrapper86_f19185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 11) = a (.wire 86 55) * a (.virt 17196) := by
  have c59949 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59950 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59951 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_2
  simp only [← c59949, ← c59950, ← c59951] at e_977_2
  have hr := e_977_2
  linear_combination hr

theorem publicBatchWrapper86_f19186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 15) = a (.wire 86 55) * a (.virt 17197) := by
  have c59952 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59953 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59954 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_3
  simp only [← c59952, ← c59953, ← c59954] at e_977_3
  have hr := e_977_3
  linear_combination hr

theorem publicBatchWrapper86_f19187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 19) = a (.wire 86 55) * a (.virt 17198) := by
  have c59955 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59956 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59957 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_4
  simp only [← c59955, ← c59956, ← c59957] at e_977_4
  have hr := e_977_4
  linear_combination hr

theorem publicBatchWrapper86_f19188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 23) = a (.wire 86 55) * a (.virt 17199) := by
  have c59958 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59959 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59960 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_5
  simp only [← c59958, ← c59959, ← c59960] at e_977_5
  have hr := e_977_5
  linear_combination hr

theorem publicBatchWrapper86_f19189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 27) = a (.wire 86 55) * a (.virt 17200) := by
  have c59961 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59962 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59963 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_6
  simp only [← c59961, ← c59962, ← c59963] at e_977_6
  have hr := e_977_6
  linear_combination hr

theorem publicBatchWrapper86_f19190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 31) = a (.wire 86 55) * a (.virt 17201) := by
  have c59964 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59965 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59966 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_977_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_7
  simp only [← c59964, ← c59965, ← c59966] at e_977_7
  have hr := e_977_7
  linear_combination hr

end Plonky2Spec.Generated
