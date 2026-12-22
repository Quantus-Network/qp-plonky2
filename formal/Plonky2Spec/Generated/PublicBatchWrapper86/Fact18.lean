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

theorem publicBatchWrapper86_f17711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 35) = a (.wire 39 79) * a (.virt 7994) := by
  have c55527 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.1
  have c55528 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.1
  have c55529 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.1
  have e_903_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_8
  simp only [← c55527, ← c55528, ← c55529] at e_903_8
  have hr := e_903_8
  linear_combination hr

theorem publicBatchWrapper86_f17712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 39) = a (.wire 39 79) * a (.virt 7995) := by
  have c55530 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55531 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55532 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_9
  simp only [← c55530, ← c55531, ← c55532] at e_903_9
  have hr := e_903_9
  linear_combination hr

theorem publicBatchWrapper86_f17713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 43) = a (.wire 39 79) * a (.virt 7996) := by
  have c55533 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55534 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55535 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_10
  simp only [← c55533, ← c55534, ← c55535] at e_903_10
  have hr := e_903_10
  linear_combination hr

theorem publicBatchWrapper86_f17714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 47) = a (.wire 39 79) * a (.virt 7997) := by
  have c55536 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55537 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55538 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_11
  simp only [← c55536, ← c55537, ← c55538] at e_903_11
  have hr := e_903_11
  linear_combination hr

theorem publicBatchWrapper86_f17715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 51) = a (.wire 39 79) * a (.virt 7998) := by
  have c55539 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55540 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55541 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_12
  simp only [← c55539, ← c55540, ← c55541] at e_903_12
  have hr := e_903_12
  linear_combination hr

theorem publicBatchWrapper86_f17716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 55) = a (.wire 39 79) * a (.virt 7999) := by
  have c55542 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55543 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55544 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_13
  simp only [← c55542, ← c55543, ← c55544] at e_903_13
  have hr := e_903_13
  linear_combination hr

theorem publicBatchWrapper86_f17717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 59) = a (.wire 39 79) * a (.virt 8000) := by
  have c55545 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55546 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55547 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_14
  simp only [← c55545, ← c55546, ← c55547] at e_903_14
  have hr := e_903_14
  linear_combination hr

theorem publicBatchWrapper86_f17718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 63) = a (.wire 39 79) * a (.virt 8001) := by
  have c55548 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55549 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55550 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_15
  simp only [← c55548, ← c55549, ← c55550] at e_903_15
  have hr := e_903_15
  linear_combination hr

theorem publicBatchWrapper86_f17719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 67) = a (.wire 41 35) * a (.virt 8170) := by
  have c55551 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55552 := (publicBatchWrapper86_copies1736 a h).1
  have c55553 := (publicBatchWrapper86_copies1736 a h).2.1
  have e_903_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_16
  simp only [← c55551, ← c55552, ← c55553] at e_903_16
  have hr := e_903_16
  linear_combination hr

theorem publicBatchWrapper86_f17720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 71) = a (.wire 41 35) * a (.virt 8171) := by
  have c55554 := (publicBatchWrapper86_copies1736 a h).2.2.1
  have c55555 := (publicBatchWrapper86_copies1736 a h).2.2.2.1
  have c55556 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.1
  have e_903_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_17
  simp only [← c55554, ← c55555, ← c55556] at e_903_17
  have hr := e_903_17
  linear_combination hr

theorem publicBatchWrapper86_f17721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 75) = a (.wire 41 35) * a (.virt 8172) := by
  have c55557 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.1
  have c55558 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.1
  have c55559 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.1
  have e_903_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_18
  simp only [← c55557, ← c55558, ← c55559] at e_903_18
  have hr := e_903_18
  linear_combination hr

theorem publicBatchWrapper86_f17722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 79) = a (.wire 41 35) * a (.virt 8173) := by
  have c55560 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.1
  have c55561 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.1
  have c55562 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_903_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_19
  simp only [← c55560, ← c55561, ← c55562] at e_903_19
  have hr := e_903_19
  linear_combination hr

theorem publicBatchWrapper86_f17723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 3) = a (.wire 41 35) * a (.virt 8174) := by
  have c55563 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55564 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55565 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_0
  simp only [← c55563, ← c55564, ← c55565] at e_904_0
  have hr := e_904_0
  linear_combination hr

theorem publicBatchWrapper86_f17724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 7) = a (.wire 41 35) * a (.virt 8175) := by
  have c55566 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55567 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55568 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_1
  simp only [← c55566, ← c55567, ← c55568] at e_904_1
  have hr := e_904_1
  linear_combination hr

theorem publicBatchWrapper86_f17725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 11) = a (.wire 41 35) * a (.virt 8176) := by
  have c55569 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55570 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55571 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_2
  simp only [← c55569, ← c55570, ← c55571] at e_904_2
  have hr := e_904_2
  linear_combination hr

theorem publicBatchWrapper86_f17726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 15) = a (.wire 41 35) * a (.virt 8177) := by
  have c55572 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55573 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55574 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_3
  simp only [← c55572, ← c55573, ← c55574] at e_904_3
  have hr := e_904_3
  linear_combination hr

theorem publicBatchWrapper86_f17727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 19) = a (.wire 41 35) * a (.virt 8178) := by
  have c55575 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55576 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55577 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_4
  simp only [← c55575, ← c55576, ← c55577] at e_904_4
  have hr := e_904_4
  linear_combination hr

theorem publicBatchWrapper86_f17728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 23) = a (.wire 41 35) * a (.virt 8179) := by
  have c55578 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55579 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55580 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_5
  simp only [← c55578, ← c55579, ← c55580] at e_904_5
  have hr := e_904_5
  linear_combination hr

theorem publicBatchWrapper86_f17729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 27) = a (.wire 41 35) * a (.virt 8180) := by
  have c55581 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55582 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55583 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_904_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_6
  simp only [← c55581, ← c55582, ← c55583] at e_904_6
  have hr := e_904_6
  linear_combination hr

theorem publicBatchWrapper86_f17730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 31) = a (.wire 41 35) * a (.virt 8181) := by
  have c55584 := (publicBatchWrapper86_copies1737 a h).1
  have c55585 := (publicBatchWrapper86_copies1737 a h).2.1
  have c55586 := (publicBatchWrapper86_copies1737 a h).2.2.1
  have e_904_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_7
  simp only [← c55584, ← c55585, ← c55586] at e_904_7
  have hr := e_904_7
  linear_combination hr

theorem publicBatchWrapper86_f17731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 35) = a (.wire 41 35) * a (.virt 8182) := by
  have c55587 := (publicBatchWrapper86_copies1737 a h).2.2.2.1
  have c55588 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.1
  have c55589 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.1
  have e_904_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_8
  simp only [← c55587, ← c55588, ← c55589] at e_904_8
  have hr := e_904_8
  linear_combination hr

theorem publicBatchWrapper86_f17732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 39) = a (.wire 41 35) * a (.virt 8183) := by
  have c55590 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.1
  have c55591 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.1
  have c55592 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.1
  have e_904_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_9
  simp only [← c55590, ← c55591, ← c55592] at e_904_9
  have hr := e_904_9
  linear_combination hr

theorem publicBatchWrapper86_f17733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 43) = a (.wire 41 35) * a (.virt 8184) := by
  have c55593 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.1
  have c55594 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55595 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_10
  simp only [← c55593, ← c55594, ← c55595] at e_904_10
  have hr := e_904_10
  linear_combination hr

theorem publicBatchWrapper86_f17734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 47) = a (.wire 41 35) * a (.virt 8185) := by
  have c55596 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55597 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55598 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_11
  simp only [← c55596, ← c55597, ← c55598] at e_904_11
  have hr := e_904_11
  linear_combination hr

theorem publicBatchWrapper86_f17735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 51) = a (.wire 41 35) * a (.virt 8186) := by
  have c55599 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55600 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55601 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_12
  simp only [← c55599, ← c55600, ← c55601] at e_904_12
  have hr := e_904_12
  linear_combination hr

theorem publicBatchWrapper86_f17736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 55) = a (.wire 41 35) * a (.virt 8187) := by
  have c55602 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55603 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55604 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_13
  simp only [← c55602, ← c55603, ← c55604] at e_904_13
  have hr := e_904_13
  linear_combination hr

theorem publicBatchWrapper86_f17737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 59) = a (.wire 41 35) * a (.virt 8188) := by
  have c55605 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55606 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55607 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_14
  simp only [← c55605, ← c55606, ← c55607] at e_904_14
  have hr := e_904_14
  linear_combination hr

theorem publicBatchWrapper86_f17738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 63) = a (.wire 41 35) * a (.virt 8189) := by
  have c55608 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55609 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55610 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_15
  simp only [← c55608, ← c55609, ← c55610] at e_904_15
  have hr := e_904_15
  linear_combination hr

theorem publicBatchWrapper86_f17739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 67) = a (.wire 41 35) * a (.virt 8190) := by
  have c55611 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55612 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55613 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_16
  simp only [← c55611, ← c55612, ← c55613] at e_904_16
  have hr := e_904_16
  linear_combination hr

theorem publicBatchWrapper86_f17740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 71) = a (.wire 41 35) * a (.virt 8191) := by
  have c55614 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55615 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55616 := (publicBatchWrapper86_copies1738 a h).1
  have e_904_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_17
  simp only [← c55614, ← c55615, ← c55616] at e_904_17
  have hr := e_904_17
  linear_combination hr

theorem publicBatchWrapper86_f17741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 75) = a (.wire 41 35) * a (.virt 8192) := by
  have c55617 := (publicBatchWrapper86_copies1738 a h).2.1
  have c55618 := (publicBatchWrapper86_copies1738 a h).2.2.1
  have c55619 := (publicBatchWrapper86_copies1738 a h).2.2.2.1
  have e_904_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_18
  simp only [← c55617, ← c55618, ← c55619] at e_904_18
  have hr := e_904_18
  linear_combination hr

theorem publicBatchWrapper86_f17742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 79) = a (.wire 41 35) * a (.virt 8193) := by
  have c55620 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.1
  have c55621 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.1
  have c55622 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.1
  have e_904_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_19
  simp only [← c55620, ← c55621, ← c55622] at e_904_19
  have hr := e_904_19
  linear_combination hr

theorem publicBatchWrapper86_f17743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 3) = a (.wire 41 35) * a (.virt 8194) := by
  have c55623 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.1
  have c55624 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.1
  have c55625 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.1
  have e_905_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_0
  simp only [← c55623, ← c55624, ← c55625] at e_905_0
  have hr := e_905_0
  linear_combination hr

theorem publicBatchWrapper86_f17744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 7) = a (.wire 41 35) * a (.virt 8195) := by
  have c55626 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55627 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55628 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_1
  simp only [← c55626, ← c55627, ← c55628] at e_905_1
  have hr := e_905_1
  linear_combination hr

theorem publicBatchWrapper86_f17745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 11) = a (.wire 41 35) * a (.virt 8196) := by
  have c55629 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55630 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55631 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_2
  simp only [← c55629, ← c55630, ← c55631] at e_905_2
  have hr := e_905_2
  linear_combination hr

theorem publicBatchWrapper86_f17746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 15) = a (.wire 41 35) * a (.virt 8197) := by
  have c55632 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55633 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55634 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_3
  simp only [← c55632, ← c55633, ← c55634] at e_905_3
  have hr := e_905_3
  linear_combination hr

theorem publicBatchWrapper86_f17747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 19) = a (.wire 41 35) * a (.virt 8198) := by
  have c55635 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55636 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55637 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_4
  simp only [← c55635, ← c55636, ← c55637] at e_905_4
  have hr := e_905_4
  linear_combination hr

theorem publicBatchWrapper86_f17748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 23) = a (.wire 41 35) * a (.virt 8199) := by
  have c55638 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55639 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55640 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_5
  simp only [← c55638, ← c55639, ← c55640] at e_905_5
  have hr := e_905_5
  linear_combination hr

theorem publicBatchWrapper86_f17749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 27) = a (.wire 41 35) * a (.virt 8200) := by
  have c55641 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55642 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55643 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_6
  simp only [← c55641, ← c55642, ← c55643] at e_905_6
  have hr := e_905_6
  linear_combination hr

theorem publicBatchWrapper86_f17750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 31) = a (.wire 41 35) * a (.virt 8201) := by
  have c55644 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55645 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55646 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_7
  simp only [← c55644, ← c55645, ← c55646] at e_905_7
  have hr := e_905_7
  linear_combination hr

theorem publicBatchWrapper86_f17751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 35) = a (.wire 41 71) * a (.virt 8370) := by
  have c55647 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55648 := (publicBatchWrapper86_copies1739 a h).1
  have c55649 := (publicBatchWrapper86_copies1739 a h).2.1
  have e_905_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_8
  simp only [← c55647, ← c55648, ← c55649] at e_905_8
  have hr := e_905_8
  linear_combination hr

theorem publicBatchWrapper86_f17752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 39) = a (.wire 41 71) * a (.virt 8371) := by
  have c55650 := (publicBatchWrapper86_copies1739 a h).2.2.1
  have c55651 := (publicBatchWrapper86_copies1739 a h).2.2.2.1
  have c55652 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.1
  have e_905_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_9
  simp only [← c55650, ← c55651, ← c55652] at e_905_9
  have hr := e_905_9
  linear_combination hr

theorem publicBatchWrapper86_f17753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 43) = a (.wire 41 71) * a (.virt 8372) := by
  have c55653 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.1
  have c55654 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.1
  have c55655 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.1
  have e_905_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_10
  simp only [← c55653, ← c55654, ← c55655] at e_905_10
  have hr := e_905_10
  linear_combination hr

theorem publicBatchWrapper86_f17754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 47) = a (.wire 41 71) * a (.virt 8373) := by
  have c55656 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.1
  have c55657 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.1
  have c55658 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_905_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_11
  simp only [← c55656, ← c55657, ← c55658] at e_905_11
  have hr := e_905_11
  linear_combination hr

theorem publicBatchWrapper86_f17755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 51) = a (.wire 41 71) * a (.virt 8374) := by
  have c55659 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55660 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55661 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_12
  simp only [← c55659, ← c55660, ← c55661] at e_905_12
  have hr := e_905_12
  linear_combination hr

theorem publicBatchWrapper86_f17756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 55) = a (.wire 41 71) * a (.virt 8375) := by
  have c55662 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55663 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55664 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_13
  simp only [← c55662, ← c55663, ← c55664] at e_905_13
  have hr := e_905_13
  linear_combination hr

theorem publicBatchWrapper86_f17757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 59) = a (.wire 41 71) * a (.virt 8376) := by
  have c55665 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55666 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55667 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_14
  simp only [← c55665, ← c55666, ← c55667] at e_905_14
  have hr := e_905_14
  linear_combination hr

theorem publicBatchWrapper86_f17758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 63) = a (.wire 41 71) * a (.virt 8377) := by
  have c55668 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55669 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55670 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_15
  simp only [← c55668, ← c55669, ← c55670] at e_905_15
  have hr := e_905_15
  linear_combination hr

theorem publicBatchWrapper86_f17759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 67) = a (.wire 41 71) * a (.virt 8378) := by
  have c55671 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55672 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55673 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_16
  simp only [← c55671, ← c55672, ← c55673] at e_905_16
  have hr := e_905_16
  linear_combination hr

theorem publicBatchWrapper86_f17760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 71) = a (.wire 41 71) * a (.virt 8379) := by
  have c55674 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55675 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55676 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_17
  simp only [← c55674, ← c55675, ← c55676] at e_905_17
  have hr := e_905_17
  linear_combination hr

theorem publicBatchWrapper86_f17761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 75) = a (.wire 41 71) * a (.virt 8380) := by
  have c55677 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55678 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55679 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_905_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_18
  simp only [← c55677, ← c55678, ← c55679] at e_905_18
  have hr := e_905_18
  linear_combination hr

theorem publicBatchWrapper86_f17762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 79) = a (.wire 41 71) * a (.virt 8381) := by
  have c55680 := (publicBatchWrapper86_copies1740 a h).1
  have c55681 := (publicBatchWrapper86_copies1740 a h).2.1
  have c55682 := (publicBatchWrapper86_copies1740 a h).2.2.1
  have e_905_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_19
  simp only [← c55680, ← c55681, ← c55682] at e_905_19
  have hr := e_905_19
  linear_combination hr

theorem publicBatchWrapper86_f17763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 3) = a (.wire 41 71) * a (.virt 8382) := by
  have c55683 := (publicBatchWrapper86_copies1740 a h).2.2.2.1
  have c55684 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.1
  have c55685 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.1
  have e_906_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_0
  simp only [← c55683, ← c55684, ← c55685] at e_906_0
  have hr := e_906_0
  linear_combination hr

theorem publicBatchWrapper86_f17764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 7) = a (.wire 41 71) * a (.virt 8383) := by
  have c55686 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.1
  have c55687 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.1
  have c55688 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.1
  have e_906_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_1
  simp only [← c55686, ← c55687, ← c55688] at e_906_1
  have hr := e_906_1
  linear_combination hr

theorem publicBatchWrapper86_f17765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 11) = a (.wire 41 71) * a (.virt 8384) := by
  have c55689 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.1
  have c55690 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55691 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_2
  simp only [← c55689, ← c55690, ← c55691] at e_906_2
  have hr := e_906_2
  linear_combination hr

theorem publicBatchWrapper86_f17766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 15) = a (.wire 41 71) * a (.virt 8385) := by
  have c55692 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55693 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55694 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_3
  simp only [← c55692, ← c55693, ← c55694] at e_906_3
  have hr := e_906_3
  linear_combination hr

theorem publicBatchWrapper86_f17767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 19) = a (.wire 41 71) * a (.virt 8386) := by
  have c55695 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55696 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55697 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_4
  simp only [← c55695, ← c55696, ← c55697] at e_906_4
  have hr := e_906_4
  linear_combination hr

theorem publicBatchWrapper86_f17768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 23) = a (.wire 41 71) * a (.virt 8387) := by
  have c55698 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55699 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55700 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_5
  simp only [← c55698, ← c55699, ← c55700] at e_906_5
  have hr := e_906_5
  linear_combination hr

theorem publicBatchWrapper86_f17769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 27) = a (.wire 41 71) * a (.virt 8388) := by
  have c55701 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55702 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55703 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_6
  simp only [← c55701, ← c55702, ← c55703] at e_906_6
  have hr := e_906_6
  linear_combination hr

theorem publicBatchWrapper86_f17770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 31) = a (.wire 41 71) * a (.virt 8389) := by
  have c55704 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55705 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55706 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_7
  simp only [← c55704, ← c55705, ← c55706] at e_906_7
  have hr := e_906_7
  linear_combination hr

theorem publicBatchWrapper86_f17771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 35) = a (.wire 41 71) * a (.virt 8390) := by
  have c55707 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55708 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55709 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_8
  simp only [← c55707, ← c55708, ← c55709] at e_906_8
  have hr := e_906_8
  linear_combination hr

theorem publicBatchWrapper86_f17772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 39) = a (.wire 41 71) * a (.virt 8391) := by
  have c55710 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55711 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55712 := (publicBatchWrapper86_copies1741 a h).1
  have e_906_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_9
  simp only [← c55710, ← c55711, ← c55712] at e_906_9
  have hr := e_906_9
  linear_combination hr

theorem publicBatchWrapper86_f17773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 43) = a (.wire 41 71) * a (.virt 8392) := by
  have c55713 := (publicBatchWrapper86_copies1741 a h).2.1
  have c55714 := (publicBatchWrapper86_copies1741 a h).2.2.1
  have c55715 := (publicBatchWrapper86_copies1741 a h).2.2.2.1
  have e_906_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_10
  simp only [← c55713, ← c55714, ← c55715] at e_906_10
  have hr := e_906_10
  linear_combination hr

theorem publicBatchWrapper86_f17774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 47) = a (.wire 41 71) * a (.virt 8393) := by
  have c55716 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.1
  have c55717 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.1
  have c55718 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.1
  have e_906_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_11
  simp only [← c55716, ← c55717, ← c55718] at e_906_11
  have hr := e_906_11
  linear_combination hr

theorem publicBatchWrapper86_f17775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 51) = a (.wire 41 71) * a (.virt 8394) := by
  have c55719 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.1
  have c55720 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.1
  have c55721 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.1
  have e_906_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_12
  simp only [← c55719, ← c55720, ← c55721] at e_906_12
  have hr := e_906_12
  linear_combination hr

theorem publicBatchWrapper86_f17776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 55) = a (.wire 41 71) * a (.virt 8395) := by
  have c55722 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55723 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55724 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_13
  simp only [← c55722, ← c55723, ← c55724] at e_906_13
  have hr := e_906_13
  linear_combination hr

theorem publicBatchWrapper86_f17777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 59) = a (.wire 41 71) * a (.virt 8396) := by
  have c55725 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55726 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55727 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_14
  simp only [← c55725, ← c55726, ← c55727] at e_906_14
  have hr := e_906_14
  linear_combination hr

theorem publicBatchWrapper86_f17778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 63) = a (.wire 41 71) * a (.virt 8397) := by
  have c55728 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55729 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55730 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_15
  simp only [← c55728, ← c55729, ← c55730] at e_906_15
  have hr := e_906_15
  linear_combination hr

theorem publicBatchWrapper86_f17779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 67) = a (.wire 41 71) * a (.virt 8398) := by
  have c55731 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55732 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55733 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_16
  simp only [← c55731, ← c55732, ← c55733] at e_906_16
  have hr := e_906_16
  linear_combination hr

theorem publicBatchWrapper86_f17780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 71) = a (.wire 41 71) * a (.virt 8399) := by
  have c55734 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55735 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55736 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_17
  simp only [← c55734, ← c55735, ← c55736] at e_906_17
  have hr := e_906_17
  linear_combination hr

theorem publicBatchWrapper86_f17781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 75) = a (.wire 41 71) * a (.virt 8400) := by
  have c55737 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55738 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55739 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_18
  simp only [← c55737, ← c55738, ← c55739] at e_906_18
  have hr := e_906_18
  linear_combination hr

theorem publicBatchWrapper86_f17782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 79) = a (.wire 41 71) * a (.virt 8401) := by
  have c55740 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55741 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55742 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_19
  simp only [← c55740, ← c55741, ← c55742] at e_906_19
  have hr := e_906_19
  linear_combination hr

theorem publicBatchWrapper86_f17783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 3) = a (.wire 43 27) * a (.virt 8570) := by
  have c55743 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55744 := (publicBatchWrapper86_copies1742 a h).1
  have c55745 := (publicBatchWrapper86_copies1742 a h).2.1
  have e_907_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_0
  simp only [← c55743, ← c55744, ← c55745] at e_907_0
  have hr := e_907_0
  linear_combination hr

theorem publicBatchWrapper86_f17784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 7) = a (.wire 43 27) * a (.virt 8571) := by
  have c55746 := (publicBatchWrapper86_copies1742 a h).2.2.1
  have c55747 := (publicBatchWrapper86_copies1742 a h).2.2.2.1
  have c55748 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.1
  have e_907_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_1
  simp only [← c55746, ← c55747, ← c55748] at e_907_1
  have hr := e_907_1
  linear_combination hr

theorem publicBatchWrapper86_f17785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 11) = a (.wire 43 27) * a (.virt 8572) := by
  have c55749 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.1
  have c55750 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.1
  have c55751 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.1
  have e_907_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_2
  simp only [← c55749, ← c55750, ← c55751] at e_907_2
  have hr := e_907_2
  linear_combination hr

theorem publicBatchWrapper86_f17786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 15) = a (.wire 43 27) * a (.virt 8573) := by
  have c55752 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.1
  have c55753 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.1
  have c55754 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_907_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_3
  simp only [← c55752, ← c55753, ← c55754] at e_907_3
  have hr := e_907_3
  linear_combination hr

theorem publicBatchWrapper86_f17787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 19) = a (.wire 43 27) * a (.virt 8574) := by
  have c55755 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55756 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55757 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_4
  simp only [← c55755, ← c55756, ← c55757] at e_907_4
  have hr := e_907_4
  linear_combination hr

theorem publicBatchWrapper86_f17788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 23) = a (.wire 43 27) * a (.virt 8575) := by
  have c55758 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55759 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55760 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_5
  simp only [← c55758, ← c55759, ← c55760] at e_907_5
  have hr := e_907_5
  linear_combination hr

theorem publicBatchWrapper86_f17789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 27) = a (.wire 43 27) * a (.virt 8576) := by
  have c55761 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55762 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55763 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_6
  simp only [← c55761, ← c55762, ← c55763] at e_907_6
  have hr := e_907_6
  linear_combination hr

theorem publicBatchWrapper86_f17790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 31) = a (.wire 43 27) * a (.virt 8577) := by
  have c55764 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55765 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55766 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_7
  simp only [← c55764, ← c55765, ← c55766] at e_907_7
  have hr := e_907_7
  linear_combination hr

theorem publicBatchWrapper86_f17791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 35) = a (.wire 43 27) * a (.virt 8578) := by
  have c55767 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55768 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55769 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_8
  simp only [← c55767, ← c55768, ← c55769] at e_907_8
  have hr := e_907_8
  linear_combination hr

theorem publicBatchWrapper86_f17792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 39) = a (.wire 43 27) * a (.virt 8579) := by
  have c55770 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55771 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55772 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_9
  simp only [← c55770, ← c55771, ← c55772] at e_907_9
  have hr := e_907_9
  linear_combination hr

theorem publicBatchWrapper86_f17793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 43) = a (.wire 43 27) * a (.virt 8580) := by
  have c55773 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55774 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55775 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_907_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_10
  simp only [← c55773, ← c55774, ← c55775] at e_907_10
  have hr := e_907_10
  linear_combination hr

theorem publicBatchWrapper86_f17794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 47) = a (.wire 43 27) * a (.virt 8581) := by
  have c55776 := (publicBatchWrapper86_copies1743 a h).1
  have c55777 := (publicBatchWrapper86_copies1743 a h).2.1
  have c55778 := (publicBatchWrapper86_copies1743 a h).2.2.1
  have e_907_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_11
  simp only [← c55776, ← c55777, ← c55778] at e_907_11
  have hr := e_907_11
  linear_combination hr

theorem publicBatchWrapper86_f17795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 51) = a (.wire 43 27) * a (.virt 8582) := by
  have c55779 := (publicBatchWrapper86_copies1743 a h).2.2.2.1
  have c55780 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.1
  have c55781 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.1
  have e_907_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_12
  simp only [← c55779, ← c55780, ← c55781] at e_907_12
  have hr := e_907_12
  linear_combination hr

theorem publicBatchWrapper86_f17796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 55) = a (.wire 43 27) * a (.virt 8583) := by
  have c55782 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.1
  have c55783 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.1
  have c55784 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.1
  have e_907_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_13
  simp only [← c55782, ← c55783, ← c55784] at e_907_13
  have hr := e_907_13
  linear_combination hr

theorem publicBatchWrapper86_f17797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 59) = a (.wire 43 27) * a (.virt 8584) := by
  have c55785 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.1
  have c55786 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55787 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_14
  simp only [← c55785, ← c55786, ← c55787] at e_907_14
  have hr := e_907_14
  linear_combination hr

theorem publicBatchWrapper86_f17798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 63) = a (.wire 43 27) * a (.virt 8585) := by
  have c55788 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55789 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55790 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_15
  simp only [← c55788, ← c55789, ← c55790] at e_907_15
  have hr := e_907_15
  linear_combination hr

theorem publicBatchWrapper86_f17799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 67) = a (.wire 43 27) * a (.virt 8586) := by
  have c55791 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55792 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55793 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_16
  simp only [← c55791, ← c55792, ← c55793] at e_907_16
  have hr := e_907_16
  linear_combination hr

theorem publicBatchWrapper86_f17800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 71) = a (.wire 43 27) * a (.virt 8587) := by
  have c55794 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55795 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55796 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_17
  simp only [← c55794, ← c55795, ← c55796] at e_907_17
  have hr := e_907_17
  linear_combination hr

theorem publicBatchWrapper86_f17801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 75) = a (.wire 43 27) * a (.virt 8588) := by
  have c55797 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55798 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55799 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_18
  simp only [← c55797, ← c55798, ← c55799] at e_907_18
  have hr := e_907_18
  linear_combination hr

theorem publicBatchWrapper86_f17802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 79) = a (.wire 43 27) * a (.virt 8589) := by
  have c55800 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55801 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55802 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_19
  simp only [← c55800, ← c55801, ← c55802] at e_907_19
  have hr := e_907_19
  linear_combination hr

theorem publicBatchWrapper86_f17803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 3) = a (.wire 43 27) * a (.virt 8590) := by
  have c55803 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55804 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55805 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_0
  simp only [← c55803, ← c55804, ← c55805] at e_908_0
  have hr := e_908_0
  linear_combination hr

theorem publicBatchWrapper86_f17804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 7) = a (.wire 43 27) * a (.virt 8591) := by
  have c55806 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55807 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55808 := (publicBatchWrapper86_copies1744 a h).1
  have e_908_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_1
  simp only [← c55806, ← c55807, ← c55808] at e_908_1
  have hr := e_908_1
  linear_combination hr

theorem publicBatchWrapper86_f17805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 11) = a (.wire 43 27) * a (.virt 8592) := by
  have c55809 := (publicBatchWrapper86_copies1744 a h).2.1
  have c55810 := (publicBatchWrapper86_copies1744 a h).2.2.1
  have c55811 := (publicBatchWrapper86_copies1744 a h).2.2.2.1
  have e_908_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_2
  simp only [← c55809, ← c55810, ← c55811] at e_908_2
  have hr := e_908_2
  linear_combination hr

theorem publicBatchWrapper86_f17806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 15) = a (.wire 43 27) * a (.virt 8593) := by
  have c55812 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.1
  have c55813 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.1
  have c55814 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.1
  have e_908_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_3
  simp only [← c55812, ← c55813, ← c55814] at e_908_3
  have hr := e_908_3
  linear_combination hr

theorem publicBatchWrapper86_f17807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 19) = a (.wire 43 27) * a (.virt 8594) := by
  have c55815 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.1
  have c55816 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.1
  have c55817 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.1
  have e_908_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_4
  simp only [← c55815, ← c55816, ← c55817] at e_908_4
  have hr := e_908_4
  linear_combination hr

theorem publicBatchWrapper86_f17808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 23) = a (.wire 43 27) * a (.virt 8595) := by
  have c55818 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55819 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55820 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_5
  simp only [← c55818, ← c55819, ← c55820] at e_908_5
  have hr := e_908_5
  linear_combination hr

theorem publicBatchWrapper86_f17809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 27) = a (.wire 43 27) * a (.virt 8596) := by
  have c55821 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55822 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55823 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_6
  simp only [← c55821, ← c55822, ← c55823] at e_908_6
  have hr := e_908_6
  linear_combination hr

theorem publicBatchWrapper86_f17810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 31) = a (.wire 43 27) * a (.virt 8597) := by
  have c55824 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55825 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55826 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_7
  simp only [← c55824, ← c55825, ← c55826] at e_908_7
  have hr := e_908_7
  linear_combination hr

theorem publicBatchWrapper86_f17811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 35) = a (.wire 43 27) * a (.virt 8598) := by
  have c55827 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55828 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55829 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_8
  simp only [← c55827, ← c55828, ← c55829] at e_908_8
  have hr := e_908_8
  linear_combination hr

theorem publicBatchWrapper86_f17812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 39) = a (.wire 43 27) * a (.virt 8599) := by
  have c55830 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55831 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55832 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_9
  simp only [← c55830, ← c55831, ← c55832] at e_908_9
  have hr := e_908_9
  linear_combination hr

theorem publicBatchWrapper86_f17813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 43) = a (.wire 43 27) * a (.virt 8600) := by
  have c55833 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55834 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55835 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_10
  simp only [← c55833, ← c55834, ← c55835] at e_908_10
  have hr := e_908_10
  linear_combination hr

theorem publicBatchWrapper86_f17814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 47) = a (.wire 43 27) * a (.virt 8601) := by
  have c55836 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55837 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55838 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_11
  simp only [← c55836, ← c55837, ← c55838] at e_908_11
  have hr := e_908_11
  linear_combination hr

theorem publicBatchWrapper86_f17815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 51) = a (.wire 43 63) * a (.virt 8770) := by
  have c55839 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55840 := (publicBatchWrapper86_copies1745 a h).1
  have c55841 := (publicBatchWrapper86_copies1745 a h).2.1
  have e_908_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_12
  simp only [← c55839, ← c55840, ← c55841] at e_908_12
  have hr := e_908_12
  linear_combination hr

theorem publicBatchWrapper86_f17816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 55) = a (.wire 43 63) * a (.virt 8771) := by
  have c55842 := (publicBatchWrapper86_copies1745 a h).2.2.1
  have c55843 := (publicBatchWrapper86_copies1745 a h).2.2.2.1
  have c55844 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.1
  have e_908_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_13
  simp only [← c55842, ← c55843, ← c55844] at e_908_13
  have hr := e_908_13
  linear_combination hr

theorem publicBatchWrapper86_f17817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 59) = a (.wire 43 63) * a (.virt 8772) := by
  have c55845 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.1
  have c55846 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.1
  have c55847 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.1
  have e_908_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_14
  simp only [← c55845, ← c55846, ← c55847] at e_908_14
  have hr := e_908_14
  linear_combination hr

theorem publicBatchWrapper86_f17818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 63) = a (.wire 43 63) * a (.virt 8773) := by
  have c55848 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.1
  have c55849 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.1
  have c55850 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_908_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_15
  simp only [← c55848, ← c55849, ← c55850] at e_908_15
  have hr := e_908_15
  linear_combination hr

theorem publicBatchWrapper86_f17819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 67) = a (.wire 43 63) * a (.virt 8774) := by
  have c55851 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55852 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55853 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_16
  simp only [← c55851, ← c55852, ← c55853] at e_908_16
  have hr := e_908_16
  linear_combination hr

theorem publicBatchWrapper86_f17820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 71) = a (.wire 43 63) * a (.virt 8775) := by
  have c55854 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55855 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55856 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_17
  simp only [← c55854, ← c55855, ← c55856] at e_908_17
  have hr := e_908_17
  linear_combination hr

theorem publicBatchWrapper86_f17821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 75) = a (.wire 43 63) * a (.virt 8776) := by
  have c55857 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55858 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55859 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_18
  simp only [← c55857, ← c55858, ← c55859] at e_908_18
  have hr := e_908_18
  linear_combination hr

theorem publicBatchWrapper86_f17822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 79) = a (.wire 43 63) * a (.virt 8777) := by
  have c55860 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55861 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55862 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_19
  simp only [← c55860, ← c55861, ← c55862] at e_908_19
  have hr := e_908_19
  linear_combination hr

theorem publicBatchWrapper86_f17823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 3) = a (.wire 43 63) * a (.virt 8778) := by
  have c55863 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55864 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55865 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_0
  simp only [← c55863, ← c55864, ← c55865] at e_909_0
  have hr := e_909_0
  linear_combination hr

theorem publicBatchWrapper86_f17824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 7) = a (.wire 43 63) * a (.virt 8779) := by
  have c55866 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55867 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55868 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_1
  simp only [← c55866, ← c55867, ← c55868] at e_909_1
  have hr := e_909_1
  linear_combination hr

theorem publicBatchWrapper86_f17825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 11) = a (.wire 43 63) * a (.virt 8780) := by
  have c55869 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55870 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55871 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_909_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_2
  simp only [← c55869, ← c55870, ← c55871] at e_909_2
  have hr := e_909_2
  linear_combination hr

theorem publicBatchWrapper86_f17826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 15) = a (.wire 43 63) * a (.virt 8781) := by
  have c55872 := (publicBatchWrapper86_copies1746 a h).1
  have c55873 := (publicBatchWrapper86_copies1746 a h).2.1
  have c55874 := (publicBatchWrapper86_copies1746 a h).2.2.1
  have e_909_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_3
  simp only [← c55872, ← c55873, ← c55874] at e_909_3
  have hr := e_909_3
  linear_combination hr

theorem publicBatchWrapper86_f17827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 19) = a (.wire 43 63) * a (.virt 8782) := by
  have c55875 := (publicBatchWrapper86_copies1746 a h).2.2.2.1
  have c55876 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.1
  have c55877 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.1
  have e_909_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_4
  simp only [← c55875, ← c55876, ← c55877] at e_909_4
  have hr := e_909_4
  linear_combination hr

theorem publicBatchWrapper86_f17828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 23) = a (.wire 43 63) * a (.virt 8783) := by
  have c55878 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.1
  have c55879 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.1
  have c55880 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.1
  have e_909_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_5
  simp only [← c55878, ← c55879, ← c55880] at e_909_5
  have hr := e_909_5
  linear_combination hr

theorem publicBatchWrapper86_f17829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 27) = a (.wire 43 63) * a (.virt 8784) := by
  have c55881 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.1
  have c55882 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55883 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_6
  simp only [← c55881, ← c55882, ← c55883] at e_909_6
  have hr := e_909_6
  linear_combination hr

theorem publicBatchWrapper86_f17830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 31) = a (.wire 43 63) * a (.virt 8785) := by
  have c55884 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55885 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55886 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_7
  simp only [← c55884, ← c55885, ← c55886] at e_909_7
  have hr := e_909_7
  linear_combination hr

theorem publicBatchWrapper86_f17831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 35) = a (.wire 43 63) * a (.virt 8786) := by
  have c55887 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55888 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55889 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_8
  simp only [← c55887, ← c55888, ← c55889] at e_909_8
  have hr := e_909_8
  linear_combination hr

theorem publicBatchWrapper86_f17832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 39) = a (.wire 43 63) * a (.virt 8787) := by
  have c55890 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55891 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55892 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_9
  simp only [← c55890, ← c55891, ← c55892] at e_909_9
  have hr := e_909_9
  linear_combination hr

theorem publicBatchWrapper86_f17833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 43) = a (.wire 43 63) * a (.virt 8788) := by
  have c55893 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55894 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55895 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_10
  simp only [← c55893, ← c55894, ← c55895] at e_909_10
  have hr := e_909_10
  linear_combination hr

theorem publicBatchWrapper86_f17834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 47) = a (.wire 43 63) * a (.virt 8789) := by
  have c55896 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55897 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55898 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_11
  simp only [← c55896, ← c55897, ← c55898] at e_909_11
  have hr := e_909_11
  linear_combination hr

theorem publicBatchWrapper86_f17835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 51) = a (.wire 43 63) * a (.virt 8790) := by
  have c55899 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55900 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55901 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_12
  simp only [← c55899, ← c55900, ← c55901] at e_909_12
  have hr := e_909_12
  linear_combination hr

theorem publicBatchWrapper86_f17836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 55) = a (.wire 43 63) * a (.virt 8791) := by
  have c55902 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55903 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55904 := (publicBatchWrapper86_copies1747 a h).1
  have e_909_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_13
  simp only [← c55902, ← c55903, ← c55904] at e_909_13
  have hr := e_909_13
  linear_combination hr

theorem publicBatchWrapper86_f17837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 59) = a (.wire 43 63) * a (.virt 8792) := by
  have c55905 := (publicBatchWrapper86_copies1747 a h).2.1
  have c55906 := (publicBatchWrapper86_copies1747 a h).2.2.1
  have c55907 := (publicBatchWrapper86_copies1747 a h).2.2.2.1
  have e_909_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_14
  simp only [← c55905, ← c55906, ← c55907] at e_909_14
  have hr := e_909_14
  linear_combination hr

theorem publicBatchWrapper86_f17838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 63) = a (.wire 43 63) * a (.virt 8793) := by
  have c55908 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.1
  have c55909 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.1
  have c55910 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.1
  have e_909_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_15
  simp only [← c55908, ← c55909, ← c55910] at e_909_15
  have hr := e_909_15
  linear_combination hr

theorem publicBatchWrapper86_f17839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 67) = a (.wire 43 63) * a (.virt 8794) := by
  have c55911 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.1
  have c55912 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.1
  have c55913 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.1
  have e_909_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_16
  simp only [← c55911, ← c55912, ← c55913] at e_909_16
  have hr := e_909_16
  linear_combination hr

theorem publicBatchWrapper86_f17840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 71) = a (.wire 43 63) * a (.virt 8795) := by
  have c55914 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55915 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55916 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_17
  simp only [← c55914, ← c55915, ← c55916] at e_909_17
  have hr := e_909_17
  linear_combination hr

theorem publicBatchWrapper86_f17841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 75) = a (.wire 43 63) * a (.virt 8796) := by
  have c55917 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55918 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55919 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_18
  simp only [← c55917, ← c55918, ← c55919] at e_909_18
  have hr := e_909_18
  linear_combination hr

theorem publicBatchWrapper86_f17842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 79) = a (.wire 43 63) * a (.virt 8797) := by
  have c55920 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55921 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55922 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_19
  simp only [← c55920, ← c55921, ← c55922] at e_909_19
  have hr := e_909_19
  linear_combination hr

theorem publicBatchWrapper86_f17843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 3) = a (.wire 43 63) * a (.virt 8798) := by
  have c55923 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55924 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55925 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_0
  simp only [← c55923, ← c55924, ← c55925] at e_910_0
  have hr := e_910_0
  linear_combination hr

theorem publicBatchWrapper86_f17844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 7) = a (.wire 43 63) * a (.virt 8799) := by
  have c55926 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55927 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55928 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_1
  simp only [← c55926, ← c55927, ← c55928] at e_910_1
  have hr := e_910_1
  linear_combination hr

theorem publicBatchWrapper86_f17845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 11) = a (.wire 43 63) * a (.virt 8800) := by
  have c55929 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55930 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55931 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_2
  simp only [← c55929, ← c55930, ← c55931] at e_910_2
  have hr := e_910_2
  linear_combination hr

theorem publicBatchWrapper86_f17846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 15) = a (.wire 43 63) * a (.virt 8801) := by
  have c55932 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55933 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55934 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_3
  simp only [← c55932, ← c55933, ← c55934] at e_910_3
  have hr := e_910_3
  linear_combination hr

theorem publicBatchWrapper86_f17847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 19) = a (.wire 46 19) * a (.virt 8970) := by
  have c55935 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55936 := (publicBatchWrapper86_copies1748 a h).1
  have c55937 := (publicBatchWrapper86_copies1748 a h).2.1
  have e_910_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_4
  simp only [← c55935, ← c55936, ← c55937] at e_910_4
  have hr := e_910_4
  linear_combination hr

theorem publicBatchWrapper86_f17848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 23) = a (.wire 46 19) * a (.virt 8971) := by
  have c55938 := (publicBatchWrapper86_copies1748 a h).2.2.1
  have c55939 := (publicBatchWrapper86_copies1748 a h).2.2.2.1
  have c55940 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.1
  have e_910_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_5
  simp only [← c55938, ← c55939, ← c55940] at e_910_5
  have hr := e_910_5
  linear_combination hr

theorem publicBatchWrapper86_f17849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 27) = a (.wire 46 19) * a (.virt 8972) := by
  have c55941 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.1
  have c55942 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.1
  have c55943 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.1
  have e_910_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_6
  simp only [← c55941, ← c55942, ← c55943] at e_910_6
  have hr := e_910_6
  linear_combination hr

theorem publicBatchWrapper86_f17850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 31) = a (.wire 46 19) * a (.virt 8973) := by
  have c55944 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.1
  have c55945 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.1
  have c55946 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_910_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_7
  simp only [← c55944, ← c55945, ← c55946] at e_910_7
  have hr := e_910_7
  linear_combination hr

theorem publicBatchWrapper86_f17851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 35) = a (.wire 46 19) * a (.virt 8974) := by
  have c55947 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55948 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55949 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_8
  simp only [← c55947, ← c55948, ← c55949] at e_910_8
  have hr := e_910_8
  linear_combination hr

theorem publicBatchWrapper86_f17852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 39) = a (.wire 46 19) * a (.virt 8975) := by
  have c55950 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55951 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55952 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_9
  simp only [← c55950, ← c55951, ← c55952] at e_910_9
  have hr := e_910_9
  linear_combination hr

theorem publicBatchWrapper86_f17853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 43) = a (.wire 46 19) * a (.virt 8976) := by
  have c55953 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55954 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55955 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_10
  simp only [← c55953, ← c55954, ← c55955] at e_910_10
  have hr := e_910_10
  linear_combination hr

theorem publicBatchWrapper86_f17854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 47) = a (.wire 46 19) * a (.virt 8977) := by
  have c55956 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55957 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55958 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_11
  simp only [← c55956, ← c55957, ← c55958] at e_910_11
  have hr := e_910_11
  linear_combination hr

theorem publicBatchWrapper86_f17855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 51) = a (.wire 46 19) * a (.virt 8978) := by
  have c55959 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55960 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55961 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_12
  simp only [← c55959, ← c55960, ← c55961] at e_910_12
  have hr := e_910_12
  linear_combination hr

theorem publicBatchWrapper86_f17856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 55) = a (.wire 46 19) * a (.virt 8979) := by
  have c55962 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55963 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55964 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_13
  simp only [← c55962, ← c55963, ← c55964] at e_910_13
  have hr := e_910_13
  linear_combination hr

theorem publicBatchWrapper86_f17857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 59) = a (.wire 46 19) * a (.virt 8980) := by
  have c55965 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55966 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55967 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_910_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_14
  simp only [← c55965, ← c55966, ← c55967] at e_910_14
  have hr := e_910_14
  linear_combination hr

theorem publicBatchWrapper86_f17858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 63) = a (.wire 46 19) * a (.virt 8981) := by
  have c55968 := (publicBatchWrapper86_copies1749 a h).1
  have c55969 := (publicBatchWrapper86_copies1749 a h).2.1
  have c55970 := (publicBatchWrapper86_copies1749 a h).2.2.1
  have e_910_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_15
  simp only [← c55968, ← c55969, ← c55970] at e_910_15
  have hr := e_910_15
  linear_combination hr

theorem publicBatchWrapper86_f17859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 67) = a (.wire 46 19) * a (.virt 8982) := by
  have c55971 := (publicBatchWrapper86_copies1749 a h).2.2.2.1
  have c55972 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.1
  have c55973 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.1
  have e_910_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_16
  simp only [← c55971, ← c55972, ← c55973] at e_910_16
  have hr := e_910_16
  linear_combination hr

theorem publicBatchWrapper86_f17860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 71) = a (.wire 46 19) * a (.virt 8983) := by
  have c55974 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.1
  have c55975 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.1
  have c55976 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.1
  have e_910_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_17
  simp only [← c55974, ← c55975, ← c55976] at e_910_17
  have hr := e_910_17
  linear_combination hr

theorem publicBatchWrapper86_f17861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 75) = a (.wire 46 19) * a (.virt 8984) := by
  have c55977 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.1
  have c55978 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55979 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_18
  simp only [← c55977, ← c55978, ← c55979] at e_910_18
  have hr := e_910_18
  linear_combination hr

theorem publicBatchWrapper86_f17862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 79) = a (.wire 46 19) * a (.virt 8985) := by
  have c55980 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55981 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55982 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_19
  simp only [← c55980, ← c55981, ← c55982] at e_910_19
  have hr := e_910_19
  linear_combination hr

theorem publicBatchWrapper86_f17863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 3) = a (.wire 46 19) * a (.virt 8986) := by
  have c55983 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55984 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55985 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_0
  simp only [← c55983, ← c55984, ← c55985] at e_911_0
  have hr := e_911_0
  linear_combination hr

theorem publicBatchWrapper86_f17864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 7) = a (.wire 46 19) * a (.virt 8987) := by
  have c55986 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55987 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55988 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_1
  simp only [← c55986, ← c55987, ← c55988] at e_911_1
  have hr := e_911_1
  linear_combination hr

theorem publicBatchWrapper86_f17865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 11) = a (.wire 46 19) * a (.virt 8988) := by
  have c55989 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55990 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55991 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_2
  simp only [← c55989, ← c55990, ← c55991] at e_911_2
  have hr := e_911_2
  linear_combination hr

theorem publicBatchWrapper86_f17866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 15) = a (.wire 46 19) * a (.virt 8989) := by
  have c55992 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55993 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55994 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_3
  simp only [← c55992, ← c55993, ← c55994] at e_911_3
  have hr := e_911_3
  linear_combination hr

theorem publicBatchWrapper86_f17867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 19) = a (.wire 46 19) * a (.virt 8990) := by
  have c55995 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55996 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55997 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_4
  simp only [← c55995, ← c55996, ← c55997] at e_911_4
  have hr := e_911_4
  linear_combination hr

theorem publicBatchWrapper86_f17868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 23) = a (.wire 46 19) * a (.virt 8991) := by
  have c55998 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55999 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56000 := (publicBatchWrapper86_copies1750 a h).1
  have e_911_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_5
  simp only [← c55998, ← c55999, ← c56000] at e_911_5
  have hr := e_911_5
  linear_combination hr

theorem publicBatchWrapper86_f17869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 27) = a (.wire 46 19) * a (.virt 8992) := by
  have c56001 := (publicBatchWrapper86_copies1750 a h).2.1
  have c56002 := (publicBatchWrapper86_copies1750 a h).2.2.1
  have c56003 := (publicBatchWrapper86_copies1750 a h).2.2.2.1
  have e_911_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_6
  simp only [← c56001, ← c56002, ← c56003] at e_911_6
  have hr := e_911_6
  linear_combination hr

theorem publicBatchWrapper86_f17870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 31) = a (.wire 46 19) * a (.virt 8993) := by
  have c56004 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.1
  have c56005 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.1
  have c56006 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.1
  have e_911_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_7
  simp only [← c56004, ← c56005, ← c56006] at e_911_7
  have hr := e_911_7
  linear_combination hr

theorem publicBatchWrapper86_f17871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 35) = a (.wire 46 19) * a (.virt 8994) := by
  have c56007 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.1
  have c56008 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.1
  have c56009 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.1
  have e_911_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_8
  simp only [← c56007, ← c56008, ← c56009] at e_911_8
  have hr := e_911_8
  linear_combination hr

theorem publicBatchWrapper86_f17872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 39) = a (.wire 46 19) * a (.virt 8995) := by
  have c56010 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56011 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56012 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_9
  simp only [← c56010, ← c56011, ← c56012] at e_911_9
  have hr := e_911_9
  linear_combination hr

theorem publicBatchWrapper86_f17873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 43) = a (.wire 46 19) * a (.virt 8996) := by
  have c56013 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56014 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56015 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_10
  simp only [← c56013, ← c56014, ← c56015] at e_911_10
  have hr := e_911_10
  linear_combination hr

theorem publicBatchWrapper86_f17874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 47) = a (.wire 46 19) * a (.virt 8997) := by
  have c56016 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56017 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56018 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_11
  simp only [← c56016, ← c56017, ← c56018] at e_911_11
  have hr := e_911_11
  linear_combination hr

theorem publicBatchWrapper86_f17875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 51) = a (.wire 46 19) * a (.virt 8998) := by
  have c56019 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56020 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56021 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_12
  simp only [← c56019, ← c56020, ← c56021] at e_911_12
  have hr := e_911_12
  linear_combination hr

theorem publicBatchWrapper86_f17876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 55) = a (.wire 46 19) * a (.virt 8999) := by
  have c56022 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56023 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56024 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_13
  simp only [← c56022, ← c56023, ← c56024] at e_911_13
  have hr := e_911_13
  linear_combination hr

theorem publicBatchWrapper86_f17877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 59) = a (.wire 46 19) * a (.virt 9000) := by
  have c56025 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56026 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56027 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_14
  simp only [← c56025, ← c56026, ← c56027] at e_911_14
  have hr := e_911_14
  linear_combination hr

theorem publicBatchWrapper86_f17878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 63) = a (.wire 46 19) * a (.virt 9001) := by
  have c56028 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56029 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56030 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_15
  simp only [← c56028, ← c56029, ← c56030] at e_911_15
  have hr := e_911_15
  linear_combination hr

theorem publicBatchWrapper86_f17879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 67) = a (.wire 46 55) * a (.virt 9170) := by
  have c56031 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56032 := (publicBatchWrapper86_copies1751 a h).1
  have c56033 := (publicBatchWrapper86_copies1751 a h).2.1
  have e_911_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_16
  simp only [← c56031, ← c56032, ← c56033] at e_911_16
  have hr := e_911_16
  linear_combination hr

theorem publicBatchWrapper86_f17880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 71) = a (.wire 46 55) * a (.virt 9171) := by
  have c56034 := (publicBatchWrapper86_copies1751 a h).2.2.1
  have c56035 := (publicBatchWrapper86_copies1751 a h).2.2.2.1
  have c56036 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.1
  have e_911_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_17
  simp only [← c56034, ← c56035, ← c56036] at e_911_17
  have hr := e_911_17
  linear_combination hr

theorem publicBatchWrapper86_f17881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 75) = a (.wire 46 55) * a (.virt 9172) := by
  have c56037 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.1
  have c56038 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.1
  have c56039 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.1
  have e_911_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_18
  simp only [← c56037, ← c56038, ← c56039] at e_911_18
  have hr := e_911_18
  linear_combination hr

theorem publicBatchWrapper86_f17882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 79) = a (.wire 46 55) * a (.virt 9173) := by
  have c56040 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.1
  have c56041 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.1
  have c56042 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_911_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_19
  simp only [← c56040, ← c56041, ← c56042] at e_911_19
  have hr := e_911_19
  linear_combination hr

theorem publicBatchWrapper86_f17883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 3) = a (.wire 46 55) * a (.virt 9174) := by
  have c56043 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56044 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56045 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_0
  simp only [← c56043, ← c56044, ← c56045] at e_912_0
  have hr := e_912_0
  linear_combination hr

theorem publicBatchWrapper86_f17884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 7) = a (.wire 46 55) * a (.virt 9175) := by
  have c56046 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56047 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56048 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_1
  simp only [← c56046, ← c56047, ← c56048] at e_912_1
  have hr := e_912_1
  linear_combination hr

theorem publicBatchWrapper86_f17885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 11) = a (.wire 46 55) * a (.virt 9176) := by
  have c56049 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56050 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56051 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_2
  simp only [← c56049, ← c56050, ← c56051] at e_912_2
  have hr := e_912_2
  linear_combination hr

theorem publicBatchWrapper86_f17886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 15) = a (.wire 46 55) * a (.virt 9177) := by
  have c56052 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56053 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56054 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_3
  simp only [← c56052, ← c56053, ← c56054] at e_912_3
  have hr := e_912_3
  linear_combination hr

theorem publicBatchWrapper86_f17887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 19) = a (.wire 46 55) * a (.virt 9178) := by
  have c56055 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56056 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56057 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_4
  simp only [← c56055, ← c56056, ← c56057] at e_912_4
  have hr := e_912_4
  linear_combination hr

theorem publicBatchWrapper86_f17888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 23) = a (.wire 46 55) * a (.virt 9179) := by
  have c56058 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56059 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56060 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_5
  simp only [← c56058, ← c56059, ← c56060] at e_912_5
  have hr := e_912_5
  linear_combination hr

theorem publicBatchWrapper86_f17889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 27) = a (.wire 46 55) * a (.virt 9180) := by
  have c56061 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56062 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56063 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_912_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_6
  simp only [← c56061, ← c56062, ← c56063] at e_912_6
  have hr := e_912_6
  linear_combination hr

theorem publicBatchWrapper86_f17890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 31) = a (.wire 46 55) * a (.virt 9181) := by
  have c56064 := (publicBatchWrapper86_copies1752 a h).1
  have c56065 := (publicBatchWrapper86_copies1752 a h).2.1
  have c56066 := (publicBatchWrapper86_copies1752 a h).2.2.1
  have e_912_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_7
  simp only [← c56064, ← c56065, ← c56066] at e_912_7
  have hr := e_912_7
  linear_combination hr

theorem publicBatchWrapper86_f17891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 35) = a (.wire 46 55) * a (.virt 9182) := by
  have c56067 := (publicBatchWrapper86_copies1752 a h).2.2.2.1
  have c56068 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.1
  have c56069 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.1
  have e_912_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_8
  simp only [← c56067, ← c56068, ← c56069] at e_912_8
  have hr := e_912_8
  linear_combination hr

theorem publicBatchWrapper86_f17892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 39) = a (.wire 46 55) * a (.virt 9183) := by
  have c56070 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.1
  have c56071 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.1
  have c56072 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.1
  have e_912_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_9
  simp only [← c56070, ← c56071, ← c56072] at e_912_9
  have hr := e_912_9
  linear_combination hr

theorem publicBatchWrapper86_f17893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 43) = a (.wire 46 55) * a (.virt 9184) := by
  have c56073 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.1
  have c56074 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56075 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_10
  simp only [← c56073, ← c56074, ← c56075] at e_912_10
  have hr := e_912_10
  linear_combination hr

theorem publicBatchWrapper86_f17894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 47) = a (.wire 46 55) * a (.virt 9185) := by
  have c56076 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56077 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56078 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_11
  simp only [← c56076, ← c56077, ← c56078] at e_912_11
  have hr := e_912_11
  linear_combination hr

theorem publicBatchWrapper86_f17895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 51) = a (.wire 46 55) * a (.virt 9186) := by
  have c56079 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56080 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56081 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_12
  simp only [← c56079, ← c56080, ← c56081] at e_912_12
  have hr := e_912_12
  linear_combination hr

theorem publicBatchWrapper86_f17896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 55) = a (.wire 46 55) * a (.virt 9187) := by
  have c56082 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56083 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56084 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_13
  simp only [← c56082, ← c56083, ← c56084] at e_912_13
  have hr := e_912_13
  linear_combination hr

theorem publicBatchWrapper86_f17897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 59) = a (.wire 46 55) * a (.virt 9188) := by
  have c56085 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56086 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56087 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_14
  simp only [← c56085, ← c56086, ← c56087] at e_912_14
  have hr := e_912_14
  linear_combination hr

theorem publicBatchWrapper86_f17898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 63) = a (.wire 46 55) * a (.virt 9189) := by
  have c56088 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56089 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56090 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_15
  simp only [← c56088, ← c56089, ← c56090] at e_912_15
  have hr := e_912_15
  linear_combination hr

theorem publicBatchWrapper86_f17899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 67) = a (.wire 46 55) * a (.virt 9190) := by
  have c56091 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56092 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56093 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_16
  simp only [← c56091, ← c56092, ← c56093] at e_912_16
  have hr := e_912_16
  linear_combination hr

theorem publicBatchWrapper86_f17900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 71) = a (.wire 46 55) * a (.virt 9191) := by
  have c56094 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56095 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56096 := (publicBatchWrapper86_copies1753 a h).1
  have e_912_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_17
  simp only [← c56094, ← c56095, ← c56096] at e_912_17
  have hr := e_912_17
  linear_combination hr

theorem publicBatchWrapper86_f17901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 75) = a (.wire 46 55) * a (.virt 9192) := by
  have c56097 := (publicBatchWrapper86_copies1753 a h).2.1
  have c56098 := (publicBatchWrapper86_copies1753 a h).2.2.1
  have c56099 := (publicBatchWrapper86_copies1753 a h).2.2.2.1
  have e_912_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_18
  simp only [← c56097, ← c56098, ← c56099] at e_912_18
  have hr := e_912_18
  linear_combination hr

theorem publicBatchWrapper86_f17902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 79) = a (.wire 46 55) * a (.virt 9193) := by
  have c56100 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.1
  have c56101 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.1
  have c56102 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.1
  have e_912_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_19
  simp only [← c56100, ← c56101, ← c56102] at e_912_19
  have hr := e_912_19
  linear_combination hr

theorem publicBatchWrapper86_f17903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 3) = a (.wire 46 55) * a (.virt 9194) := by
  have c56103 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.1
  have c56104 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.1
  have c56105 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.1
  have e_913_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_0
  simp only [← c56103, ← c56104, ← c56105] at e_913_0
  have hr := e_913_0
  linear_combination hr

theorem publicBatchWrapper86_f17904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 7) = a (.wire 46 55) * a (.virt 9195) := by
  have c56106 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56107 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56108 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_1
  simp only [← c56106, ← c56107, ← c56108] at e_913_1
  have hr := e_913_1
  linear_combination hr

theorem publicBatchWrapper86_f17905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 11) = a (.wire 46 55) * a (.virt 9196) := by
  have c56109 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56110 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56111 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_2
  simp only [← c56109, ← c56110, ← c56111] at e_913_2
  have hr := e_913_2
  linear_combination hr

theorem publicBatchWrapper86_f17906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 15) = a (.wire 46 55) * a (.virt 9197) := by
  have c56112 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56113 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56114 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_3
  simp only [← c56112, ← c56113, ← c56114] at e_913_3
  have hr := e_913_3
  linear_combination hr

theorem publicBatchWrapper86_f17907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 19) = a (.wire 46 55) * a (.virt 9198) := by
  have c56115 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56116 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56117 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_4
  simp only [← c56115, ← c56116, ← c56117] at e_913_4
  have hr := e_913_4
  linear_combination hr

theorem publicBatchWrapper86_f17908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 23) = a (.wire 46 55) * a (.virt 9199) := by
  have c56118 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56119 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56120 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_5
  simp only [← c56118, ← c56119, ← c56120] at e_913_5
  have hr := e_913_5
  linear_combination hr

theorem publicBatchWrapper86_f17909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 27) = a (.wire 46 55) * a (.virt 9200) := by
  have c56121 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56122 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56123 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_6
  simp only [← c56121, ← c56122, ← c56123] at e_913_6
  have hr := e_913_6
  linear_combination hr

theorem publicBatchWrapper86_f17910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 31) = a (.wire 46 55) * a (.virt 9201) := by
  have c56124 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56125 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56126 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_7
  simp only [← c56124, ← c56125, ← c56126] at e_913_7
  have hr := e_913_7
  linear_combination hr

theorem publicBatchWrapper86_f17911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 35) = a (.wire 48 11) * a (.virt 9370) := by
  have c56127 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56128 := (publicBatchWrapper86_copies1754 a h).1
  have c56129 := (publicBatchWrapper86_copies1754 a h).2.1
  have e_913_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_8
  simp only [← c56127, ← c56128, ← c56129] at e_913_8
  have hr := e_913_8
  linear_combination hr

theorem publicBatchWrapper86_f17912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 39) = a (.wire 48 11) * a (.virt 9371) := by
  have c56130 := (publicBatchWrapper86_copies1754 a h).2.2.1
  have c56131 := (publicBatchWrapper86_copies1754 a h).2.2.2.1
  have c56132 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.1
  have e_913_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_9
  simp only [← c56130, ← c56131, ← c56132] at e_913_9
  have hr := e_913_9
  linear_combination hr

theorem publicBatchWrapper86_f17913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 43) = a (.wire 48 11) * a (.virt 9372) := by
  have c56133 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.1
  have c56134 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.1
  have c56135 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.1
  have e_913_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_10
  simp only [← c56133, ← c56134, ← c56135] at e_913_10
  have hr := e_913_10
  linear_combination hr

theorem publicBatchWrapper86_f17914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 47) = a (.wire 48 11) * a (.virt 9373) := by
  have c56136 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.1
  have c56137 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.1
  have c56138 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_913_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_11
  simp only [← c56136, ← c56137, ← c56138] at e_913_11
  have hr := e_913_11
  linear_combination hr

theorem publicBatchWrapper86_f17915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 51) = a (.wire 48 11) * a (.virt 9374) := by
  have c56139 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56140 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56141 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_12
  simp only [← c56139, ← c56140, ← c56141] at e_913_12
  have hr := e_913_12
  linear_combination hr

theorem publicBatchWrapper86_f17916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 55) = a (.wire 48 11) * a (.virt 9375) := by
  have c56142 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56143 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56144 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_13
  simp only [← c56142, ← c56143, ← c56144] at e_913_13
  have hr := e_913_13
  linear_combination hr

theorem publicBatchWrapper86_f17917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 59) = a (.wire 48 11) * a (.virt 9376) := by
  have c56145 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56146 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56147 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_14
  simp only [← c56145, ← c56146, ← c56147] at e_913_14
  have hr := e_913_14
  linear_combination hr

theorem publicBatchWrapper86_f17918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 63) = a (.wire 48 11) * a (.virt 9377) := by
  have c56148 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56149 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56150 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_15
  simp only [← c56148, ← c56149, ← c56150] at e_913_15
  have hr := e_913_15
  linear_combination hr

theorem publicBatchWrapper86_f17919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 67) = a (.wire 48 11) * a (.virt 9378) := by
  have c56151 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56152 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56153 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_16
  simp only [← c56151, ← c56152, ← c56153] at e_913_16
  have hr := e_913_16
  linear_combination hr

theorem publicBatchWrapper86_f17920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 71) = a (.wire 48 11) * a (.virt 9379) := by
  have c56154 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56155 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56156 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_17
  simp only [← c56154, ← c56155, ← c56156] at e_913_17
  have hr := e_913_17
  linear_combination hr

theorem publicBatchWrapper86_f17921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 75) = a (.wire 48 11) * a (.virt 9380) := by
  have c56157 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56158 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56159 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_913_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_18
  simp only [← c56157, ← c56158, ← c56159] at e_913_18
  have hr := e_913_18
  linear_combination hr

theorem publicBatchWrapper86_f17922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 79) = a (.wire 48 11) * a (.virt 9381) := by
  have c56160 := (publicBatchWrapper86_copies1755 a h).1
  have c56161 := (publicBatchWrapper86_copies1755 a h).2.1
  have c56162 := (publicBatchWrapper86_copies1755 a h).2.2.1
  have e_913_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_19
  simp only [← c56160, ← c56161, ← c56162] at e_913_19
  have hr := e_913_19
  linear_combination hr

theorem publicBatchWrapper86_f17923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 3) = a (.wire 48 11) * a (.virt 9382) := by
  have c56163 := (publicBatchWrapper86_copies1755 a h).2.2.2.1
  have c56164 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.1
  have c56165 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.1
  have e_914_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_0
  simp only [← c56163, ← c56164, ← c56165] at e_914_0
  have hr := e_914_0
  linear_combination hr

theorem publicBatchWrapper86_f17924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 7) = a (.wire 48 11) * a (.virt 9383) := by
  have c56166 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.1
  have c56167 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.1
  have c56168 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.1
  have e_914_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_1
  simp only [← c56166, ← c56167, ← c56168] at e_914_1
  have hr := e_914_1
  linear_combination hr

theorem publicBatchWrapper86_f17925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 11) = a (.wire 48 11) * a (.virt 9384) := by
  have c56169 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.1
  have c56170 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56171 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_2
  simp only [← c56169, ← c56170, ← c56171] at e_914_2
  have hr := e_914_2
  linear_combination hr

theorem publicBatchWrapper86_f17926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 15) = a (.wire 48 11) * a (.virt 9385) := by
  have c56172 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56173 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56174 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_3
  simp only [← c56172, ← c56173, ← c56174] at e_914_3
  have hr := e_914_3
  linear_combination hr

theorem publicBatchWrapper86_f17927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 19) = a (.wire 48 11) * a (.virt 9386) := by
  have c56175 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56176 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56177 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_4
  simp only [← c56175, ← c56176, ← c56177] at e_914_4
  have hr := e_914_4
  linear_combination hr

theorem publicBatchWrapper86_f17928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 23) = a (.wire 48 11) * a (.virt 9387) := by
  have c56178 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56179 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56180 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_5
  simp only [← c56178, ← c56179, ← c56180] at e_914_5
  have hr := e_914_5
  linear_combination hr

theorem publicBatchWrapper86_f17929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 27) = a (.wire 48 11) * a (.virt 9388) := by
  have c56181 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56182 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56183 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_6
  simp only [← c56181, ← c56182, ← c56183] at e_914_6
  have hr := e_914_6
  linear_combination hr

theorem publicBatchWrapper86_f17930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 31) = a (.wire 48 11) * a (.virt 9389) := by
  have c56184 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56185 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56186 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_7
  simp only [← c56184, ← c56185, ← c56186] at e_914_7
  have hr := e_914_7
  linear_combination hr

theorem publicBatchWrapper86_f17931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 35) = a (.wire 48 11) * a (.virt 9390) := by
  have c56187 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56188 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56189 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_8
  simp only [← c56187, ← c56188, ← c56189] at e_914_8
  have hr := e_914_8
  linear_combination hr

theorem publicBatchWrapper86_f17932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 39) = a (.wire 48 11) * a (.virt 9391) := by
  have c56190 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56191 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56192 := (publicBatchWrapper86_copies1756 a h).1
  have e_914_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_9
  simp only [← c56190, ← c56191, ← c56192] at e_914_9
  have hr := e_914_9
  linear_combination hr

theorem publicBatchWrapper86_f17933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 43) = a (.wire 48 11) * a (.virt 9392) := by
  have c56193 := (publicBatchWrapper86_copies1756 a h).2.1
  have c56194 := (publicBatchWrapper86_copies1756 a h).2.2.1
  have c56195 := (publicBatchWrapper86_copies1756 a h).2.2.2.1
  have e_914_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_10
  simp only [← c56193, ← c56194, ← c56195] at e_914_10
  have hr := e_914_10
  linear_combination hr

theorem publicBatchWrapper86_f17934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 47) = a (.wire 48 11) * a (.virt 9393) := by
  have c56196 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.1
  have c56197 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.1
  have c56198 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.1
  have e_914_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_11
  simp only [← c56196, ← c56197, ← c56198] at e_914_11
  have hr := e_914_11
  linear_combination hr

theorem publicBatchWrapper86_f17935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 51) = a (.wire 48 11) * a (.virt 9394) := by
  have c56199 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.1
  have c56200 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.1
  have c56201 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.1
  have e_914_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_12
  simp only [← c56199, ← c56200, ← c56201] at e_914_12
  have hr := e_914_12
  linear_combination hr

theorem publicBatchWrapper86_f17936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 55) = a (.wire 48 11) * a (.virt 9395) := by
  have c56202 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56203 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56204 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_13
  simp only [← c56202, ← c56203, ← c56204] at e_914_13
  have hr := e_914_13
  linear_combination hr

theorem publicBatchWrapper86_f17937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 59) = a (.wire 48 11) * a (.virt 9396) := by
  have c56205 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56206 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56207 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_14
  simp only [← c56205, ← c56206, ← c56207] at e_914_14
  have hr := e_914_14
  linear_combination hr

theorem publicBatchWrapper86_f17938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 63) = a (.wire 48 11) * a (.virt 9397) := by
  have c56208 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56209 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56210 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_15
  simp only [← c56208, ← c56209, ← c56210] at e_914_15
  have hr := e_914_15
  linear_combination hr

theorem publicBatchWrapper86_f17939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 67) = a (.wire 48 11) * a (.virt 9398) := by
  have c56211 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56212 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56213 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_16
  simp only [← c56211, ← c56212, ← c56213] at e_914_16
  have hr := e_914_16
  linear_combination hr

theorem publicBatchWrapper86_f17940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 71) = a (.wire 48 11) * a (.virt 9399) := by
  have c56214 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56215 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56216 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_17
  simp only [← c56214, ← c56215, ← c56216] at e_914_17
  have hr := e_914_17
  linear_combination hr

theorem publicBatchWrapper86_f17941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 75) = a (.wire 48 11) * a (.virt 9400) := by
  have c56217 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56218 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56219 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_18
  simp only [← c56217, ← c56218, ← c56219] at e_914_18
  have hr := e_914_18
  linear_combination hr

theorem publicBatchWrapper86_f17942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 79) = a (.wire 48 11) * a (.virt 9401) := by
  have c56220 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56221 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56222 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_19
  simp only [← c56220, ← c56221, ← c56222] at e_914_19
  have hr := e_914_19
  linear_combination hr

theorem publicBatchWrapper86_f17943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 3) = a (.wire 48 47) * a (.virt 9570) := by
  have c56223 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56224 := (publicBatchWrapper86_copies1757 a h).1
  have c56225 := (publicBatchWrapper86_copies1757 a h).2.1
  have e_915_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_0
  simp only [← c56223, ← c56224, ← c56225] at e_915_0
  have hr := e_915_0
  linear_combination hr

theorem publicBatchWrapper86_f17944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 7) = a (.wire 48 47) * a (.virt 9571) := by
  have c56226 := (publicBatchWrapper86_copies1757 a h).2.2.1
  have c56227 := (publicBatchWrapper86_copies1757 a h).2.2.2.1
  have c56228 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.1
  have e_915_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_1
  simp only [← c56226, ← c56227, ← c56228] at e_915_1
  have hr := e_915_1
  linear_combination hr

theorem publicBatchWrapper86_f17945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 11) = a (.wire 48 47) * a (.virt 9572) := by
  have c56229 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.1
  have c56230 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.1
  have c56231 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.1
  have e_915_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_2
  simp only [← c56229, ← c56230, ← c56231] at e_915_2
  have hr := e_915_2
  linear_combination hr

theorem publicBatchWrapper86_f17946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 15) = a (.wire 48 47) * a (.virt 9573) := by
  have c56232 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.1
  have c56233 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.1
  have c56234 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_915_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_3
  simp only [← c56232, ← c56233, ← c56234] at e_915_3
  have hr := e_915_3
  linear_combination hr

theorem publicBatchWrapper86_f17947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 19) = a (.wire 48 47) * a (.virt 9574) := by
  have c56235 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56236 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56237 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_4
  simp only [← c56235, ← c56236, ← c56237] at e_915_4
  have hr := e_915_4
  linear_combination hr

theorem publicBatchWrapper86_f17948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 23) = a (.wire 48 47) * a (.virt 9575) := by
  have c56238 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56239 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56240 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_5
  simp only [← c56238, ← c56239, ← c56240] at e_915_5
  have hr := e_915_5
  linear_combination hr

theorem publicBatchWrapper86_f17949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 27) = a (.wire 48 47) * a (.virt 9576) := by
  have c56241 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56242 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56243 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_6
  simp only [← c56241, ← c56242, ← c56243] at e_915_6
  have hr := e_915_6
  linear_combination hr

theorem publicBatchWrapper86_f17950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 31) = a (.wire 48 47) * a (.virt 9577) := by
  have c56244 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56245 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56246 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_7
  simp only [← c56244, ← c56245, ← c56246] at e_915_7
  have hr := e_915_7
  linear_combination hr

theorem publicBatchWrapper86_f17951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 35) = a (.wire 48 47) * a (.virt 9578) := by
  have c56247 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56248 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56249 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_8
  simp only [← c56247, ← c56248, ← c56249] at e_915_8
  have hr := e_915_8
  linear_combination hr

theorem publicBatchWrapper86_f17952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 39) = a (.wire 48 47) * a (.virt 9579) := by
  have c56250 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56251 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56252 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_9
  simp only [← c56250, ← c56251, ← c56252] at e_915_9
  have hr := e_915_9
  linear_combination hr

theorem publicBatchWrapper86_f17953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 43) = a (.wire 48 47) * a (.virt 9580) := by
  have c56253 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56254 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56255 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_915_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_10
  simp only [← c56253, ← c56254, ← c56255] at e_915_10
  have hr := e_915_10
  linear_combination hr

theorem publicBatchWrapper86_f17954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 47) = a (.wire 48 47) * a (.virt 9581) := by
  have c56256 := (publicBatchWrapper86_copies1758 a h).1
  have c56257 := (publicBatchWrapper86_copies1758 a h).2.1
  have c56258 := (publicBatchWrapper86_copies1758 a h).2.2.1
  have e_915_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_11
  simp only [← c56256, ← c56257, ← c56258] at e_915_11
  have hr := e_915_11
  linear_combination hr

theorem publicBatchWrapper86_f17955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 51) = a (.wire 48 47) * a (.virt 9582) := by
  have c56259 := (publicBatchWrapper86_copies1758 a h).2.2.2.1
  have c56260 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.1
  have c56261 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.1
  have e_915_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_12
  simp only [← c56259, ← c56260, ← c56261] at e_915_12
  have hr := e_915_12
  linear_combination hr

theorem publicBatchWrapper86_f17956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 55) = a (.wire 48 47) * a (.virt 9583) := by
  have c56262 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.1
  have c56263 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.1
  have c56264 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.1
  have e_915_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_13
  simp only [← c56262, ← c56263, ← c56264] at e_915_13
  have hr := e_915_13
  linear_combination hr

theorem publicBatchWrapper86_f17957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 59) = a (.wire 48 47) * a (.virt 9584) := by
  have c56265 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.1
  have c56266 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56267 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_14
  simp only [← c56265, ← c56266, ← c56267] at e_915_14
  have hr := e_915_14
  linear_combination hr

theorem publicBatchWrapper86_f17958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 63) = a (.wire 48 47) * a (.virt 9585) := by
  have c56268 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56269 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56270 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_15
  simp only [← c56268, ← c56269, ← c56270] at e_915_15
  have hr := e_915_15
  linear_combination hr

theorem publicBatchWrapper86_f17959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 67) = a (.wire 48 47) * a (.virt 9586) := by
  have c56271 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56272 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56273 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_16
  simp only [← c56271, ← c56272, ← c56273] at e_915_16
  have hr := e_915_16
  linear_combination hr

theorem publicBatchWrapper86_f17960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 71) = a (.wire 48 47) * a (.virt 9587) := by
  have c56274 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56275 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56276 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_17
  simp only [← c56274, ← c56275, ← c56276] at e_915_17
  have hr := e_915_17
  linear_combination hr

theorem publicBatchWrapper86_f17961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 75) = a (.wire 48 47) * a (.virt 9588) := by
  have c56277 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56278 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56279 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_18
  simp only [← c56277, ← c56278, ← c56279] at e_915_18
  have hr := e_915_18
  linear_combination hr

theorem publicBatchWrapper86_f17962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 79) = a (.wire 48 47) * a (.virt 9589) := by
  have c56280 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56281 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56282 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_19
  simp only [← c56280, ← c56281, ← c56282] at e_915_19
  have hr := e_915_19
  linear_combination hr

theorem publicBatchWrapper86_f17963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 3) = a (.wire 48 47) * a (.virt 9590) := by
  have c56283 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56284 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56285 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_0
  simp only [← c56283, ← c56284, ← c56285] at e_916_0
  have hr := e_916_0
  linear_combination hr

theorem publicBatchWrapper86_f17964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 7) = a (.wire 48 47) * a (.virt 9591) := by
  have c56286 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56287 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56288 := (publicBatchWrapper86_copies1759 a h).1
  have e_916_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_1
  simp only [← c56286, ← c56287, ← c56288] at e_916_1
  have hr := e_916_1
  linear_combination hr

theorem publicBatchWrapper86_f17965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 11) = a (.wire 48 47) * a (.virt 9592) := by
  have c56289 := (publicBatchWrapper86_copies1759 a h).2.1
  have c56290 := (publicBatchWrapper86_copies1759 a h).2.2.1
  have c56291 := (publicBatchWrapper86_copies1759 a h).2.2.2.1
  have e_916_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_2
  simp only [← c56289, ← c56290, ← c56291] at e_916_2
  have hr := e_916_2
  linear_combination hr

theorem publicBatchWrapper86_f17966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 15) = a (.wire 48 47) * a (.virt 9593) := by
  have c56292 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.1
  have c56293 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.1
  have c56294 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.1
  have e_916_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_3
  simp only [← c56292, ← c56293, ← c56294] at e_916_3
  have hr := e_916_3
  linear_combination hr

theorem publicBatchWrapper86_f17967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 19) = a (.wire 48 47) * a (.virt 9594) := by
  have c56295 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.1
  have c56296 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.1
  have c56297 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.1
  have e_916_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_4
  simp only [← c56295, ← c56296, ← c56297] at e_916_4
  have hr := e_916_4
  linear_combination hr

theorem publicBatchWrapper86_f17968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 23) = a (.wire 48 47) * a (.virt 9595) := by
  have c56298 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56299 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56300 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_5
  simp only [← c56298, ← c56299, ← c56300] at e_916_5
  have hr := e_916_5
  linear_combination hr

theorem publicBatchWrapper86_f17969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 27) = a (.wire 48 47) * a (.virt 9596) := by
  have c56301 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56302 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56303 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_6
  simp only [← c56301, ← c56302, ← c56303] at e_916_6
  have hr := e_916_6
  linear_combination hr

theorem publicBatchWrapper86_f17970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 31) = a (.wire 48 47) * a (.virt 9597) := by
  have c56304 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56305 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56306 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_7
  simp only [← c56304, ← c56305, ← c56306] at e_916_7
  have hr := e_916_7
  linear_combination hr

theorem publicBatchWrapper86_f17971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 35) = a (.wire 48 47) * a (.virt 9598) := by
  have c56307 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56308 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56309 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_8
  simp only [← c56307, ← c56308, ← c56309] at e_916_8
  have hr := e_916_8
  linear_combination hr

theorem publicBatchWrapper86_f17972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 39) = a (.wire 48 47) * a (.virt 9599) := by
  have c56310 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56311 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56312 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_9
  simp only [← c56310, ← c56311, ← c56312] at e_916_9
  have hr := e_916_9
  linear_combination hr

theorem publicBatchWrapper86_f17973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 43) = a (.wire 48 47) * a (.virt 9600) := by
  have c56313 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56314 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56315 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_10
  simp only [← c56313, ← c56314, ← c56315] at e_916_10
  have hr := e_916_10
  linear_combination hr

theorem publicBatchWrapper86_f17974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 47) = a (.wire 48 47) * a (.virt 9601) := by
  have c56316 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56317 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56318 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_11
  simp only [← c56316, ← c56317, ← c56318] at e_916_11
  have hr := e_916_11
  linear_combination hr

theorem publicBatchWrapper86_f17975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 51) = a (.wire 50 3) * a (.virt 9770) := by
  have c56319 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56320 := (publicBatchWrapper86_copies1760 a h).1
  have c56321 := (publicBatchWrapper86_copies1760 a h).2.1
  have e_916_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_12
  simp only [← c56319, ← c56320, ← c56321] at e_916_12
  have hr := e_916_12
  linear_combination hr

theorem publicBatchWrapper86_f17976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 55) = a (.wire 50 3) * a (.virt 9771) := by
  have c56322 := (publicBatchWrapper86_copies1760 a h).2.2.1
  have c56323 := (publicBatchWrapper86_copies1760 a h).2.2.2.1
  have c56324 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.1
  have e_916_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_13
  simp only [← c56322, ← c56323, ← c56324] at e_916_13
  have hr := e_916_13
  linear_combination hr

theorem publicBatchWrapper86_f17977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 59) = a (.wire 50 3) * a (.virt 9772) := by
  have c56325 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.1
  have c56326 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.1
  have c56327 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.1
  have e_916_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_14
  simp only [← c56325, ← c56326, ← c56327] at e_916_14
  have hr := e_916_14
  linear_combination hr

theorem publicBatchWrapper86_f17978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 63) = a (.wire 50 3) * a (.virt 9773) := by
  have c56328 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.1
  have c56329 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.1
  have c56330 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_916_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_15
  simp only [← c56328, ← c56329, ← c56330] at e_916_15
  have hr := e_916_15
  linear_combination hr

theorem publicBatchWrapper86_f17979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 67) = a (.wire 50 3) * a (.virt 9774) := by
  have c56331 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56332 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56333 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_16
  simp only [← c56331, ← c56332, ← c56333] at e_916_16
  have hr := e_916_16
  linear_combination hr

theorem publicBatchWrapper86_f17980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 71) = a (.wire 50 3) * a (.virt 9775) := by
  have c56334 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56335 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56336 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_17
  simp only [← c56334, ← c56335, ← c56336] at e_916_17
  have hr := e_916_17
  linear_combination hr

theorem publicBatchWrapper86_f17981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 75) = a (.wire 50 3) * a (.virt 9776) := by
  have c56337 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56338 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56339 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_18
  simp only [← c56337, ← c56338, ← c56339] at e_916_18
  have hr := e_916_18
  linear_combination hr

theorem publicBatchWrapper86_f17982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 79) = a (.wire 50 3) * a (.virt 9777) := by
  have c56340 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56341 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56342 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_19
  simp only [← c56340, ← c56341, ← c56342] at e_916_19
  have hr := e_916_19
  linear_combination hr

theorem publicBatchWrapper86_f17983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 3) = a (.wire 50 3) * a (.virt 9778) := by
  have c56343 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56344 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56345 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_0
  simp only [← c56343, ← c56344, ← c56345] at e_917_0
  have hr := e_917_0
  linear_combination hr

theorem publicBatchWrapper86_f17984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 7) = a (.wire 50 3) * a (.virt 9779) := by
  have c56346 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56347 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56348 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_1
  simp only [← c56346, ← c56347, ← c56348] at e_917_1
  have hr := e_917_1
  linear_combination hr

theorem publicBatchWrapper86_f17985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 11) = a (.wire 50 3) * a (.virt 9780) := by
  have c56349 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56350 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56351 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_917_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_2
  simp only [← c56349, ← c56350, ← c56351] at e_917_2
  have hr := e_917_2
  linear_combination hr

theorem publicBatchWrapper86_f17986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 15) = a (.wire 50 3) * a (.virt 9781) := by
  have c56352 := (publicBatchWrapper86_copies1761 a h).1
  have c56353 := (publicBatchWrapper86_copies1761 a h).2.1
  have c56354 := (publicBatchWrapper86_copies1761 a h).2.2.1
  have e_917_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_3
  simp only [← c56352, ← c56353, ← c56354] at e_917_3
  have hr := e_917_3
  linear_combination hr

theorem publicBatchWrapper86_f17987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 19) = a (.wire 50 3) * a (.virt 9782) := by
  have c56355 := (publicBatchWrapper86_copies1761 a h).2.2.2.1
  have c56356 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.1
  have c56357 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.1
  have e_917_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_4
  simp only [← c56355, ← c56356, ← c56357] at e_917_4
  have hr := e_917_4
  linear_combination hr

theorem publicBatchWrapper86_f17988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 23) = a (.wire 50 3) * a (.virt 9783) := by
  have c56358 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.1
  have c56359 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.1
  have c56360 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.1
  have e_917_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_5
  simp only [← c56358, ← c56359, ← c56360] at e_917_5
  have hr := e_917_5
  linear_combination hr

theorem publicBatchWrapper86_f17989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 27) = a (.wire 50 3) * a (.virt 9784) := by
  have c56361 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.1
  have c56362 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56363 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_6
  simp only [← c56361, ← c56362, ← c56363] at e_917_6
  have hr := e_917_6
  linear_combination hr

theorem publicBatchWrapper86_f17990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 31) = a (.wire 50 3) * a (.virt 9785) := by
  have c56364 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56365 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56366 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_7
  simp only [← c56364, ← c56365, ← c56366] at e_917_7
  have hr := e_917_7
  linear_combination hr

theorem publicBatchWrapper86_f17991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 35) = a (.wire 50 3) * a (.virt 9786) := by
  have c56367 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56368 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56369 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_8
  simp only [← c56367, ← c56368, ← c56369] at e_917_8
  have hr := e_917_8
  linear_combination hr

theorem publicBatchWrapper86_f17992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 39) = a (.wire 50 3) * a (.virt 9787) := by
  have c56370 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56371 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56372 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_9
  simp only [← c56370, ← c56371, ← c56372] at e_917_9
  have hr := e_917_9
  linear_combination hr

theorem publicBatchWrapper86_f17993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 43) = a (.wire 50 3) * a (.virt 9788) := by
  have c56373 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56374 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56375 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_10
  simp only [← c56373, ← c56374, ← c56375] at e_917_10
  have hr := e_917_10
  linear_combination hr

theorem publicBatchWrapper86_f17994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 47) = a (.wire 50 3) * a (.virt 9789) := by
  have c56376 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56377 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56378 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_11
  simp only [← c56376, ← c56377, ← c56378] at e_917_11
  have hr := e_917_11
  linear_combination hr

theorem publicBatchWrapper86_f17995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 51) = a (.wire 50 3) * a (.virt 9790) := by
  have c56379 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56380 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56381 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_12
  simp only [← c56379, ← c56380, ← c56381] at e_917_12
  have hr := e_917_12
  linear_combination hr

theorem publicBatchWrapper86_f17996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 55) = a (.wire 50 3) * a (.virt 9791) := by
  have c56382 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56383 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56384 := (publicBatchWrapper86_copies1762 a h).1
  have e_917_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_13
  simp only [← c56382, ← c56383, ← c56384] at e_917_13
  have hr := e_917_13
  linear_combination hr

theorem publicBatchWrapper86_f17997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 59) = a (.wire 50 3) * a (.virt 9792) := by
  have c56385 := (publicBatchWrapper86_copies1762 a h).2.1
  have c56386 := (publicBatchWrapper86_copies1762 a h).2.2.1
  have c56387 := (publicBatchWrapper86_copies1762 a h).2.2.2.1
  have e_917_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_14
  simp only [← c56385, ← c56386, ← c56387] at e_917_14
  have hr := e_917_14
  linear_combination hr

theorem publicBatchWrapper86_f17998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 63) = a (.wire 50 3) * a (.virt 9793) := by
  have c56388 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.1
  have c56389 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.1
  have c56390 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.1
  have e_917_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_15
  simp only [← c56388, ← c56389, ← c56390] at e_917_15
  have hr := e_917_15
  linear_combination hr

theorem publicBatchWrapper86_f17999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 67) = a (.wire 50 3) * a (.virt 9794) := by
  have c56391 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.1
  have c56392 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.1
  have c56393 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.1
  have e_917_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_16
  simp only [← c56391, ← c56392, ← c56393] at e_917_16
  have hr := e_917_16
  linear_combination hr

theorem publicBatchWrapper86_f18000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 71) = a (.wire 50 3) * a (.virt 9795) := by
  have c56394 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56395 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56396 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_17
  simp only [← c56394, ← c56395, ← c56396] at e_917_17
  have hr := e_917_17
  linear_combination hr

theorem publicBatchWrapper86_f18001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 75) = a (.wire 50 3) * a (.virt 9796) := by
  have c56397 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56398 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56399 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_18
  simp only [← c56397, ← c56398, ← c56399] at e_917_18
  have hr := e_917_18
  linear_combination hr

theorem publicBatchWrapper86_f18002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 79) = a (.wire 50 3) * a (.virt 9797) := by
  have c56400 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56401 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56402 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_19
  simp only [← c56400, ← c56401, ← c56402] at e_917_19
  have hr := e_917_19
  linear_combination hr

theorem publicBatchWrapper86_f18003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 3) = a (.wire 50 3) * a (.virt 9798) := by
  have c56403 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56404 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56405 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_0
  simp only [← c56403, ← c56404, ← c56405] at e_918_0
  have hr := e_918_0
  linear_combination hr

theorem publicBatchWrapper86_f18004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 7) = a (.wire 50 3) * a (.virt 9799) := by
  have c56406 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56407 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56408 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_1
  simp only [← c56406, ← c56407, ← c56408] at e_918_1
  have hr := e_918_1
  linear_combination hr

theorem publicBatchWrapper86_f18005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 11) = a (.wire 50 3) * a (.virt 9800) := by
  have c56409 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56410 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56411 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_2
  simp only [← c56409, ← c56410, ← c56411] at e_918_2
  have hr := e_918_2
  linear_combination hr

theorem publicBatchWrapper86_f18006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 15) = a (.wire 50 3) * a (.virt 9801) := by
  have c56412 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56413 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56414 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_3
  simp only [← c56412, ← c56413, ← c56414] at e_918_3
  have hr := e_918_3
  linear_combination hr

theorem publicBatchWrapper86_f18007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 19) = a (.wire 50 39) * a (.virt 9970) := by
  have c56415 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56416 := (publicBatchWrapper86_copies1763 a h).1
  have c56417 := (publicBatchWrapper86_copies1763 a h).2.1
  have e_918_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_4
  simp only [← c56415, ← c56416, ← c56417] at e_918_4
  have hr := e_918_4
  linear_combination hr

theorem publicBatchWrapper86_f18008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 23) = a (.wire 50 39) * a (.virt 9971) := by
  have c56418 := (publicBatchWrapper86_copies1763 a h).2.2.1
  have c56419 := (publicBatchWrapper86_copies1763 a h).2.2.2.1
  have c56420 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.1
  have e_918_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_5
  simp only [← c56418, ← c56419, ← c56420] at e_918_5
  have hr := e_918_5
  linear_combination hr

theorem publicBatchWrapper86_f18009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 27) = a (.wire 50 39) * a (.virt 9972) := by
  have c56421 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.1
  have c56422 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.1
  have c56423 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.1
  have e_918_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_6
  simp only [← c56421, ← c56422, ← c56423] at e_918_6
  have hr := e_918_6
  linear_combination hr

theorem publicBatchWrapper86_f18010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 31) = a (.wire 50 39) * a (.virt 9973) := by
  have c56424 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.1
  have c56425 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.1
  have c56426 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_918_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_7
  simp only [← c56424, ← c56425, ← c56426] at e_918_7
  have hr := e_918_7
  linear_combination hr

theorem publicBatchWrapper86_f18011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 35) = a (.wire 50 39) * a (.virt 9974) := by
  have c56427 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56428 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56429 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_8
  simp only [← c56427, ← c56428, ← c56429] at e_918_8
  have hr := e_918_8
  linear_combination hr

theorem publicBatchWrapper86_f18012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 39) = a (.wire 50 39) * a (.virt 9975) := by
  have c56430 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56431 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56432 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_9
  simp only [← c56430, ← c56431, ← c56432] at e_918_9
  have hr := e_918_9
  linear_combination hr

theorem publicBatchWrapper86_f18013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 43) = a (.wire 50 39) * a (.virt 9976) := by
  have c56433 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56434 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56435 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_10
  simp only [← c56433, ← c56434, ← c56435] at e_918_10
  have hr := e_918_10
  linear_combination hr

theorem publicBatchWrapper86_f18014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 47) = a (.wire 50 39) * a (.virt 9977) := by
  have c56436 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56437 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56438 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_11
  simp only [← c56436, ← c56437, ← c56438] at e_918_11
  have hr := e_918_11
  linear_combination hr

theorem publicBatchWrapper86_f18015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 51) = a (.wire 50 39) * a (.virt 9978) := by
  have c56439 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56440 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56441 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_12
  simp only [← c56439, ← c56440, ← c56441] at e_918_12
  have hr := e_918_12
  linear_combination hr

theorem publicBatchWrapper86_f18016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 55) = a (.wire 50 39) * a (.virt 9979) := by
  have c56442 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56443 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56444 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_13
  simp only [← c56442, ← c56443, ← c56444] at e_918_13
  have hr := e_918_13
  linear_combination hr

theorem publicBatchWrapper86_f18017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 59) = a (.wire 50 39) * a (.virt 9980) := by
  have c56445 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56446 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56447 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_918_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_14
  simp only [← c56445, ← c56446, ← c56447] at e_918_14
  have hr := e_918_14
  linear_combination hr

theorem publicBatchWrapper86_f18018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 63) = a (.wire 50 39) * a (.virt 9981) := by
  have c56448 := (publicBatchWrapper86_copies1764 a h).1
  have c56449 := (publicBatchWrapper86_copies1764 a h).2.1
  have c56450 := (publicBatchWrapper86_copies1764 a h).2.2.1
  have e_918_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_15
  simp only [← c56448, ← c56449, ← c56450] at e_918_15
  have hr := e_918_15
  linear_combination hr

theorem publicBatchWrapper86_f18019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 67) = a (.wire 50 39) * a (.virt 9982) := by
  have c56451 := (publicBatchWrapper86_copies1764 a h).2.2.2.1
  have c56452 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.1
  have c56453 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.1
  have e_918_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_16
  simp only [← c56451, ← c56452, ← c56453] at e_918_16
  have hr := e_918_16
  linear_combination hr

theorem publicBatchWrapper86_f18020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 71) = a (.wire 50 39) * a (.virt 9983) := by
  have c56454 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.1
  have c56455 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.1
  have c56456 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.1
  have e_918_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_17
  simp only [← c56454, ← c56455, ← c56456] at e_918_17
  have hr := e_918_17
  linear_combination hr

theorem publicBatchWrapper86_f18021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 75) = a (.wire 50 39) * a (.virt 9984) := by
  have c56457 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.1
  have c56458 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56459 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_18
  simp only [← c56457, ← c56458, ← c56459] at e_918_18
  have hr := e_918_18
  linear_combination hr

theorem publicBatchWrapper86_f18022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 79) = a (.wire 50 39) * a (.virt 9985) := by
  have c56460 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56461 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56462 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_19
  simp only [← c56460, ← c56461, ← c56462] at e_918_19
  have hr := e_918_19
  linear_combination hr

theorem publicBatchWrapper86_f18023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 3) = a (.wire 50 39) * a (.virt 9986) := by
  have c56463 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56464 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56465 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_0
  simp only [← c56463, ← c56464, ← c56465] at e_919_0
  have hr := e_919_0
  linear_combination hr

theorem publicBatchWrapper86_f18024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 7) = a (.wire 50 39) * a (.virt 9987) := by
  have c56466 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56467 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56468 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_1
  simp only [← c56466, ← c56467, ← c56468] at e_919_1
  have hr := e_919_1
  linear_combination hr

theorem publicBatchWrapper86_f18025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 11) = a (.wire 50 39) * a (.virt 9988) := by
  have c56469 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56470 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56471 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_2
  simp only [← c56469, ← c56470, ← c56471] at e_919_2
  have hr := e_919_2
  linear_combination hr

theorem publicBatchWrapper86_f18026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 15) = a (.wire 50 39) * a (.virt 9989) := by
  have c56472 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56473 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56474 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_3
  simp only [← c56472, ← c56473, ← c56474] at e_919_3
  have hr := e_919_3
  linear_combination hr

theorem publicBatchWrapper86_f18027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 19) = a (.wire 50 39) * a (.virt 9990) := by
  have c56475 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56476 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56477 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_4
  simp only [← c56475, ← c56476, ← c56477] at e_919_4
  have hr := e_919_4
  linear_combination hr

theorem publicBatchWrapper86_f18028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 23) = a (.wire 50 39) * a (.virt 9991) := by
  have c56478 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56479 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56480 := (publicBatchWrapper86_copies1765 a h).1
  have e_919_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_5
  simp only [← c56478, ← c56479, ← c56480] at e_919_5
  have hr := e_919_5
  linear_combination hr

theorem publicBatchWrapper86_f18029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 27) = a (.wire 50 39) * a (.virt 9992) := by
  have c56481 := (publicBatchWrapper86_copies1765 a h).2.1
  have c56482 := (publicBatchWrapper86_copies1765 a h).2.2.1
  have c56483 := (publicBatchWrapper86_copies1765 a h).2.2.2.1
  have e_919_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_6
  simp only [← c56481, ← c56482, ← c56483] at e_919_6
  have hr := e_919_6
  linear_combination hr

theorem publicBatchWrapper86_f18030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 31) = a (.wire 50 39) * a (.virt 9993) := by
  have c56484 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.1
  have c56485 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.1
  have c56486 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.1
  have e_919_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_7
  simp only [← c56484, ← c56485, ← c56486] at e_919_7
  have hr := e_919_7
  linear_combination hr

theorem publicBatchWrapper86_f18031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 35) = a (.wire 50 39) * a (.virt 9994) := by
  have c56487 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.1
  have c56488 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.1
  have c56489 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.1
  have e_919_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_8
  simp only [← c56487, ← c56488, ← c56489] at e_919_8
  have hr := e_919_8
  linear_combination hr

theorem publicBatchWrapper86_f18032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 39) = a (.wire 50 39) * a (.virt 9995) := by
  have c56490 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56491 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56492 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_9
  simp only [← c56490, ← c56491, ← c56492] at e_919_9
  have hr := e_919_9
  linear_combination hr

theorem publicBatchWrapper86_f18033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 43) = a (.wire 50 39) * a (.virt 9996) := by
  have c56493 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56494 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56495 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_10
  simp only [← c56493, ← c56494, ← c56495] at e_919_10
  have hr := e_919_10
  linear_combination hr

theorem publicBatchWrapper86_f18034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 47) = a (.wire 50 39) * a (.virt 9997) := by
  have c56496 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56497 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56498 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_11
  simp only [← c56496, ← c56497, ← c56498] at e_919_11
  have hr := e_919_11
  linear_combination hr

theorem publicBatchWrapper86_f18035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 51) = a (.wire 50 39) * a (.virt 9998) := by
  have c56499 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56500 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56501 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_12
  simp only [← c56499, ← c56500, ← c56501] at e_919_12
  have hr := e_919_12
  linear_combination hr

theorem publicBatchWrapper86_f18036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 55) = a (.wire 50 39) * a (.virt 9999) := by
  have c56502 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56503 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56504 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_13
  simp only [← c56502, ← c56503, ← c56504] at e_919_13
  have hr := e_919_13
  linear_combination hr

theorem publicBatchWrapper86_f18037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 59) = a (.wire 50 39) * a (.virt 10000) := by
  have c56505 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56506 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56507 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_14
  simp only [← c56505, ← c56506, ← c56507] at e_919_14
  have hr := e_919_14
  linear_combination hr

theorem publicBatchWrapper86_f18038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 63) = a (.wire 50 39) * a (.virt 10001) := by
  have c56508 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56509 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56510 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_15
  simp only [← c56508, ← c56509, ← c56510] at e_919_15
  have hr := e_919_15
  linear_combination hr

theorem publicBatchWrapper86_f18039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 67) = a (.wire 50 75) * a (.virt 10170) := by
  have c56511 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56512 := (publicBatchWrapper86_copies1766 a h).1
  have c56513 := (publicBatchWrapper86_copies1766 a h).2.1
  have e_919_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_16
  simp only [← c56511, ← c56512, ← c56513] at e_919_16
  have hr := e_919_16
  linear_combination hr

theorem publicBatchWrapper86_f18040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 71) = a (.wire 50 75) * a (.virt 10171) := by
  have c56514 := (publicBatchWrapper86_copies1766 a h).2.2.1
  have c56515 := (publicBatchWrapper86_copies1766 a h).2.2.2.1
  have c56516 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.1
  have e_919_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_17
  simp only [← c56514, ← c56515, ← c56516] at e_919_17
  have hr := e_919_17
  linear_combination hr

theorem publicBatchWrapper86_f18041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 75) = a (.wire 50 75) * a (.virt 10172) := by
  have c56517 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.1
  have c56518 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.1
  have c56519 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.1
  have e_919_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_18
  simp only [← c56517, ← c56518, ← c56519] at e_919_18
  have hr := e_919_18
  linear_combination hr

theorem publicBatchWrapper86_f18042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 79) = a (.wire 50 75) * a (.virt 10173) := by
  have c56520 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.1
  have c56521 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.1
  have c56522 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_919_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_19
  simp only [← c56520, ← c56521, ← c56522] at e_919_19
  have hr := e_919_19
  linear_combination hr

theorem publicBatchWrapper86_f18043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 3) = a (.wire 50 75) * a (.virt 10174) := by
  have c56523 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56524 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56525 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_0
  simp only [← c56523, ← c56524, ← c56525] at e_920_0
  have hr := e_920_0
  linear_combination hr

theorem publicBatchWrapper86_f18044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 7) = a (.wire 50 75) * a (.virt 10175) := by
  have c56526 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56527 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56528 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_1
  simp only [← c56526, ← c56527, ← c56528] at e_920_1
  have hr := e_920_1
  linear_combination hr

theorem publicBatchWrapper86_f18045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 11) = a (.wire 50 75) * a (.virt 10176) := by
  have c56529 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56530 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56531 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_2
  simp only [← c56529, ← c56530, ← c56531] at e_920_2
  have hr := e_920_2
  linear_combination hr

theorem publicBatchWrapper86_f18046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 15) = a (.wire 50 75) * a (.virt 10177) := by
  have c56532 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56533 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56534 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_3
  simp only [← c56532, ← c56533, ← c56534] at e_920_3
  have hr := e_920_3
  linear_combination hr

theorem publicBatchWrapper86_f18047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 19) = a (.wire 50 75) * a (.virt 10178) := by
  have c56535 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56536 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56537 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_4
  simp only [← c56535, ← c56536, ← c56537] at e_920_4
  have hr := e_920_4
  linear_combination hr

theorem publicBatchWrapper86_f18048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 23) = a (.wire 50 75) * a (.virt 10179) := by
  have c56538 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56539 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56540 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_5
  simp only [← c56538, ← c56539, ← c56540] at e_920_5
  have hr := e_920_5
  linear_combination hr

theorem publicBatchWrapper86_f18049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 27) = a (.wire 50 75) * a (.virt 10180) := by
  have c56541 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56542 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56543 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_920_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_6
  simp only [← c56541, ← c56542, ← c56543] at e_920_6
  have hr := e_920_6
  linear_combination hr

theorem publicBatchWrapper86_f18050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 31) = a (.wire 50 75) * a (.virt 10181) := by
  have c56544 := (publicBatchWrapper86_copies1767 a h).1
  have c56545 := (publicBatchWrapper86_copies1767 a h).2.1
  have c56546 := (publicBatchWrapper86_copies1767 a h).2.2.1
  have e_920_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_7
  simp only [← c56544, ← c56545, ← c56546] at e_920_7
  have hr := e_920_7
  linear_combination hr

theorem publicBatchWrapper86_f18051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 35) = a (.wire 50 75) * a (.virt 10182) := by
  have c56547 := (publicBatchWrapper86_copies1767 a h).2.2.2.1
  have c56548 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.1
  have c56549 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.1
  have e_920_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_8
  simp only [← c56547, ← c56548, ← c56549] at e_920_8
  have hr := e_920_8
  linear_combination hr

theorem publicBatchWrapper86_f18052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 39) = a (.wire 50 75) * a (.virt 10183) := by
  have c56550 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.1
  have c56551 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.1
  have c56552 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.1
  have e_920_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_9
  simp only [← c56550, ← c56551, ← c56552] at e_920_9
  have hr := e_920_9
  linear_combination hr

theorem publicBatchWrapper86_f18053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 43) = a (.wire 50 75) * a (.virt 10184) := by
  have c56553 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.1
  have c56554 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56555 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_10
  simp only [← c56553, ← c56554, ← c56555] at e_920_10
  have hr := e_920_10
  linear_combination hr

theorem publicBatchWrapper86_f18054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 47) = a (.wire 50 75) * a (.virt 10185) := by
  have c56556 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56557 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56558 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_11
  simp only [← c56556, ← c56557, ← c56558] at e_920_11
  have hr := e_920_11
  linear_combination hr

theorem publicBatchWrapper86_f18055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 51) = a (.wire 50 75) * a (.virt 10186) := by
  have c56559 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56560 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56561 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_12
  simp only [← c56559, ← c56560, ← c56561] at e_920_12
  have hr := e_920_12
  linear_combination hr

theorem publicBatchWrapper86_f18056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 55) = a (.wire 50 75) * a (.virt 10187) := by
  have c56562 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56563 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56564 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_13
  simp only [← c56562, ← c56563, ← c56564] at e_920_13
  have hr := e_920_13
  linear_combination hr

theorem publicBatchWrapper86_f18057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 59) = a (.wire 50 75) * a (.virt 10188) := by
  have c56565 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56566 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56567 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_14
  simp only [← c56565, ← c56566, ← c56567] at e_920_14
  have hr := e_920_14
  linear_combination hr

theorem publicBatchWrapper86_f18058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 63) = a (.wire 50 75) * a (.virt 10189) := by
  have c56568 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56569 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56570 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_15
  simp only [← c56568, ← c56569, ← c56570] at e_920_15
  have hr := e_920_15
  linear_combination hr

theorem publicBatchWrapper86_f18059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 67) = a (.wire 50 75) * a (.virt 10190) := by
  have c56571 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56572 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56573 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_16
  simp only [← c56571, ← c56572, ← c56573] at e_920_16
  have hr := e_920_16
  linear_combination hr

theorem publicBatchWrapper86_f18060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 71) = a (.wire 50 75) * a (.virt 10191) := by
  have c56574 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56575 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56576 := (publicBatchWrapper86_copies1768 a h).1
  have e_920_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_17
  simp only [← c56574, ← c56575, ← c56576] at e_920_17
  have hr := e_920_17
  linear_combination hr

theorem publicBatchWrapper86_f18061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 75) = a (.wire 50 75) * a (.virt 10192) := by
  have c56577 := (publicBatchWrapper86_copies1768 a h).2.1
  have c56578 := (publicBatchWrapper86_copies1768 a h).2.2.1
  have c56579 := (publicBatchWrapper86_copies1768 a h).2.2.2.1
  have e_920_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_18
  simp only [← c56577, ← c56578, ← c56579] at e_920_18
  have hr := e_920_18
  linear_combination hr

theorem publicBatchWrapper86_f18062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 79) = a (.wire 50 75) * a (.virt 10193) := by
  have c56580 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.1
  have c56581 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.1
  have c56582 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.1
  have e_920_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_19
  simp only [← c56580, ← c56581, ← c56582] at e_920_19
  have hr := e_920_19
  linear_combination hr

theorem publicBatchWrapper86_f18063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 3) = a (.wire 50 75) * a (.virt 10194) := by
  have c56583 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.1
  have c56584 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.1
  have c56585 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.1
  have e_921_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_0
  simp only [← c56583, ← c56584, ← c56585] at e_921_0
  have hr := e_921_0
  linear_combination hr

theorem publicBatchWrapper86_f18064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 7) = a (.wire 50 75) * a (.virt 10195) := by
  have c56586 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56587 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56588 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_1
  simp only [← c56586, ← c56587, ← c56588] at e_921_1
  have hr := e_921_1
  linear_combination hr

theorem publicBatchWrapper86_f18065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 11) = a (.wire 50 75) * a (.virt 10196) := by
  have c56589 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56590 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56591 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_2
  simp only [← c56589, ← c56590, ← c56591] at e_921_2
  have hr := e_921_2
  linear_combination hr

theorem publicBatchWrapper86_f18066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 15) = a (.wire 50 75) * a (.virt 10197) := by
  have c56592 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56593 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56594 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_3
  simp only [← c56592, ← c56593, ← c56594] at e_921_3
  have hr := e_921_3
  linear_combination hr

theorem publicBatchWrapper86_f18067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 19) = a (.wire 50 75) * a (.virt 10198) := by
  have c56595 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56596 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56597 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_4
  simp only [← c56595, ← c56596, ← c56597] at e_921_4
  have hr := e_921_4
  linear_combination hr

theorem publicBatchWrapper86_f18068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 23) = a (.wire 50 75) * a (.virt 10199) := by
  have c56598 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56599 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56600 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_5
  simp only [← c56598, ← c56599, ← c56600] at e_921_5
  have hr := e_921_5
  linear_combination hr

theorem publicBatchWrapper86_f18069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 27) = a (.wire 50 75) * a (.virt 10200) := by
  have c56601 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56602 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56603 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_6
  simp only [← c56601, ← c56602, ← c56603] at e_921_6
  have hr := e_921_6
  linear_combination hr

theorem publicBatchWrapper86_f18070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 31) = a (.wire 50 75) * a (.virt 10201) := by
  have c56604 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56605 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56606 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_7
  simp only [← c56604, ← c56605, ← c56606] at e_921_7
  have hr := e_921_7
  linear_combination hr

theorem publicBatchWrapper86_f18071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 35) = a (.wire 52 31) * a (.virt 10370) := by
  have c56607 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56608 := (publicBatchWrapper86_copies1769 a h).1
  have c56609 := (publicBatchWrapper86_copies1769 a h).2.1
  have e_921_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_8
  simp only [← c56607, ← c56608, ← c56609] at e_921_8
  have hr := e_921_8
  linear_combination hr

theorem publicBatchWrapper86_f18072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 39) = a (.wire 52 31) * a (.virt 10371) := by
  have c56610 := (publicBatchWrapper86_copies1769 a h).2.2.1
  have c56611 := (publicBatchWrapper86_copies1769 a h).2.2.2.1
  have c56612 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.1
  have e_921_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_9
  simp only [← c56610, ← c56611, ← c56612] at e_921_9
  have hr := e_921_9
  linear_combination hr

theorem publicBatchWrapper86_f18073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 43) = a (.wire 52 31) * a (.virt 10372) := by
  have c56613 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.1
  have c56614 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.1
  have c56615 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.1
  have e_921_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_10
  simp only [← c56613, ← c56614, ← c56615] at e_921_10
  have hr := e_921_10
  linear_combination hr

theorem publicBatchWrapper86_f18074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 47) = a (.wire 52 31) * a (.virt 10373) := by
  have c56616 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.1
  have c56617 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.1
  have c56618 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_921_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_11
  simp only [← c56616, ← c56617, ← c56618] at e_921_11
  have hr := e_921_11
  linear_combination hr

theorem publicBatchWrapper86_f18075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 51) = a (.wire 52 31) * a (.virt 10374) := by
  have c56619 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56620 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56621 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_12
  simp only [← c56619, ← c56620, ← c56621] at e_921_12
  have hr := e_921_12
  linear_combination hr

theorem publicBatchWrapper86_f18076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 55) = a (.wire 52 31) * a (.virt 10375) := by
  have c56622 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56623 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56624 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_13
  simp only [← c56622, ← c56623, ← c56624] at e_921_13
  have hr := e_921_13
  linear_combination hr

theorem publicBatchWrapper86_f18077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 59) = a (.wire 52 31) * a (.virt 10376) := by
  have c56625 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56626 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56627 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_14
  simp only [← c56625, ← c56626, ← c56627] at e_921_14
  have hr := e_921_14
  linear_combination hr

theorem publicBatchWrapper86_f18078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 63) = a (.wire 52 31) * a (.virt 10377) := by
  have c56628 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56629 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56630 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_15
  simp only [← c56628, ← c56629, ← c56630] at e_921_15
  have hr := e_921_15
  linear_combination hr

theorem publicBatchWrapper86_f18079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 67) = a (.wire 52 31) * a (.virt 10378) := by
  have c56631 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56632 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56633 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_16
  simp only [← c56631, ← c56632, ← c56633] at e_921_16
  have hr := e_921_16
  linear_combination hr

theorem publicBatchWrapper86_f18080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 71) = a (.wire 52 31) * a (.virt 10379) := by
  have c56634 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56635 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56636 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_17
  simp only [← c56634, ← c56635, ← c56636] at e_921_17
  have hr := e_921_17
  linear_combination hr

theorem publicBatchWrapper86_f18081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 75) = a (.wire 52 31) * a (.virt 10380) := by
  have c56637 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56638 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56639 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_921_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_18
  simp only [← c56637, ← c56638, ← c56639] at e_921_18
  have hr := e_921_18
  linear_combination hr

theorem publicBatchWrapper86_f18082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 79) = a (.wire 52 31) * a (.virt 10381) := by
  have c56640 := (publicBatchWrapper86_copies1770 a h).1
  have c56641 := (publicBatchWrapper86_copies1770 a h).2.1
  have c56642 := (publicBatchWrapper86_copies1770 a h).2.2.1
  have e_921_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_19
  simp only [← c56640, ← c56641, ← c56642] at e_921_19
  have hr := e_921_19
  linear_combination hr

theorem publicBatchWrapper86_f18083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 3) = a (.wire 52 31) * a (.virt 10382) := by
  have c56643 := (publicBatchWrapper86_copies1770 a h).2.2.2.1
  have c56644 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.1
  have c56645 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.1
  have e_922_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_0
  simp only [← c56643, ← c56644, ← c56645] at e_922_0
  have hr := e_922_0
  linear_combination hr

theorem publicBatchWrapper86_f18084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 7) = a (.wire 52 31) * a (.virt 10383) := by
  have c56646 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.1
  have c56647 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.1
  have c56648 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.1
  have e_922_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_1
  simp only [← c56646, ← c56647, ← c56648] at e_922_1
  have hr := e_922_1
  linear_combination hr

theorem publicBatchWrapper86_f18085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 11) = a (.wire 52 31) * a (.virt 10384) := by
  have c56649 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.1
  have c56650 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56651 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_2
  simp only [← c56649, ← c56650, ← c56651] at e_922_2
  have hr := e_922_2
  linear_combination hr

theorem publicBatchWrapper86_f18086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 15) = a (.wire 52 31) * a (.virt 10385) := by
  have c56652 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56653 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56654 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_3
  simp only [← c56652, ← c56653, ← c56654] at e_922_3
  have hr := e_922_3
  linear_combination hr

theorem publicBatchWrapper86_f18087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 19) = a (.wire 52 31) * a (.virt 10386) := by
  have c56655 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56656 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56657 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_4
  simp only [← c56655, ← c56656, ← c56657] at e_922_4
  have hr := e_922_4
  linear_combination hr

theorem publicBatchWrapper86_f18088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 23) = a (.wire 52 31) * a (.virt 10387) := by
  have c56658 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56659 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56660 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_5
  simp only [← c56658, ← c56659, ← c56660] at e_922_5
  have hr := e_922_5
  linear_combination hr

theorem publicBatchWrapper86_f18089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 27) = a (.wire 52 31) * a (.virt 10388) := by
  have c56661 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56662 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56663 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_6
  simp only [← c56661, ← c56662, ← c56663] at e_922_6
  have hr := e_922_6
  linear_combination hr

theorem publicBatchWrapper86_f18090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 31) = a (.wire 52 31) * a (.virt 10389) := by
  have c56664 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56665 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56666 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_7
  simp only [← c56664, ← c56665, ← c56666] at e_922_7
  have hr := e_922_7
  linear_combination hr

theorem publicBatchWrapper86_f18091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 35) = a (.wire 52 31) * a (.virt 10390) := by
  have c56667 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56668 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56669 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_8
  simp only [← c56667, ← c56668, ← c56669] at e_922_8
  have hr := e_922_8
  linear_combination hr

theorem publicBatchWrapper86_f18092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 39) = a (.wire 52 31) * a (.virt 10391) := by
  have c56670 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56671 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56672 := (publicBatchWrapper86_copies1771 a h).1
  have e_922_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_9
  simp only [← c56670, ← c56671, ← c56672] at e_922_9
  have hr := e_922_9
  linear_combination hr

theorem publicBatchWrapper86_f18093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 43) = a (.wire 52 31) * a (.virt 10392) := by
  have c56673 := (publicBatchWrapper86_copies1771 a h).2.1
  have c56674 := (publicBatchWrapper86_copies1771 a h).2.2.1
  have c56675 := (publicBatchWrapper86_copies1771 a h).2.2.2.1
  have e_922_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_10
  simp only [← c56673, ← c56674, ← c56675] at e_922_10
  have hr := e_922_10
  linear_combination hr

theorem publicBatchWrapper86_f18094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 47) = a (.wire 52 31) * a (.virt 10393) := by
  have c56676 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.1
  have c56677 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.1
  have c56678 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.1
  have e_922_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_11
  simp only [← c56676, ← c56677, ← c56678] at e_922_11
  have hr := e_922_11
  linear_combination hr

theorem publicBatchWrapper86_f18095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 51) = a (.wire 52 31) * a (.virt 10394) := by
  have c56679 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.1
  have c56680 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.1
  have c56681 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.1
  have e_922_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_12
  simp only [← c56679, ← c56680, ← c56681] at e_922_12
  have hr := e_922_12
  linear_combination hr

theorem publicBatchWrapper86_f18096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 55) = a (.wire 52 31) * a (.virt 10395) := by
  have c56682 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56683 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56684 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_13
  simp only [← c56682, ← c56683, ← c56684] at e_922_13
  have hr := e_922_13
  linear_combination hr

theorem publicBatchWrapper86_f18097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 59) = a (.wire 52 31) * a (.virt 10396) := by
  have c56685 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56686 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56687 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_14
  simp only [← c56685, ← c56686, ← c56687] at e_922_14
  have hr := e_922_14
  linear_combination hr

theorem publicBatchWrapper86_f18098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 63) = a (.wire 52 31) * a (.virt 10397) := by
  have c56688 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56689 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56690 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_15
  simp only [← c56688, ← c56689, ← c56690] at e_922_15
  have hr := e_922_15
  linear_combination hr

theorem publicBatchWrapper86_f18099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 67) = a (.wire 52 31) * a (.virt 10398) := by
  have c56691 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56692 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56693 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_16
  simp only [← c56691, ← c56692, ← c56693] at e_922_16
  have hr := e_922_16
  linear_combination hr

theorem publicBatchWrapper86_f18100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 71) = a (.wire 52 31) * a (.virt 10399) := by
  have c56694 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56695 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56696 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_17
  simp only [← c56694, ← c56695, ← c56696] at e_922_17
  have hr := e_922_17
  linear_combination hr

theorem publicBatchWrapper86_f18101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 75) = a (.wire 52 31) * a (.virt 10400) := by
  have c56697 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56698 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56699 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_18
  simp only [← c56697, ← c56698, ← c56699] at e_922_18
  have hr := e_922_18
  linear_combination hr

theorem publicBatchWrapper86_f18102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 79) = a (.wire 52 31) * a (.virt 10401) := by
  have c56700 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56701 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56702 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_19
  simp only [← c56700, ← c56701, ← c56702] at e_922_19
  have hr := e_922_19
  linear_combination hr

theorem publicBatchWrapper86_f18103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 3) = a (.wire 52 67) * a (.virt 10570) := by
  have c56703 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56704 := (publicBatchWrapper86_copies1772 a h).1
  have c56705 := (publicBatchWrapper86_copies1772 a h).2.1
  have e_923_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_0
  simp only [← c56703, ← c56704, ← c56705] at e_923_0
  have hr := e_923_0
  linear_combination hr

theorem publicBatchWrapper86_f18104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 7) = a (.wire 52 67) * a (.virt 10571) := by
  have c56706 := (publicBatchWrapper86_copies1772 a h).2.2.1
  have c56707 := (publicBatchWrapper86_copies1772 a h).2.2.2.1
  have c56708 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.1
  have e_923_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_1
  simp only [← c56706, ← c56707, ← c56708] at e_923_1
  have hr := e_923_1
  linear_combination hr

theorem publicBatchWrapper86_f18105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 11) = a (.wire 52 67) * a (.virt 10572) := by
  have c56709 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.1
  have c56710 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.1
  have c56711 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.1
  have e_923_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_2
  simp only [← c56709, ← c56710, ← c56711] at e_923_2
  have hr := e_923_2
  linear_combination hr

theorem publicBatchWrapper86_f18106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 15) = a (.wire 52 67) * a (.virt 10573) := by
  have c56712 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.1
  have c56713 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.1
  have c56714 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_923_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_3
  simp only [← c56712, ← c56713, ← c56714] at e_923_3
  have hr := e_923_3
  linear_combination hr

theorem publicBatchWrapper86_f18107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 19) = a (.wire 52 67) * a (.virt 10574) := by
  have c56715 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56716 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56717 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_4
  simp only [← c56715, ← c56716, ← c56717] at e_923_4
  have hr := e_923_4
  linear_combination hr

theorem publicBatchWrapper86_f18108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 23) = a (.wire 52 67) * a (.virt 10575) := by
  have c56718 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56719 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56720 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_5
  simp only [← c56718, ← c56719, ← c56720] at e_923_5
  have hr := e_923_5
  linear_combination hr

theorem publicBatchWrapper86_f18109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 27) = a (.wire 52 67) * a (.virt 10576) := by
  have c56721 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56722 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56723 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_6
  simp only [← c56721, ← c56722, ← c56723] at e_923_6
  have hr := e_923_6
  linear_combination hr

theorem publicBatchWrapper86_f18110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 31) = a (.wire 52 67) * a (.virt 10577) := by
  have c56724 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56725 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56726 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_7
  simp only [← c56724, ← c56725, ← c56726] at e_923_7
  have hr := e_923_7
  linear_combination hr

theorem publicBatchWrapper86_f18111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 35) = a (.wire 52 67) * a (.virt 10578) := by
  have c56727 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56728 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56729 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_8
  simp only [← c56727, ← c56728, ← c56729] at e_923_8
  have hr := e_923_8
  linear_combination hr

theorem publicBatchWrapper86_f18112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 39) = a (.wire 52 67) * a (.virt 10579) := by
  have c56730 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56731 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56732 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_9
  simp only [← c56730, ← c56731, ← c56732] at e_923_9
  have hr := e_923_9
  linear_combination hr

theorem publicBatchWrapper86_f18113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 43) = a (.wire 52 67) * a (.virt 10580) := by
  have c56733 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56734 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56735 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_923_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_10
  simp only [← c56733, ← c56734, ← c56735] at e_923_10
  have hr := e_923_10
  linear_combination hr

theorem publicBatchWrapper86_f18114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 47) = a (.wire 52 67) * a (.virt 10581) := by
  have c56736 := (publicBatchWrapper86_copies1773 a h).1
  have c56737 := (publicBatchWrapper86_copies1773 a h).2.1
  have c56738 := (publicBatchWrapper86_copies1773 a h).2.2.1
  have e_923_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_11
  simp only [← c56736, ← c56737, ← c56738] at e_923_11
  have hr := e_923_11
  linear_combination hr

theorem publicBatchWrapper86_f18115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 51) = a (.wire 52 67) * a (.virt 10582) := by
  have c56739 := (publicBatchWrapper86_copies1773 a h).2.2.2.1
  have c56740 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.1
  have c56741 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.1
  have e_923_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_12
  simp only [← c56739, ← c56740, ← c56741] at e_923_12
  have hr := e_923_12
  linear_combination hr

theorem publicBatchWrapper86_f18116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 55) = a (.wire 52 67) * a (.virt 10583) := by
  have c56742 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.1
  have c56743 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.1
  have c56744 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.1
  have e_923_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_13
  simp only [← c56742, ← c56743, ← c56744] at e_923_13
  have hr := e_923_13
  linear_combination hr

theorem publicBatchWrapper86_f18117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 59) = a (.wire 52 67) * a (.virt 10584) := by
  have c56745 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.1
  have c56746 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56747 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_14
  simp only [← c56745, ← c56746, ← c56747] at e_923_14
  have hr := e_923_14
  linear_combination hr

theorem publicBatchWrapper86_f18118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 63) = a (.wire 52 67) * a (.virt 10585) := by
  have c56748 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56749 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56750 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_15
  simp only [← c56748, ← c56749, ← c56750] at e_923_15
  have hr := e_923_15
  linear_combination hr

theorem publicBatchWrapper86_f18119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 67) = a (.wire 52 67) * a (.virt 10586) := by
  have c56751 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56752 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56753 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_16
  simp only [← c56751, ← c56752, ← c56753] at e_923_16
  have hr := e_923_16
  linear_combination hr

theorem publicBatchWrapper86_f18120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 71) = a (.wire 52 67) * a (.virt 10587) := by
  have c56754 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56755 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56756 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_17
  simp only [← c56754, ← c56755, ← c56756] at e_923_17
  have hr := e_923_17
  linear_combination hr

theorem publicBatchWrapper86_f18121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 75) = a (.wire 52 67) * a (.virt 10588) := by
  have c56757 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56758 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56759 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_18
  simp only [← c56757, ← c56758, ← c56759] at e_923_18
  have hr := e_923_18
  linear_combination hr

theorem publicBatchWrapper86_f18122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 79) = a (.wire 52 67) * a (.virt 10589) := by
  have c56760 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56761 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56762 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_19
  simp only [← c56760, ← c56761, ← c56762] at e_923_19
  have hr := e_923_19
  linear_combination hr

theorem publicBatchWrapper86_f18123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 3) = a (.wire 52 67) * a (.virt 10590) := by
  have c56763 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56764 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56765 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_0
  simp only [← c56763, ← c56764, ← c56765] at e_924_0
  have hr := e_924_0
  linear_combination hr

theorem publicBatchWrapper86_f18124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 7) = a (.wire 52 67) * a (.virt 10591) := by
  have c56766 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56767 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56768 := (publicBatchWrapper86_copies1774 a h).1
  have e_924_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_1
  simp only [← c56766, ← c56767, ← c56768] at e_924_1
  have hr := e_924_1
  linear_combination hr

theorem publicBatchWrapper86_f18125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 11) = a (.wire 52 67) * a (.virt 10592) := by
  have c56769 := (publicBatchWrapper86_copies1774 a h).2.1
  have c56770 := (publicBatchWrapper86_copies1774 a h).2.2.1
  have c56771 := (publicBatchWrapper86_copies1774 a h).2.2.2.1
  have e_924_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_2
  simp only [← c56769, ← c56770, ← c56771] at e_924_2
  have hr := e_924_2
  linear_combination hr

theorem publicBatchWrapper86_f18126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 15) = a (.wire 52 67) * a (.virt 10593) := by
  have c56772 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.1
  have c56773 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.1
  have c56774 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.1
  have e_924_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_3
  simp only [← c56772, ← c56773, ← c56774] at e_924_3
  have hr := e_924_3
  linear_combination hr

theorem publicBatchWrapper86_f18127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 19) = a (.wire 52 67) * a (.virt 10594) := by
  have c56775 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.1
  have c56776 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.1
  have c56777 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.1
  have e_924_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_4
  simp only [← c56775, ← c56776, ← c56777] at e_924_4
  have hr := e_924_4
  linear_combination hr

theorem publicBatchWrapper86_f18128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 23) = a (.wire 52 67) * a (.virt 10595) := by
  have c56778 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56779 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56780 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_5
  simp only [← c56778, ← c56779, ← c56780] at e_924_5
  have hr := e_924_5
  linear_combination hr

theorem publicBatchWrapper86_f18129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 27) = a (.wire 52 67) * a (.virt 10596) := by
  have c56781 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56782 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56783 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_6
  simp only [← c56781, ← c56782, ← c56783] at e_924_6
  have hr := e_924_6
  linear_combination hr

theorem publicBatchWrapper86_f18130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 31) = a (.wire 52 67) * a (.virt 10597) := by
  have c56784 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56785 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56786 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_7
  simp only [← c56784, ← c56785, ← c56786] at e_924_7
  have hr := e_924_7
  linear_combination hr

theorem publicBatchWrapper86_f18131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 35) = a (.wire 52 67) * a (.virt 10598) := by
  have c56787 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56788 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56789 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_8
  simp only [← c56787, ← c56788, ← c56789] at e_924_8
  have hr := e_924_8
  linear_combination hr

theorem publicBatchWrapper86_f18132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 39) = a (.wire 52 67) * a (.virt 10599) := by
  have c56790 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56791 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56792 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_9
  simp only [← c56790, ← c56791, ← c56792] at e_924_9
  have hr := e_924_9
  linear_combination hr

theorem publicBatchWrapper86_f18133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 43) = a (.wire 52 67) * a (.virt 10600) := by
  have c56793 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56794 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56795 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_10
  simp only [← c56793, ← c56794, ← c56795] at e_924_10
  have hr := e_924_10
  linear_combination hr

theorem publicBatchWrapper86_f18134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 47) = a (.wire 52 67) * a (.virt 10601) := by
  have c56796 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56797 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56798 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_11
  simp only [← c56796, ← c56797, ← c56798] at e_924_11
  have hr := e_924_11
  linear_combination hr

theorem publicBatchWrapper86_f18135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 51) = a (.wire 55 23) * a (.virt 10770) := by
  have c56799 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56800 := (publicBatchWrapper86_copies1775 a h).1
  have c56801 := (publicBatchWrapper86_copies1775 a h).2.1
  have e_924_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_12
  simp only [← c56799, ← c56800, ← c56801] at e_924_12
  have hr := e_924_12
  linear_combination hr

theorem publicBatchWrapper86_f18136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 55) = a (.wire 55 23) * a (.virt 10771) := by
  have c56802 := (publicBatchWrapper86_copies1775 a h).2.2.1
  have c56803 := (publicBatchWrapper86_copies1775 a h).2.2.2.1
  have c56804 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.1
  have e_924_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_13
  simp only [← c56802, ← c56803, ← c56804] at e_924_13
  have hr := e_924_13
  linear_combination hr

theorem publicBatchWrapper86_f18137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 59) = a (.wire 55 23) * a (.virt 10772) := by
  have c56805 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.1
  have c56806 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.1
  have c56807 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.1
  have e_924_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_14
  simp only [← c56805, ← c56806, ← c56807] at e_924_14
  have hr := e_924_14
  linear_combination hr

theorem publicBatchWrapper86_f18138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 63) = a (.wire 55 23) * a (.virt 10773) := by
  have c56808 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.1
  have c56809 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.1
  have c56810 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_924_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_15
  simp only [← c56808, ← c56809, ← c56810] at e_924_15
  have hr := e_924_15
  linear_combination hr

theorem publicBatchWrapper86_f18139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 67) = a (.wire 55 23) * a (.virt 10774) := by
  have c56811 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56812 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56813 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_16
  simp only [← c56811, ← c56812, ← c56813] at e_924_16
  have hr := e_924_16
  linear_combination hr

theorem publicBatchWrapper86_f18140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 71) = a (.wire 55 23) * a (.virt 10775) := by
  have c56814 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56815 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56816 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_17
  simp only [← c56814, ← c56815, ← c56816] at e_924_17
  have hr := e_924_17
  linear_combination hr

theorem publicBatchWrapper86_f18141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 75) = a (.wire 55 23) * a (.virt 10776) := by
  have c56817 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56818 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56819 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_18
  simp only [← c56817, ← c56818, ← c56819] at e_924_18
  have hr := e_924_18
  linear_combination hr

theorem publicBatchWrapper86_f18142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 79) = a (.wire 55 23) * a (.virt 10777) := by
  have c56820 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56821 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56822 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_19
  simp only [← c56820, ← c56821, ← c56822] at e_924_19
  have hr := e_924_19
  linear_combination hr

theorem publicBatchWrapper86_f18143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 3) = a (.wire 55 23) * a (.virt 10778) := by
  have c56823 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56824 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56825 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_0
  simp only [← c56823, ← c56824, ← c56825] at e_925_0
  have hr := e_925_0
  linear_combination hr

theorem publicBatchWrapper86_f18144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 7) = a (.wire 55 23) * a (.virt 10779) := by
  have c56826 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56827 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56828 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_1
  simp only [← c56826, ← c56827, ← c56828] at e_925_1
  have hr := e_925_1
  linear_combination hr

theorem publicBatchWrapper86_f18145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 11) = a (.wire 55 23) * a (.virt 10780) := by
  have c56829 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56830 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56831 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_925_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_2
  simp only [← c56829, ← c56830, ← c56831] at e_925_2
  have hr := e_925_2
  linear_combination hr

theorem publicBatchWrapper86_f18146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 15) = a (.wire 55 23) * a (.virt 10781) := by
  have c56832 := (publicBatchWrapper86_copies1776 a h).1
  have c56833 := (publicBatchWrapper86_copies1776 a h).2.1
  have c56834 := (publicBatchWrapper86_copies1776 a h).2.2.1
  have e_925_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_3
  simp only [← c56832, ← c56833, ← c56834] at e_925_3
  have hr := e_925_3
  linear_combination hr

theorem publicBatchWrapper86_f18147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 19) = a (.wire 55 23) * a (.virt 10782) := by
  have c56835 := (publicBatchWrapper86_copies1776 a h).2.2.2.1
  have c56836 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.1
  have c56837 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.1
  have e_925_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_4
  simp only [← c56835, ← c56836, ← c56837] at e_925_4
  have hr := e_925_4
  linear_combination hr

theorem publicBatchWrapper86_f18148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 23) = a (.wire 55 23) * a (.virt 10783) := by
  have c56838 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.1
  have c56839 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.1
  have c56840 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.1
  have e_925_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_5
  simp only [← c56838, ← c56839, ← c56840] at e_925_5
  have hr := e_925_5
  linear_combination hr

theorem publicBatchWrapper86_f18149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 27) = a (.wire 55 23) * a (.virt 10784) := by
  have c56841 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.1
  have c56842 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56843 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_6
  simp only [← c56841, ← c56842, ← c56843] at e_925_6
  have hr := e_925_6
  linear_combination hr

theorem publicBatchWrapper86_f18150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 31) = a (.wire 55 23) * a (.virt 10785) := by
  have c56844 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56845 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56846 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_7
  simp only [← c56844, ← c56845, ← c56846] at e_925_7
  have hr := e_925_7
  linear_combination hr

theorem publicBatchWrapper86_f18151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 35) = a (.wire 55 23) * a (.virt 10786) := by
  have c56847 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56848 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56849 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_8
  simp only [← c56847, ← c56848, ← c56849] at e_925_8
  have hr := e_925_8
  linear_combination hr

theorem publicBatchWrapper86_f18152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 39) = a (.wire 55 23) * a (.virt 10787) := by
  have c56850 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56851 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56852 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_9
  simp only [← c56850, ← c56851, ← c56852] at e_925_9
  have hr := e_925_9
  linear_combination hr

theorem publicBatchWrapper86_f18153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 43) = a (.wire 55 23) * a (.virt 10788) := by
  have c56853 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56854 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56855 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_10
  simp only [← c56853, ← c56854, ← c56855] at e_925_10
  have hr := e_925_10
  linear_combination hr

theorem publicBatchWrapper86_f18154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 47) = a (.wire 55 23) * a (.virt 10789) := by
  have c56856 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56857 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56858 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_11
  simp only [← c56856, ← c56857, ← c56858] at e_925_11
  have hr := e_925_11
  linear_combination hr

theorem publicBatchWrapper86_f18155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 51) = a (.wire 55 23) * a (.virt 10790) := by
  have c56859 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56860 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56861 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_12
  simp only [← c56859, ← c56860, ← c56861] at e_925_12
  have hr := e_925_12
  linear_combination hr

theorem publicBatchWrapper86_f18156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 55) = a (.wire 55 23) * a (.virt 10791) := by
  have c56862 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56863 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56864 := (publicBatchWrapper86_copies1777 a h).1
  have e_925_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_13
  simp only [← c56862, ← c56863, ← c56864] at e_925_13
  have hr := e_925_13
  linear_combination hr

theorem publicBatchWrapper86_f18157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 59) = a (.wire 55 23) * a (.virt 10792) := by
  have c56865 := (publicBatchWrapper86_copies1777 a h).2.1
  have c56866 := (publicBatchWrapper86_copies1777 a h).2.2.1
  have c56867 := (publicBatchWrapper86_copies1777 a h).2.2.2.1
  have e_925_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_14
  simp only [← c56865, ← c56866, ← c56867] at e_925_14
  have hr := e_925_14
  linear_combination hr

theorem publicBatchWrapper86_f18158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 63) = a (.wire 55 23) * a (.virt 10793) := by
  have c56868 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.1
  have c56869 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.1
  have c56870 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.1
  have e_925_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_15
  simp only [← c56868, ← c56869, ← c56870] at e_925_15
  have hr := e_925_15
  linear_combination hr

theorem publicBatchWrapper86_f18159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 67) = a (.wire 55 23) * a (.virt 10794) := by
  have c56871 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.1
  have c56872 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.1
  have c56873 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.1
  have e_925_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_16
  simp only [← c56871, ← c56872, ← c56873] at e_925_16
  have hr := e_925_16
  linear_combination hr

theorem publicBatchWrapper86_f18160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 71) = a (.wire 55 23) * a (.virt 10795) := by
  have c56874 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56875 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56876 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_17
  simp only [← c56874, ← c56875, ← c56876] at e_925_17
  have hr := e_925_17
  linear_combination hr

theorem publicBatchWrapper86_f18161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 75) = a (.wire 55 23) * a (.virt 10796) := by
  have c56877 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56878 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56879 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_18
  simp only [← c56877, ← c56878, ← c56879] at e_925_18
  have hr := e_925_18
  linear_combination hr

theorem publicBatchWrapper86_f18162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 79) = a (.wire 55 23) * a (.virt 10797) := by
  have c56880 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56881 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56882 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_19
  simp only [← c56880, ← c56881, ← c56882] at e_925_19
  have hr := e_925_19
  linear_combination hr

theorem publicBatchWrapper86_f18163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 3) = a (.wire 55 23) * a (.virt 10798) := by
  have c56883 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56884 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56885 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_0
  simp only [← c56883, ← c56884, ← c56885] at e_926_0
  have hr := e_926_0
  linear_combination hr

theorem publicBatchWrapper86_f18164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 7) = a (.wire 55 23) * a (.virt 10799) := by
  have c56886 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56887 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56888 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_1
  simp only [← c56886, ← c56887, ← c56888] at e_926_1
  have hr := e_926_1
  linear_combination hr

theorem publicBatchWrapper86_f18165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 11) = a (.wire 55 23) * a (.virt 10800) := by
  have c56889 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56890 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56891 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_2
  simp only [← c56889, ← c56890, ← c56891] at e_926_2
  have hr := e_926_2
  linear_combination hr

theorem publicBatchWrapper86_f18166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 15) = a (.wire 55 23) * a (.virt 10801) := by
  have c56892 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56893 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56894 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_3
  simp only [← c56892, ← c56893, ← c56894] at e_926_3
  have hr := e_926_3
  linear_combination hr

theorem publicBatchWrapper86_f18167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 19) = a (.wire 55 59) * a (.virt 10970) := by
  have c56895 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56896 := (publicBatchWrapper86_copies1778 a h).1
  have c56897 := (publicBatchWrapper86_copies1778 a h).2.1
  have e_926_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_4
  simp only [← c56895, ← c56896, ← c56897] at e_926_4
  have hr := e_926_4
  linear_combination hr

theorem publicBatchWrapper86_f18168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 23) = a (.wire 55 59) * a (.virt 10971) := by
  have c56898 := (publicBatchWrapper86_copies1778 a h).2.2.1
  have c56899 := (publicBatchWrapper86_copies1778 a h).2.2.2.1
  have c56900 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.1
  have e_926_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_5
  simp only [← c56898, ← c56899, ← c56900] at e_926_5
  have hr := e_926_5
  linear_combination hr

theorem publicBatchWrapper86_f18169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 27) = a (.wire 55 59) * a (.virt 10972) := by
  have c56901 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.1
  have c56902 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.1
  have c56903 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.1
  have e_926_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_6
  simp only [← c56901, ← c56902, ← c56903] at e_926_6
  have hr := e_926_6
  linear_combination hr

theorem publicBatchWrapper86_f18170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 31) = a (.wire 55 59) * a (.virt 10973) := by
  have c56904 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.1
  have c56905 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.1
  have c56906 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_926_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_7
  simp only [← c56904, ← c56905, ← c56906] at e_926_7
  have hr := e_926_7
  linear_combination hr

theorem publicBatchWrapper86_f18171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 35) = a (.wire 55 59) * a (.virt 10974) := by
  have c56907 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56908 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56909 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_8
  simp only [← c56907, ← c56908, ← c56909] at e_926_8
  have hr := e_926_8
  linear_combination hr

theorem publicBatchWrapper86_f18172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 39) = a (.wire 55 59) * a (.virt 10975) := by
  have c56910 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56911 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56912 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_9
  simp only [← c56910, ← c56911, ← c56912] at e_926_9
  have hr := e_926_9
  linear_combination hr

theorem publicBatchWrapper86_f18173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 43) = a (.wire 55 59) * a (.virt 10976) := by
  have c56913 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56914 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56915 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_10
  simp only [← c56913, ← c56914, ← c56915] at e_926_10
  have hr := e_926_10
  linear_combination hr

theorem publicBatchWrapper86_f18174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 47) = a (.wire 55 59) * a (.virt 10977) := by
  have c56916 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56917 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56918 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_11
  simp only [← c56916, ← c56917, ← c56918] at e_926_11
  have hr := e_926_11
  linear_combination hr

theorem publicBatchWrapper86_f18175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 51) = a (.wire 55 59) * a (.virt 10978) := by
  have c56919 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56920 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56921 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_12
  simp only [← c56919, ← c56920, ← c56921] at e_926_12
  have hr := e_926_12
  linear_combination hr

theorem publicBatchWrapper86_f18176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 55) = a (.wire 55 59) * a (.virt 10979) := by
  have c56922 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56923 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56924 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_13
  simp only [← c56922, ← c56923, ← c56924] at e_926_13
  have hr := e_926_13
  linear_combination hr

theorem publicBatchWrapper86_f18177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 59) = a (.wire 55 59) * a (.virt 10980) := by
  have c56925 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56926 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56927 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_926_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_14
  simp only [← c56925, ← c56926, ← c56927] at e_926_14
  have hr := e_926_14
  linear_combination hr

theorem publicBatchWrapper86_f18178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 63) = a (.wire 55 59) * a (.virt 10981) := by
  have c56928 := (publicBatchWrapper86_copies1779 a h).1
  have c56929 := (publicBatchWrapper86_copies1779 a h).2.1
  have c56930 := (publicBatchWrapper86_copies1779 a h).2.2.1
  have e_926_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_15
  simp only [← c56928, ← c56929, ← c56930] at e_926_15
  have hr := e_926_15
  linear_combination hr

theorem publicBatchWrapper86_f18179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 67) = a (.wire 55 59) * a (.virt 10982) := by
  have c56931 := (publicBatchWrapper86_copies1779 a h).2.2.2.1
  have c56932 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.1
  have c56933 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.1
  have e_926_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_16
  simp only [← c56931, ← c56932, ← c56933] at e_926_16
  have hr := e_926_16
  linear_combination hr

theorem publicBatchWrapper86_f18180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 71) = a (.wire 55 59) * a (.virt 10983) := by
  have c56934 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.1
  have c56935 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.1
  have c56936 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.1
  have e_926_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_17
  simp only [← c56934, ← c56935, ← c56936] at e_926_17
  have hr := e_926_17
  linear_combination hr

theorem publicBatchWrapper86_f18181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 75) = a (.wire 55 59) * a (.virt 10984) := by
  have c56937 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.1
  have c56938 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56939 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_18
  simp only [← c56937, ← c56938, ← c56939] at e_926_18
  have hr := e_926_18
  linear_combination hr

theorem publicBatchWrapper86_f18182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 79) = a (.wire 55 59) * a (.virt 10985) := by
  have c56940 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56941 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56942 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_19
  simp only [← c56940, ← c56941, ← c56942] at e_926_19
  have hr := e_926_19
  linear_combination hr

theorem publicBatchWrapper86_f18183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 3) = a (.wire 55 59) * a (.virt 10986) := by
  have c56943 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56944 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56945 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_0
  simp only [← c56943, ← c56944, ← c56945] at e_927_0
  have hr := e_927_0
  linear_combination hr

theorem publicBatchWrapper86_f18184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 7) = a (.wire 55 59) * a (.virt 10987) := by
  have c56946 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56947 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56948 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_1
  simp only [← c56946, ← c56947, ← c56948] at e_927_1
  have hr := e_927_1
  linear_combination hr

theorem publicBatchWrapper86_f18185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 11) = a (.wire 55 59) * a (.virt 10988) := by
  have c56949 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56950 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56951 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_2
  simp only [← c56949, ← c56950, ← c56951] at e_927_2
  have hr := e_927_2
  linear_combination hr

theorem publicBatchWrapper86_f18186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 15) = a (.wire 55 59) * a (.virt 10989) := by
  have c56952 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56953 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56954 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_3
  simp only [← c56952, ← c56953, ← c56954] at e_927_3
  have hr := e_927_3
  linear_combination hr

theorem publicBatchWrapper86_f18187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 19) = a (.wire 55 59) * a (.virt 10990) := by
  have c56955 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56956 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56957 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_4
  simp only [← c56955, ← c56956, ← c56957] at e_927_4
  have hr := e_927_4
  linear_combination hr

theorem publicBatchWrapper86_f18188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 23) = a (.wire 55 59) * a (.virt 10991) := by
  have c56958 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56959 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56960 := (publicBatchWrapper86_copies1780 a h).1
  have e_927_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_5
  simp only [← c56958, ← c56959, ← c56960] at e_927_5
  have hr := e_927_5
  linear_combination hr

theorem publicBatchWrapper86_f18189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 27) = a (.wire 55 59) * a (.virt 10992) := by
  have c56961 := (publicBatchWrapper86_copies1780 a h).2.1
  have c56962 := (publicBatchWrapper86_copies1780 a h).2.2.1
  have c56963 := (publicBatchWrapper86_copies1780 a h).2.2.2.1
  have e_927_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_6
  simp only [← c56961, ← c56962, ← c56963] at e_927_6
  have hr := e_927_6
  linear_combination hr

theorem publicBatchWrapper86_f18190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 31) = a (.wire 55 59) * a (.virt 10993) := by
  have c56964 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.1
  have c56965 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.1
  have c56966 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.1
  have e_927_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_7
  simp only [← c56964, ← c56965, ← c56966] at e_927_7
  have hr := e_927_7
  linear_combination hr

theorem publicBatchWrapper86_f18191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 35) = a (.wire 55 59) * a (.virt 10994) := by
  have c56967 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.1
  have c56968 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.1
  have c56969 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.1
  have e_927_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_8
  simp only [← c56967, ← c56968, ← c56969] at e_927_8
  have hr := e_927_8
  linear_combination hr

theorem publicBatchWrapper86_f18192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 39) = a (.wire 55 59) * a (.virt 10995) := by
  have c56970 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56971 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56972 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_9
  simp only [← c56970, ← c56971, ← c56972] at e_927_9
  have hr := e_927_9
  linear_combination hr

theorem publicBatchWrapper86_f18193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 43) = a (.wire 55 59) * a (.virt 10996) := by
  have c56973 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56974 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56975 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_10
  simp only [← c56973, ← c56974, ← c56975] at e_927_10
  have hr := e_927_10
  linear_combination hr

theorem publicBatchWrapper86_f18194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 47) = a (.wire 55 59) * a (.virt 10997) := by
  have c56976 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56977 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56978 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_11
  simp only [← c56976, ← c56977, ← c56978] at e_927_11
  have hr := e_927_11
  linear_combination hr

theorem publicBatchWrapper86_f18195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 51) = a (.wire 55 59) * a (.virt 10998) := by
  have c56979 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56980 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56981 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_12
  simp only [← c56979, ← c56980, ← c56981] at e_927_12
  have hr := e_927_12
  linear_combination hr

theorem publicBatchWrapper86_f18196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 55) = a (.wire 55 59) * a (.virt 10999) := by
  have c56982 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56983 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56984 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_13
  simp only [← c56982, ← c56983, ← c56984] at e_927_13
  have hr := e_927_13
  linear_combination hr

theorem publicBatchWrapper86_f18197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 59) = a (.wire 55 59) * a (.virt 11000) := by
  have c56985 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56986 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56987 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_14
  simp only [← c56985, ← c56986, ← c56987] at e_927_14
  have hr := e_927_14
  linear_combination hr

theorem publicBatchWrapper86_f18198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 63) = a (.wire 55 59) * a (.virt 11001) := by
  have c56988 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56989 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56990 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_15
  simp only [← c56988, ← c56989, ← c56990] at e_927_15
  have hr := e_927_15
  linear_combination hr

theorem publicBatchWrapper86_f18199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 67) = a (.wire 57 15) * a (.virt 11170) := by
  have c56991 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56992 := (publicBatchWrapper86_copies1781 a h).1
  have c56993 := (publicBatchWrapper86_copies1781 a h).2.1
  have e_927_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_16
  simp only [← c56991, ← c56992, ← c56993] at e_927_16
  have hr := e_927_16
  linear_combination hr

theorem publicBatchWrapper86_f18200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 71) = a (.wire 57 15) * a (.virt 11171) := by
  have c56994 := (publicBatchWrapper86_copies1781 a h).2.2.1
  have c56995 := (publicBatchWrapper86_copies1781 a h).2.2.2.1
  have c56996 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.1
  have e_927_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_17
  simp only [← c56994, ← c56995, ← c56996] at e_927_17
  have hr := e_927_17
  linear_combination hr

theorem publicBatchWrapper86_f18201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 75) = a (.wire 57 15) * a (.virt 11172) := by
  have c56997 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.1
  have c56998 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.1
  have c56999 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.1
  have e_927_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_18
  simp only [← c56997, ← c56998, ← c56999] at e_927_18
  have hr := e_927_18
  linear_combination hr

theorem publicBatchWrapper86_f18202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 79) = a (.wire 57 15) * a (.virt 11173) := by
  have c57000 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.1
  have c57001 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.1
  have c57002 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_927_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_19
  simp only [← c57000, ← c57001, ← c57002] at e_927_19
  have hr := e_927_19
  linear_combination hr

theorem publicBatchWrapper86_f18203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 3) = a (.wire 57 15) * a (.virt 11174) := by
  have c57003 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57004 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57005 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_0
  simp only [← c57003, ← c57004, ← c57005] at e_928_0
  have hr := e_928_0
  linear_combination hr

theorem publicBatchWrapper86_f18204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 7) = a (.wire 57 15) * a (.virt 11175) := by
  have c57006 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57007 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57008 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_1
  simp only [← c57006, ← c57007, ← c57008] at e_928_1
  have hr := e_928_1
  linear_combination hr

theorem publicBatchWrapper86_f18205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 11) = a (.wire 57 15) * a (.virt 11176) := by
  have c57009 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57010 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57011 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_2
  simp only [← c57009, ← c57010, ← c57011] at e_928_2
  have hr := e_928_2
  linear_combination hr

theorem publicBatchWrapper86_f18206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 15) = a (.wire 57 15) * a (.virt 11177) := by
  have c57012 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57013 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57014 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_3
  simp only [← c57012, ← c57013, ← c57014] at e_928_3
  have hr := e_928_3
  linear_combination hr

theorem publicBatchWrapper86_f18207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 19) = a (.wire 57 15) * a (.virt 11178) := by
  have c57015 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57016 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57017 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_4
  simp only [← c57015, ← c57016, ← c57017] at e_928_4
  have hr := e_928_4
  linear_combination hr

theorem publicBatchWrapper86_f18208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 23) = a (.wire 57 15) * a (.virt 11179) := by
  have c57018 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57019 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57020 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_5
  simp only [← c57018, ← c57019, ← c57020] at e_928_5
  have hr := e_928_5
  linear_combination hr

theorem publicBatchWrapper86_f18209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 27) = a (.wire 57 15) * a (.virt 11180) := by
  have c57021 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57022 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57023 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_928_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_6
  simp only [← c57021, ← c57022, ← c57023] at e_928_6
  have hr := e_928_6
  linear_combination hr

theorem publicBatchWrapper86_f18210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 31) = a (.wire 57 15) * a (.virt 11181) := by
  have c57024 := (publicBatchWrapper86_copies1782 a h).1
  have c57025 := (publicBatchWrapper86_copies1782 a h).2.1
  have c57026 := (publicBatchWrapper86_copies1782 a h).2.2.1
  have e_928_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_7
  simp only [← c57024, ← c57025, ← c57026] at e_928_7
  have hr := e_928_7
  linear_combination hr

theorem publicBatchWrapper86_f18211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 35) = a (.wire 57 15) * a (.virt 11182) := by
  have c57027 := (publicBatchWrapper86_copies1782 a h).2.2.2.1
  have c57028 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.1
  have c57029 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.1
  have e_928_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_8
  simp only [← c57027, ← c57028, ← c57029] at e_928_8
  have hr := e_928_8
  linear_combination hr

theorem publicBatchWrapper86_f18212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 39) = a (.wire 57 15) * a (.virt 11183) := by
  have c57030 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.1
  have c57031 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.1
  have c57032 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.1
  have e_928_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_9
  simp only [← c57030, ← c57031, ← c57032] at e_928_9
  have hr := e_928_9
  linear_combination hr

theorem publicBatchWrapper86_f18213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 43) = a (.wire 57 15) * a (.virt 11184) := by
  have c57033 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.1
  have c57034 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57035 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_10
  simp only [← c57033, ← c57034, ← c57035] at e_928_10
  have hr := e_928_10
  linear_combination hr

theorem publicBatchWrapper86_f18214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 47) = a (.wire 57 15) * a (.virt 11185) := by
  have c57036 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57037 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57038 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_11
  simp only [← c57036, ← c57037, ← c57038] at e_928_11
  have hr := e_928_11
  linear_combination hr

theorem publicBatchWrapper86_f18215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 51) = a (.wire 57 15) * a (.virt 11186) := by
  have c57039 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57040 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57041 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_12
  simp only [← c57039, ← c57040, ← c57041] at e_928_12
  have hr := e_928_12
  linear_combination hr

theorem publicBatchWrapper86_f18216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 55) = a (.wire 57 15) * a (.virt 11187) := by
  have c57042 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57043 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57044 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_13
  simp only [← c57042, ← c57043, ← c57044] at e_928_13
  have hr := e_928_13
  linear_combination hr

theorem publicBatchWrapper86_f18217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 59) = a (.wire 57 15) * a (.virt 11188) := by
  have c57045 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57046 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57047 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_14
  simp only [← c57045, ← c57046, ← c57047] at e_928_14
  have hr := e_928_14
  linear_combination hr

theorem publicBatchWrapper86_f18218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 63) = a (.wire 57 15) * a (.virt 11189) := by
  have c57048 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57049 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57050 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_15
  simp only [← c57048, ← c57049, ← c57050] at e_928_15
  have hr := e_928_15
  linear_combination hr

theorem publicBatchWrapper86_f18219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 67) = a (.wire 57 15) * a (.virt 11190) := by
  have c57051 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57052 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57053 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_16
  simp only [← c57051, ← c57052, ← c57053] at e_928_16
  have hr := e_928_16
  linear_combination hr

theorem publicBatchWrapper86_f18220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 71) = a (.wire 57 15) * a (.virt 11191) := by
  have c57054 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57055 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57056 := (publicBatchWrapper86_copies1783 a h).1
  have e_928_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_17
  simp only [← c57054, ← c57055, ← c57056] at e_928_17
  have hr := e_928_17
  linear_combination hr

theorem publicBatchWrapper86_f18221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 75) = a (.wire 57 15) * a (.virt 11192) := by
  have c57057 := (publicBatchWrapper86_copies1783 a h).2.1
  have c57058 := (publicBatchWrapper86_copies1783 a h).2.2.1
  have c57059 := (publicBatchWrapper86_copies1783 a h).2.2.2.1
  have e_928_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_18
  simp only [← c57057, ← c57058, ← c57059] at e_928_18
  have hr := e_928_18
  linear_combination hr

theorem publicBatchWrapper86_f18222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 79) = a (.wire 57 15) * a (.virt 11193) := by
  have c57060 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.1
  have c57061 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.1
  have c57062 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.1
  have e_928_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_19
  simp only [← c57060, ← c57061, ← c57062] at e_928_19
  have hr := e_928_19
  linear_combination hr

theorem publicBatchWrapper86_f18223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 3) = a (.wire 57 15) * a (.virt 11194) := by
  have c57063 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.1
  have c57064 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.1
  have c57065 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.1
  have e_929_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_0
  simp only [← c57063, ← c57064, ← c57065] at e_929_0
  have hr := e_929_0
  linear_combination hr

theorem publicBatchWrapper86_f18224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 7) = a (.wire 57 15) * a (.virt 11195) := by
  have c57066 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57067 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57068 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_1
  simp only [← c57066, ← c57067, ← c57068] at e_929_1
  have hr := e_929_1
  linear_combination hr

theorem publicBatchWrapper86_f18225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 11) = a (.wire 57 15) * a (.virt 11196) := by
  have c57069 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57070 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57071 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_2
  simp only [← c57069, ← c57070, ← c57071] at e_929_2
  have hr := e_929_2
  linear_combination hr

theorem publicBatchWrapper86_f18226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 15) = a (.wire 57 15) * a (.virt 11197) := by
  have c57072 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57073 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57074 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_3
  simp only [← c57072, ← c57073, ← c57074] at e_929_3
  have hr := e_929_3
  linear_combination hr

theorem publicBatchWrapper86_f18227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 19) = a (.wire 57 15) * a (.virt 11198) := by
  have c57075 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57076 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57077 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_4
  simp only [← c57075, ← c57076, ← c57077] at e_929_4
  have hr := e_929_4
  linear_combination hr

theorem publicBatchWrapper86_f18228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 23) = a (.wire 57 15) * a (.virt 11199) := by
  have c57078 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57079 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57080 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_5
  simp only [← c57078, ← c57079, ← c57080] at e_929_5
  have hr := e_929_5
  linear_combination hr

theorem publicBatchWrapper86_f18229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 27) = a (.wire 57 15) * a (.virt 11200) := by
  have c57081 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57082 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57083 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_6
  simp only [← c57081, ← c57082, ← c57083] at e_929_6
  have hr := e_929_6
  linear_combination hr

theorem publicBatchWrapper86_f18230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 31) = a (.wire 57 15) * a (.virt 11201) := by
  have c57084 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57085 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57086 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_7
  simp only [← c57084, ← c57085, ← c57086] at e_929_7
  have hr := e_929_7
  linear_combination hr

theorem publicBatchWrapper86_f18231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 35) = a (.wire 57 51) * a (.virt 11370) := by
  have c57087 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57088 := (publicBatchWrapper86_copies1784 a h).1
  have c57089 := (publicBatchWrapper86_copies1784 a h).2.1
  have e_929_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_8
  simp only [← c57087, ← c57088, ← c57089] at e_929_8
  have hr := e_929_8
  linear_combination hr

theorem publicBatchWrapper86_f18232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 39) = a (.wire 57 51) * a (.virt 11371) := by
  have c57090 := (publicBatchWrapper86_copies1784 a h).2.2.1
  have c57091 := (publicBatchWrapper86_copies1784 a h).2.2.2.1
  have c57092 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.1
  have e_929_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_9
  simp only [← c57090, ← c57091, ← c57092] at e_929_9
  have hr := e_929_9
  linear_combination hr

theorem publicBatchWrapper86_f18233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 43) = a (.wire 57 51) * a (.virt 11372) := by
  have c57093 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.1
  have c57094 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.1
  have c57095 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.1
  have e_929_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_10
  simp only [← c57093, ← c57094, ← c57095] at e_929_10
  have hr := e_929_10
  linear_combination hr

theorem publicBatchWrapper86_f18234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 47) = a (.wire 57 51) * a (.virt 11373) := by
  have c57096 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.1
  have c57097 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.1
  have c57098 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_929_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_11
  simp only [← c57096, ← c57097, ← c57098] at e_929_11
  have hr := e_929_11
  linear_combination hr

theorem publicBatchWrapper86_f18235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 51) = a (.wire 57 51) * a (.virt 11374) := by
  have c57099 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57100 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57101 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_12
  simp only [← c57099, ← c57100, ← c57101] at e_929_12
  have hr := e_929_12
  linear_combination hr

theorem publicBatchWrapper86_f18236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 55) = a (.wire 57 51) * a (.virt 11375) := by
  have c57102 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57103 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57104 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_13
  simp only [← c57102, ← c57103, ← c57104] at e_929_13
  have hr := e_929_13
  linear_combination hr

theorem publicBatchWrapper86_f18237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 59) = a (.wire 57 51) * a (.virt 11376) := by
  have c57105 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57106 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57107 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_14
  simp only [← c57105, ← c57106, ← c57107] at e_929_14
  have hr := e_929_14
  linear_combination hr

theorem publicBatchWrapper86_f18238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 63) = a (.wire 57 51) * a (.virt 11377) := by
  have c57108 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57109 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57110 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_15
  simp only [← c57108, ← c57109, ← c57110] at e_929_15
  have hr := e_929_15
  linear_combination hr

theorem publicBatchWrapper86_f18239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 67) = a (.wire 57 51) * a (.virt 11378) := by
  have c57111 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57112 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57113 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_16
  simp only [← c57111, ← c57112, ← c57113] at e_929_16
  have hr := e_929_16
  linear_combination hr

theorem publicBatchWrapper86_f18240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 71) = a (.wire 57 51) * a (.virt 11379) := by
  have c57114 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57115 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57116 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_17
  simp only [← c57114, ← c57115, ← c57116] at e_929_17
  have hr := e_929_17
  linear_combination hr

theorem publicBatchWrapper86_f18241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 75) = a (.wire 57 51) * a (.virt 11380) := by
  have c57117 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57118 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57119 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_929_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_18
  simp only [← c57117, ← c57118, ← c57119] at e_929_18
  have hr := e_929_18
  linear_combination hr

theorem publicBatchWrapper86_f18242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 79) = a (.wire 57 51) * a (.virt 11381) := by
  have c57120 := (publicBatchWrapper86_copies1785 a h).1
  have c57121 := (publicBatchWrapper86_copies1785 a h).2.1
  have c57122 := (publicBatchWrapper86_copies1785 a h).2.2.1
  have e_929_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_19
  simp only [← c57120, ← c57121, ← c57122] at e_929_19
  have hr := e_929_19
  linear_combination hr

theorem publicBatchWrapper86_f18243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 3) = a (.wire 57 51) * a (.virt 11382) := by
  have c57123 := (publicBatchWrapper86_copies1785 a h).2.2.2.1
  have c57124 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.1
  have c57125 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.1
  have e_930_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_0
  simp only [← c57123, ← c57124, ← c57125] at e_930_0
  have hr := e_930_0
  linear_combination hr

theorem publicBatchWrapper86_f18244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 7) = a (.wire 57 51) * a (.virt 11383) := by
  have c57126 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.1
  have c57127 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.1
  have c57128 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.1
  have e_930_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_1
  simp only [← c57126, ← c57127, ← c57128] at e_930_1
  have hr := e_930_1
  linear_combination hr

theorem publicBatchWrapper86_f18245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 11) = a (.wire 57 51) * a (.virt 11384) := by
  have c57129 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.1
  have c57130 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57131 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_2
  simp only [← c57129, ← c57130, ← c57131] at e_930_2
  have hr := e_930_2
  linear_combination hr

theorem publicBatchWrapper86_f18246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 15) = a (.wire 57 51) * a (.virt 11385) := by
  have c57132 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57133 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57134 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_3
  simp only [← c57132, ← c57133, ← c57134] at e_930_3
  have hr := e_930_3
  linear_combination hr

theorem publicBatchWrapper86_f18247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 19) = a (.wire 57 51) * a (.virt 11386) := by
  have c57135 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57136 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57137 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_4
  simp only [← c57135, ← c57136, ← c57137] at e_930_4
  have hr := e_930_4
  linear_combination hr

theorem publicBatchWrapper86_f18248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 23) = a (.wire 57 51) * a (.virt 11387) := by
  have c57138 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57139 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57140 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_5
  simp only [← c57138, ← c57139, ← c57140] at e_930_5
  have hr := e_930_5
  linear_combination hr

theorem publicBatchWrapper86_f18249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 27) = a (.wire 57 51) * a (.virt 11388) := by
  have c57141 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57142 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57143 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_6
  simp only [← c57141, ← c57142, ← c57143] at e_930_6
  have hr := e_930_6
  linear_combination hr

theorem publicBatchWrapper86_f18250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 31) = a (.wire 57 51) * a (.virt 11389) := by
  have c57144 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57145 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57146 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_7
  simp only [← c57144, ← c57145, ← c57146] at e_930_7
  have hr := e_930_7
  linear_combination hr

theorem publicBatchWrapper86_f18251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 35) = a (.wire 57 51) * a (.virt 11390) := by
  have c57147 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57148 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57149 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_8
  simp only [← c57147, ← c57148, ← c57149] at e_930_8
  have hr := e_930_8
  linear_combination hr

theorem publicBatchWrapper86_f18252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 39) = a (.wire 57 51) * a (.virt 11391) := by
  have c57150 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57151 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57152 := (publicBatchWrapper86_copies1786 a h).1
  have e_930_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_9
  simp only [← c57150, ← c57151, ← c57152] at e_930_9
  have hr := e_930_9
  linear_combination hr

theorem publicBatchWrapper86_f18253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 43) = a (.wire 57 51) * a (.virt 11392) := by
  have c57153 := (publicBatchWrapper86_copies1786 a h).2.1
  have c57154 := (publicBatchWrapper86_copies1786 a h).2.2.1
  have c57155 := (publicBatchWrapper86_copies1786 a h).2.2.2.1
  have e_930_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_10
  simp only [← c57153, ← c57154, ← c57155] at e_930_10
  have hr := e_930_10
  linear_combination hr

theorem publicBatchWrapper86_f18254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 47) = a (.wire 57 51) * a (.virt 11393) := by
  have c57156 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.1
  have c57157 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.1
  have c57158 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.1
  have e_930_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_11
  simp only [← c57156, ← c57157, ← c57158] at e_930_11
  have hr := e_930_11
  linear_combination hr

theorem publicBatchWrapper86_f18255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 51) = a (.wire 57 51) * a (.virt 11394) := by
  have c57159 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.1
  have c57160 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.1
  have c57161 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.1
  have e_930_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_12
  simp only [← c57159, ← c57160, ← c57161] at e_930_12
  have hr := e_930_12
  linear_combination hr

theorem publicBatchWrapper86_f18256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 55) = a (.wire 57 51) * a (.virt 11395) := by
  have c57162 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57163 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57164 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_13
  simp only [← c57162, ← c57163, ← c57164] at e_930_13
  have hr := e_930_13
  linear_combination hr

theorem publicBatchWrapper86_f18257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 59) = a (.wire 57 51) * a (.virt 11396) := by
  have c57165 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57166 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57167 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_14
  simp only [← c57165, ← c57166, ← c57167] at e_930_14
  have hr := e_930_14
  linear_combination hr

theorem publicBatchWrapper86_f18258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 63) = a (.wire 57 51) * a (.virt 11397) := by
  have c57168 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57169 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57170 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_15
  simp only [← c57168, ← c57169, ← c57170] at e_930_15
  have hr := e_930_15
  linear_combination hr

theorem publicBatchWrapper86_f18259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 67) = a (.wire 57 51) * a (.virt 11398) := by
  have c57171 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57172 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57173 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_16
  simp only [← c57171, ← c57172, ← c57173] at e_930_16
  have hr := e_930_16
  linear_combination hr

theorem publicBatchWrapper86_f18260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 71) = a (.wire 57 51) * a (.virt 11399) := by
  have c57174 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57175 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57176 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_17
  simp only [← c57174, ← c57175, ← c57176] at e_930_17
  have hr := e_930_17
  linear_combination hr

theorem publicBatchWrapper86_f18261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 75) = a (.wire 57 51) * a (.virt 11400) := by
  have c57177 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57178 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57179 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_18
  simp only [← c57177, ← c57178, ← c57179] at e_930_18
  have hr := e_930_18
  linear_combination hr

theorem publicBatchWrapper86_f18262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 79) = a (.wire 57 51) * a (.virt 11401) := by
  have c57180 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57181 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57182 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_19
  simp only [← c57180, ← c57181, ← c57182] at e_930_19
  have hr := e_930_19
  linear_combination hr

theorem publicBatchWrapper86_f18263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 3) = a (.wire 59 7) * a (.virt 11570) := by
  have c57183 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57184 := (publicBatchWrapper86_copies1787 a h).1
  have c57185 := (publicBatchWrapper86_copies1787 a h).2.1
  have e_931_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_0
  simp only [← c57183, ← c57184, ← c57185] at e_931_0
  have hr := e_931_0
  linear_combination hr

theorem publicBatchWrapper86_f18264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 7) = a (.wire 59 7) * a (.virt 11571) := by
  have c57186 := (publicBatchWrapper86_copies1787 a h).2.2.1
  have c57187 := (publicBatchWrapper86_copies1787 a h).2.2.2.1
  have c57188 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.1
  have e_931_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_1
  simp only [← c57186, ← c57187, ← c57188] at e_931_1
  have hr := e_931_1
  linear_combination hr

theorem publicBatchWrapper86_f18265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 11) = a (.wire 59 7) * a (.virt 11572) := by
  have c57189 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.1
  have c57190 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.1
  have c57191 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.1
  have e_931_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_2
  simp only [← c57189, ← c57190, ← c57191] at e_931_2
  have hr := e_931_2
  linear_combination hr

theorem publicBatchWrapper86_f18266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 15) = a (.wire 59 7) * a (.virt 11573) := by
  have c57192 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.1
  have c57193 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.1
  have c57194 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_931_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_3
  simp only [← c57192, ← c57193, ← c57194] at e_931_3
  have hr := e_931_3
  linear_combination hr

theorem publicBatchWrapper86_f18267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 19) = a (.wire 59 7) * a (.virt 11574) := by
  have c57195 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57196 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57197 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_4
  simp only [← c57195, ← c57196, ← c57197] at e_931_4
  have hr := e_931_4
  linear_combination hr

theorem publicBatchWrapper86_f18268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 23) = a (.wire 59 7) * a (.virt 11575) := by
  have c57198 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57199 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57200 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_5
  simp only [← c57198, ← c57199, ← c57200] at e_931_5
  have hr := e_931_5
  linear_combination hr

theorem publicBatchWrapper86_f18269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 27) = a (.wire 59 7) * a (.virt 11576) := by
  have c57201 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57202 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57203 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_6
  simp only [← c57201, ← c57202, ← c57203] at e_931_6
  have hr := e_931_6
  linear_combination hr

theorem publicBatchWrapper86_f18270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 31) = a (.wire 59 7) * a (.virt 11577) := by
  have c57204 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57205 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57206 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_7
  simp only [← c57204, ← c57205, ← c57206] at e_931_7
  have hr := e_931_7
  linear_combination hr

theorem publicBatchWrapper86_f18271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 35) = a (.wire 59 7) * a (.virt 11578) := by
  have c57207 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57208 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57209 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_8
  simp only [← c57207, ← c57208, ← c57209] at e_931_8
  have hr := e_931_8
  linear_combination hr

theorem publicBatchWrapper86_f18272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 39) = a (.wire 59 7) * a (.virt 11579) := by
  have c57210 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57211 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57212 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_9
  simp only [← c57210, ← c57211, ← c57212] at e_931_9
  have hr := e_931_9
  linear_combination hr

theorem publicBatchWrapper86_f18273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 43) = a (.wire 59 7) * a (.virt 11580) := by
  have c57213 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57214 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57215 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_931_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_10
  simp only [← c57213, ← c57214, ← c57215] at e_931_10
  have hr := e_931_10
  linear_combination hr

theorem publicBatchWrapper86_f18274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 47) = a (.wire 59 7) * a (.virt 11581) := by
  have c57216 := (publicBatchWrapper86_copies1788 a h).1
  have c57217 := (publicBatchWrapper86_copies1788 a h).2.1
  have c57218 := (publicBatchWrapper86_copies1788 a h).2.2.1
  have e_931_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_11
  simp only [← c57216, ← c57217, ← c57218] at e_931_11
  have hr := e_931_11
  linear_combination hr

theorem publicBatchWrapper86_f18275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 51) = a (.wire 59 7) * a (.virt 11582) := by
  have c57219 := (publicBatchWrapper86_copies1788 a h).2.2.2.1
  have c57220 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.1
  have c57221 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.1
  have e_931_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_12
  simp only [← c57219, ← c57220, ← c57221] at e_931_12
  have hr := e_931_12
  linear_combination hr

theorem publicBatchWrapper86_f18276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 55) = a (.wire 59 7) * a (.virt 11583) := by
  have c57222 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.1
  have c57223 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.1
  have c57224 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.1
  have e_931_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_13
  simp only [← c57222, ← c57223, ← c57224] at e_931_13
  have hr := e_931_13
  linear_combination hr

theorem publicBatchWrapper86_f18277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 59) = a (.wire 59 7) * a (.virt 11584) := by
  have c57225 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.1
  have c57226 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57227 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_14
  simp only [← c57225, ← c57226, ← c57227] at e_931_14
  have hr := e_931_14
  linear_combination hr

theorem publicBatchWrapper86_f18278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 63) = a (.wire 59 7) * a (.virt 11585) := by
  have c57228 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57229 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57230 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_15
  simp only [← c57228, ← c57229, ← c57230] at e_931_15
  have hr := e_931_15
  linear_combination hr

theorem publicBatchWrapper86_f18279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 67) = a (.wire 59 7) * a (.virt 11586) := by
  have c57231 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57232 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57233 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_16
  simp only [← c57231, ← c57232, ← c57233] at e_931_16
  have hr := e_931_16
  linear_combination hr

theorem publicBatchWrapper86_f18280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 71) = a (.wire 59 7) * a (.virt 11587) := by
  have c57234 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57235 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57236 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_17
  simp only [← c57234, ← c57235, ← c57236] at e_931_17
  have hr := e_931_17
  linear_combination hr

theorem publicBatchWrapper86_f18281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 75) = a (.wire 59 7) * a (.virt 11588) := by
  have c57237 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57238 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57239 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_18
  simp only [← c57237, ← c57238, ← c57239] at e_931_18
  have hr := e_931_18
  linear_combination hr

theorem publicBatchWrapper86_f18282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 79) = a (.wire 59 7) * a (.virt 11589) := by
  have c57240 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57241 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57242 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_19
  simp only [← c57240, ← c57241, ← c57242] at e_931_19
  have hr := e_931_19
  linear_combination hr

theorem publicBatchWrapper86_f18283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 3) = a (.wire 59 7) * a (.virt 11590) := by
  have c57243 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57244 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57245 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_0
  simp only [← c57243, ← c57244, ← c57245] at e_932_0
  have hr := e_932_0
  linear_combination hr

theorem publicBatchWrapper86_f18284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 7) = a (.wire 59 7) * a (.virt 11591) := by
  have c57246 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57247 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57248 := (publicBatchWrapper86_copies1789 a h).1
  have e_932_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_1
  simp only [← c57246, ← c57247, ← c57248] at e_932_1
  have hr := e_932_1
  linear_combination hr

theorem publicBatchWrapper86_f18285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 11) = a (.wire 59 7) * a (.virt 11592) := by
  have c57249 := (publicBatchWrapper86_copies1789 a h).2.1
  have c57250 := (publicBatchWrapper86_copies1789 a h).2.2.1
  have c57251 := (publicBatchWrapper86_copies1789 a h).2.2.2.1
  have e_932_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_2
  simp only [← c57249, ← c57250, ← c57251] at e_932_2
  have hr := e_932_2
  linear_combination hr

theorem publicBatchWrapper86_f18286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 15) = a (.wire 59 7) * a (.virt 11593) := by
  have c57252 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.1
  have c57253 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.1
  have c57254 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.1
  have e_932_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_3
  simp only [← c57252, ← c57253, ← c57254] at e_932_3
  have hr := e_932_3
  linear_combination hr

theorem publicBatchWrapper86_f18287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 19) = a (.wire 59 7) * a (.virt 11594) := by
  have c57255 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.1
  have c57256 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.1
  have c57257 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.1
  have e_932_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_4
  simp only [← c57255, ← c57256, ← c57257] at e_932_4
  have hr := e_932_4
  linear_combination hr

theorem publicBatchWrapper86_f18288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 23) = a (.wire 59 7) * a (.virt 11595) := by
  have c57258 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57259 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57260 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_5
  simp only [← c57258, ← c57259, ← c57260] at e_932_5
  have hr := e_932_5
  linear_combination hr

theorem publicBatchWrapper86_f18289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 27) = a (.wire 59 7) * a (.virt 11596) := by
  have c57261 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57262 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57263 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_6
  simp only [← c57261, ← c57262, ← c57263] at e_932_6
  have hr := e_932_6
  linear_combination hr

theorem publicBatchWrapper86_f18290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 31) = a (.wire 59 7) * a (.virt 11597) := by
  have c57264 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57265 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57266 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_7
  simp only [← c57264, ← c57265, ← c57266] at e_932_7
  have hr := e_932_7
  linear_combination hr

theorem publicBatchWrapper86_f18291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 35) = a (.wire 59 7) * a (.virt 11598) := by
  have c57267 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57268 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57269 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_8
  simp only [← c57267, ← c57268, ← c57269] at e_932_8
  have hr := e_932_8
  linear_combination hr

theorem publicBatchWrapper86_f18292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 39) = a (.wire 59 7) * a (.virt 11599) := by
  have c57270 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57271 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57272 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_9
  simp only [← c57270, ← c57271, ← c57272] at e_932_9
  have hr := e_932_9
  linear_combination hr

theorem publicBatchWrapper86_f18293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 43) = a (.wire 59 7) * a (.virt 11600) := by
  have c57273 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57274 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57275 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_10
  simp only [← c57273, ← c57274, ← c57275] at e_932_10
  have hr := e_932_10
  linear_combination hr

theorem publicBatchWrapper86_f18294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 47) = a (.wire 59 7) * a (.virt 11601) := by
  have c57276 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57277 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57278 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_11
  simp only [← c57276, ← c57277, ← c57278] at e_932_11
  have hr := e_932_11
  linear_combination hr

theorem publicBatchWrapper86_f18295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 51) = a (.wire 59 43) * a (.virt 11770) := by
  have c57279 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57280 := (publicBatchWrapper86_copies1790 a h).1
  have c57281 := (publicBatchWrapper86_copies1790 a h).2.1
  have e_932_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_12
  simp only [← c57279, ← c57280, ← c57281] at e_932_12
  have hr := e_932_12
  linear_combination hr

theorem publicBatchWrapper86_f18296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 55) = a (.wire 59 43) * a (.virt 11771) := by
  have c57282 := (publicBatchWrapper86_copies1790 a h).2.2.1
  have c57283 := (publicBatchWrapper86_copies1790 a h).2.2.2.1
  have c57284 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.1
  have e_932_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_13
  simp only [← c57282, ← c57283, ← c57284] at e_932_13
  have hr := e_932_13
  linear_combination hr

theorem publicBatchWrapper86_f18297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 59) = a (.wire 59 43) * a (.virt 11772) := by
  have c57285 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.1
  have c57286 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.1
  have c57287 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.1
  have e_932_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_14
  simp only [← c57285, ← c57286, ← c57287] at e_932_14
  have hr := e_932_14
  linear_combination hr

theorem publicBatchWrapper86_f18298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 63) = a (.wire 59 43) * a (.virt 11773) := by
  have c57288 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.1
  have c57289 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.1
  have c57290 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_932_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_15
  simp only [← c57288, ← c57289, ← c57290] at e_932_15
  have hr := e_932_15
  linear_combination hr

theorem publicBatchWrapper86_f18299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 67) = a (.wire 59 43) * a (.virt 11774) := by
  have c57291 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57292 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57293 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_16
  simp only [← c57291, ← c57292, ← c57293] at e_932_16
  have hr := e_932_16
  linear_combination hr

theorem publicBatchWrapper86_f18300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 71) = a (.wire 59 43) * a (.virt 11775) := by
  have c57294 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57295 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57296 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_17
  simp only [← c57294, ← c57295, ← c57296] at e_932_17
  have hr := e_932_17
  linear_combination hr

theorem publicBatchWrapper86_f18301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 75) = a (.wire 59 43) * a (.virt 11776) := by
  have c57297 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57298 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57299 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_18
  simp only [← c57297, ← c57298, ← c57299] at e_932_18
  have hr := e_932_18
  linear_combination hr

theorem publicBatchWrapper86_f18302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 79) = a (.wire 59 43) * a (.virt 11777) := by
  have c57300 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57301 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57302 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_19
  simp only [← c57300, ← c57301, ← c57302] at e_932_19
  have hr := e_932_19
  linear_combination hr

theorem publicBatchWrapper86_f18303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 3) = a (.wire 59 43) * a (.virt 11778) := by
  have c57303 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57304 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57305 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_0
  simp only [← c57303, ← c57304, ← c57305] at e_933_0
  have hr := e_933_0
  linear_combination hr

theorem publicBatchWrapper86_f18304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 7) = a (.wire 59 43) * a (.virt 11779) := by
  have c57306 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57307 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57308 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_1
  simp only [← c57306, ← c57307, ← c57308] at e_933_1
  have hr := e_933_1
  linear_combination hr

theorem publicBatchWrapper86_f18305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 11) = a (.wire 59 43) * a (.virt 11780) := by
  have c57309 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57310 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57311 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_933_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_2
  simp only [← c57309, ← c57310, ← c57311] at e_933_2
  have hr := e_933_2
  linear_combination hr

theorem publicBatchWrapper86_f18306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 15) = a (.wire 59 43) * a (.virt 11781) := by
  have c57312 := (publicBatchWrapper86_copies1791 a h).1
  have c57313 := (publicBatchWrapper86_copies1791 a h).2.1
  have c57314 := (publicBatchWrapper86_copies1791 a h).2.2.1
  have e_933_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_3
  simp only [← c57312, ← c57313, ← c57314] at e_933_3
  have hr := e_933_3
  linear_combination hr

theorem publicBatchWrapper86_f18307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 19) = a (.wire 59 43) * a (.virt 11782) := by
  have c57315 := (publicBatchWrapper86_copies1791 a h).2.2.2.1
  have c57316 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.1
  have c57317 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.1
  have e_933_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_4
  simp only [← c57315, ← c57316, ← c57317] at e_933_4
  have hr := e_933_4
  linear_combination hr

theorem publicBatchWrapper86_f18308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 23) = a (.wire 59 43) * a (.virt 11783) := by
  have c57318 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.1
  have c57319 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.1
  have c57320 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.1
  have e_933_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_5
  simp only [← c57318, ← c57319, ← c57320] at e_933_5
  have hr := e_933_5
  linear_combination hr

theorem publicBatchWrapper86_f18309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 27) = a (.wire 59 43) * a (.virt 11784) := by
  have c57321 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.1
  have c57322 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57323 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_6
  simp only [← c57321, ← c57322, ← c57323] at e_933_6
  have hr := e_933_6
  linear_combination hr

theorem publicBatchWrapper86_f18310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 31) = a (.wire 59 43) * a (.virt 11785) := by
  have c57324 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57325 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57326 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_7
  simp only [← c57324, ← c57325, ← c57326] at e_933_7
  have hr := e_933_7
  linear_combination hr

theorem publicBatchWrapper86_f18311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 35) = a (.wire 59 43) * a (.virt 11786) := by
  have c57327 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57328 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57329 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_8
  simp only [← c57327, ← c57328, ← c57329] at e_933_8
  have hr := e_933_8
  linear_combination hr

theorem publicBatchWrapper86_f18312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 39) = a (.wire 59 43) * a (.virt 11787) := by
  have c57330 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57331 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57332 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_9
  simp only [← c57330, ← c57331, ← c57332] at e_933_9
  have hr := e_933_9
  linear_combination hr

theorem publicBatchWrapper86_f18313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 43) = a (.wire 59 43) * a (.virt 11788) := by
  have c57333 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57334 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57335 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_10
  simp only [← c57333, ← c57334, ← c57335] at e_933_10
  have hr := e_933_10
  linear_combination hr

theorem publicBatchWrapper86_f18314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 47) = a (.wire 59 43) * a (.virt 11789) := by
  have c57336 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57337 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57338 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_11
  simp only [← c57336, ← c57337, ← c57338] at e_933_11
  have hr := e_933_11
  linear_combination hr

theorem publicBatchWrapper86_f18315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 51) = a (.wire 59 43) * a (.virt 11790) := by
  have c57339 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57340 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57341 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_12
  simp only [← c57339, ← c57340, ← c57341] at e_933_12
  have hr := e_933_12
  linear_combination hr

theorem publicBatchWrapper86_f18316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 55) = a (.wire 59 43) * a (.virt 11791) := by
  have c57342 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57343 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57344 := (publicBatchWrapper86_copies1792 a h).1
  have e_933_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_13
  simp only [← c57342, ← c57343, ← c57344] at e_933_13
  have hr := e_933_13
  linear_combination hr

theorem publicBatchWrapper86_f18317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 59) = a (.wire 59 43) * a (.virt 11792) := by
  have c57345 := (publicBatchWrapper86_copies1792 a h).2.1
  have c57346 := (publicBatchWrapper86_copies1792 a h).2.2.1
  have c57347 := (publicBatchWrapper86_copies1792 a h).2.2.2.1
  have e_933_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_14
  simp only [← c57345, ← c57346, ← c57347] at e_933_14
  have hr := e_933_14
  linear_combination hr

theorem publicBatchWrapper86_f18318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 63) = a (.wire 59 43) * a (.virt 11793) := by
  have c57348 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.1
  have c57349 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.1
  have c57350 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.1
  have e_933_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_15
  simp only [← c57348, ← c57349, ← c57350] at e_933_15
  have hr := e_933_15
  linear_combination hr

theorem publicBatchWrapper86_f18319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 67) = a (.wire 59 43) * a (.virt 11794) := by
  have c57351 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.1
  have c57352 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.1
  have c57353 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.1
  have e_933_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_16
  simp only [← c57351, ← c57352, ← c57353] at e_933_16
  have hr := e_933_16
  linear_combination hr

theorem publicBatchWrapper86_f18320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 71) = a (.wire 59 43) * a (.virt 11795) := by
  have c57354 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57355 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57356 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_17
  simp only [← c57354, ← c57355, ← c57356] at e_933_17
  have hr := e_933_17
  linear_combination hr

theorem publicBatchWrapper86_f18321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 75) = a (.wire 59 43) * a (.virt 11796) := by
  have c57357 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57358 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57359 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_18
  simp only [← c57357, ← c57358, ← c57359] at e_933_18
  have hr := e_933_18
  linear_combination hr

theorem publicBatchWrapper86_f18322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 79) = a (.wire 59 43) * a (.virt 11797) := by
  have c57360 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57361 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57362 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_19
  simp only [← c57360, ← c57361, ← c57362] at e_933_19
  have hr := e_933_19
  linear_combination hr

theorem publicBatchWrapper86_f18323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 3) = a (.wire 59 43) * a (.virt 11798) := by
  have c57363 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57364 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57365 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_0
  simp only [← c57363, ← c57364, ← c57365] at e_934_0
  have hr := e_934_0
  linear_combination hr

theorem publicBatchWrapper86_f18324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 7) = a (.wire 59 43) * a (.virt 11799) := by
  have c57366 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57367 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57368 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_1
  simp only [← c57366, ← c57367, ← c57368] at e_934_1
  have hr := e_934_1
  linear_combination hr

theorem publicBatchWrapper86_f18325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 11) = a (.wire 59 43) * a (.virt 11800) := by
  have c57369 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57370 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57371 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_2
  simp only [← c57369, ← c57370, ← c57371] at e_934_2
  have hr := e_934_2
  linear_combination hr

theorem publicBatchWrapper86_f18326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 15) = a (.wire 59 43) * a (.virt 11801) := by
  have c57372 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57373 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57374 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_3
  simp only [← c57372, ← c57373, ← c57374] at e_934_3
  have hr := e_934_3
  linear_combination hr

theorem publicBatchWrapper86_f18327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 19) = a (.wire 59 79) * a (.virt 11970) := by
  have c57375 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57376 := (publicBatchWrapper86_copies1793 a h).1
  have c57377 := (publicBatchWrapper86_copies1793 a h).2.1
  have e_934_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_4
  simp only [← c57375, ← c57376, ← c57377] at e_934_4
  have hr := e_934_4
  linear_combination hr

theorem publicBatchWrapper86_f18328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 23) = a (.wire 59 79) * a (.virt 11971) := by
  have c57378 := (publicBatchWrapper86_copies1793 a h).2.2.1
  have c57379 := (publicBatchWrapper86_copies1793 a h).2.2.2.1
  have c57380 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.1
  have e_934_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_5
  simp only [← c57378, ← c57379, ← c57380] at e_934_5
  have hr := e_934_5
  linear_combination hr

theorem publicBatchWrapper86_f18329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 27) = a (.wire 59 79) * a (.virt 11972) := by
  have c57381 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.1
  have c57382 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.1
  have c57383 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.1
  have e_934_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_6
  simp only [← c57381, ← c57382, ← c57383] at e_934_6
  have hr := e_934_6
  linear_combination hr

theorem publicBatchWrapper86_f18330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 31) = a (.wire 59 79) * a (.virt 11973) := by
  have c57384 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.1
  have c57385 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.1
  have c57386 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_934_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_7
  simp only [← c57384, ← c57385, ← c57386] at e_934_7
  have hr := e_934_7
  linear_combination hr

theorem publicBatchWrapper86_f18331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 35) = a (.wire 59 79) * a (.virt 11974) := by
  have c57387 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57388 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57389 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_8
  simp only [← c57387, ← c57388, ← c57389] at e_934_8
  have hr := e_934_8
  linear_combination hr

theorem publicBatchWrapper86_f18332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 39) = a (.wire 59 79) * a (.virt 11975) := by
  have c57390 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57391 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57392 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_9
  simp only [← c57390, ← c57391, ← c57392] at e_934_9
  have hr := e_934_9
  linear_combination hr

theorem publicBatchWrapper86_f18333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 43) = a (.wire 59 79) * a (.virt 11976) := by
  have c57393 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57394 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57395 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_10
  simp only [← c57393, ← c57394, ← c57395] at e_934_10
  have hr := e_934_10
  linear_combination hr

theorem publicBatchWrapper86_f18334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 47) = a (.wire 59 79) * a (.virt 11977) := by
  have c57396 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57397 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57398 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_11
  simp only [← c57396, ← c57397, ← c57398] at e_934_11
  have hr := e_934_11
  linear_combination hr

theorem publicBatchWrapper86_f18335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 51) = a (.wire 59 79) * a (.virt 11978) := by
  have c57399 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57400 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57401 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_12
  simp only [← c57399, ← c57400, ← c57401] at e_934_12
  have hr := e_934_12
  linear_combination hr

theorem publicBatchWrapper86_f18336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 55) = a (.wire 59 79) * a (.virt 11979) := by
  have c57402 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57403 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57404 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_13
  simp only [← c57402, ← c57403, ← c57404] at e_934_13
  have hr := e_934_13
  linear_combination hr

theorem publicBatchWrapper86_f18337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 59) = a (.wire 59 79) * a (.virt 11980) := by
  have c57405 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57406 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57407 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_934_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_14
  simp only [← c57405, ← c57406, ← c57407] at e_934_14
  have hr := e_934_14
  linear_combination hr

theorem publicBatchWrapper86_f18338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 63) = a (.wire 59 79) * a (.virt 11981) := by
  have c57408 := (publicBatchWrapper86_copies1794 a h).1
  have c57409 := (publicBatchWrapper86_copies1794 a h).2.1
  have c57410 := (publicBatchWrapper86_copies1794 a h).2.2.1
  have e_934_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_15
  simp only [← c57408, ← c57409, ← c57410] at e_934_15
  have hr := e_934_15
  linear_combination hr

theorem publicBatchWrapper86_f18339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 67) = a (.wire 59 79) * a (.virt 11982) := by
  have c57411 := (publicBatchWrapper86_copies1794 a h).2.2.2.1
  have c57412 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.1
  have c57413 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.1
  have e_934_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_16
  simp only [← c57411, ← c57412, ← c57413] at e_934_16
  have hr := e_934_16
  linear_combination hr

theorem publicBatchWrapper86_f18340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 71) = a (.wire 59 79) * a (.virt 11983) := by
  have c57414 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.1
  have c57415 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.1
  have c57416 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.1
  have e_934_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_17
  simp only [← c57414, ← c57415, ← c57416] at e_934_17
  have hr := e_934_17
  linear_combination hr

theorem publicBatchWrapper86_f18341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 75) = a (.wire 59 79) * a (.virt 11984) := by
  have c57417 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.1
  have c57418 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57419 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_18
  simp only [← c57417, ← c57418, ← c57419] at e_934_18
  have hr := e_934_18
  linear_combination hr

theorem publicBatchWrapper86_f18342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 79) = a (.wire 59 79) * a (.virt 11985) := by
  have c57420 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57421 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57422 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_19
  simp only [← c57420, ← c57421, ← c57422] at e_934_19
  have hr := e_934_19
  linear_combination hr

theorem publicBatchWrapper86_f18343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 3) = a (.wire 59 79) * a (.virt 11986) := by
  have c57423 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57424 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57425 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_0
  simp only [← c57423, ← c57424, ← c57425] at e_935_0
  have hr := e_935_0
  linear_combination hr

theorem publicBatchWrapper86_f18344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 7) = a (.wire 59 79) * a (.virt 11987) := by
  have c57426 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57427 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57428 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_1
  simp only [← c57426, ← c57427, ← c57428] at e_935_1
  have hr := e_935_1
  linear_combination hr

theorem publicBatchWrapper86_f18345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 11) = a (.wire 59 79) * a (.virt 11988) := by
  have c57429 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57430 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57431 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_2
  simp only [← c57429, ← c57430, ← c57431] at e_935_2
  have hr := e_935_2
  linear_combination hr

theorem publicBatchWrapper86_f18346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 15) = a (.wire 59 79) * a (.virt 11989) := by
  have c57432 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57433 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57434 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_3
  simp only [← c57432, ← c57433, ← c57434] at e_935_3
  have hr := e_935_3
  linear_combination hr

theorem publicBatchWrapper86_f18347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 19) = a (.wire 59 79) * a (.virt 11990) := by
  have c57435 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57436 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57437 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_4
  simp only [← c57435, ← c57436, ← c57437] at e_935_4
  have hr := e_935_4
  linear_combination hr

theorem publicBatchWrapper86_f18348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 23) = a (.wire 59 79) * a (.virt 11991) := by
  have c57438 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57439 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57440 := (publicBatchWrapper86_copies1795 a h).1
  have e_935_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_5
  simp only [← c57438, ← c57439, ← c57440] at e_935_5
  have hr := e_935_5
  linear_combination hr

theorem publicBatchWrapper86_f18349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 27) = a (.wire 59 79) * a (.virt 11992) := by
  have c57441 := (publicBatchWrapper86_copies1795 a h).2.1
  have c57442 := (publicBatchWrapper86_copies1795 a h).2.2.1
  have c57443 := (publicBatchWrapper86_copies1795 a h).2.2.2.1
  have e_935_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_6
  simp only [← c57441, ← c57442, ← c57443] at e_935_6
  have hr := e_935_6
  linear_combination hr

theorem publicBatchWrapper86_f18350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 31) = a (.wire 59 79) * a (.virt 11993) := by
  have c57444 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.1
  have c57445 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.1
  have c57446 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.1
  have e_935_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_7
  simp only [← c57444, ← c57445, ← c57446] at e_935_7
  have hr := e_935_7
  linear_combination hr

theorem publicBatchWrapper86_f18351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 35) = a (.wire 59 79) * a (.virt 11994) := by
  have c57447 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.1
  have c57448 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.1
  have c57449 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.1
  have e_935_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_8
  simp only [← c57447, ← c57448, ← c57449] at e_935_8
  have hr := e_935_8
  linear_combination hr

theorem publicBatchWrapper86_f18352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 39) = a (.wire 59 79) * a (.virt 11995) := by
  have c57450 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57451 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57452 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_9
  simp only [← c57450, ← c57451, ← c57452] at e_935_9
  have hr := e_935_9
  linear_combination hr

theorem publicBatchWrapper86_f18353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 43) = a (.wire 59 79) * a (.virt 11996) := by
  have c57453 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57454 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57455 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_10
  simp only [← c57453, ← c57454, ← c57455] at e_935_10
  have hr := e_935_10
  linear_combination hr

theorem publicBatchWrapper86_f18354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 47) = a (.wire 59 79) * a (.virt 11997) := by
  have c57456 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57457 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57458 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_11
  simp only [← c57456, ← c57457, ← c57458] at e_935_11
  have hr := e_935_11
  linear_combination hr

theorem publicBatchWrapper86_f18355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 51) = a (.wire 59 79) * a (.virt 11998) := by
  have c57459 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57460 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57461 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_12
  simp only [← c57459, ← c57460, ← c57461] at e_935_12
  have hr := e_935_12
  linear_combination hr

theorem publicBatchWrapper86_f18356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 55) = a (.wire 59 79) * a (.virt 11999) := by
  have c57462 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57463 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57464 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_13
  simp only [← c57462, ← c57463, ← c57464] at e_935_13
  have hr := e_935_13
  linear_combination hr

theorem publicBatchWrapper86_f18357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 59) = a (.wire 59 79) * a (.virt 12000) := by
  have c57465 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57466 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57467 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_14
  simp only [← c57465, ← c57466, ← c57467] at e_935_14
  have hr := e_935_14
  linear_combination hr

theorem publicBatchWrapper86_f18358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 63) = a (.wire 59 79) * a (.virt 12001) := by
  have c57468 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57469 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57470 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_15
  simp only [← c57468, ← c57469, ← c57470] at e_935_15
  have hr := e_935_15
  linear_combination hr

theorem publicBatchWrapper86_f18359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 67) = a (.wire 61 35) * a (.virt 12170) := by
  have c57471 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57472 := (publicBatchWrapper86_copies1796 a h).1
  have c57473 := (publicBatchWrapper86_copies1796 a h).2.1
  have e_935_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_16
  simp only [← c57471, ← c57472, ← c57473] at e_935_16
  have hr := e_935_16
  linear_combination hr

theorem publicBatchWrapper86_f18360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 71) = a (.wire 61 35) * a (.virt 12171) := by
  have c57474 := (publicBatchWrapper86_copies1796 a h).2.2.1
  have c57475 := (publicBatchWrapper86_copies1796 a h).2.2.2.1
  have c57476 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.1
  have e_935_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_17
  simp only [← c57474, ← c57475, ← c57476] at e_935_17
  have hr := e_935_17
  linear_combination hr

theorem publicBatchWrapper86_f18361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 75) = a (.wire 61 35) * a (.virt 12172) := by
  have c57477 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.1
  have c57478 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.1
  have c57479 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.1
  have e_935_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_18
  simp only [← c57477, ← c57478, ← c57479] at e_935_18
  have hr := e_935_18
  linear_combination hr

theorem publicBatchWrapper86_f18362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 79) = a (.wire 61 35) * a (.virt 12173) := by
  have c57480 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.1
  have c57481 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.1
  have c57482 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_935_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_19
  simp only [← c57480, ← c57481, ← c57482] at e_935_19
  have hr := e_935_19
  linear_combination hr

theorem publicBatchWrapper86_f18363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 3) = a (.wire 61 35) * a (.virt 12174) := by
  have c57483 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57484 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57485 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_0
  simp only [← c57483, ← c57484, ← c57485] at e_936_0
  have hr := e_936_0
  linear_combination hr

theorem publicBatchWrapper86_f18364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 7) = a (.wire 61 35) * a (.virt 12175) := by
  have c57486 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57487 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57488 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_1
  simp only [← c57486, ← c57487, ← c57488] at e_936_1
  have hr := e_936_1
  linear_combination hr

theorem publicBatchWrapper86_f18365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 11) = a (.wire 61 35) * a (.virt 12176) := by
  have c57489 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57490 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57491 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_2
  simp only [← c57489, ← c57490, ← c57491] at e_936_2
  have hr := e_936_2
  linear_combination hr

theorem publicBatchWrapper86_f18366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 15) = a (.wire 61 35) * a (.virt 12177) := by
  have c57492 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57493 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57494 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_3
  simp only [← c57492, ← c57493, ← c57494] at e_936_3
  have hr := e_936_3
  linear_combination hr

theorem publicBatchWrapper86_f18367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 19) = a (.wire 61 35) * a (.virt 12178) := by
  have c57495 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57496 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57497 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_4
  simp only [← c57495, ← c57496, ← c57497] at e_936_4
  have hr := e_936_4
  linear_combination hr

theorem publicBatchWrapper86_f18368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 23) = a (.wire 61 35) * a (.virt 12179) := by
  have c57498 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57499 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57500 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_5
  simp only [← c57498, ← c57499, ← c57500] at e_936_5
  have hr := e_936_5
  linear_combination hr

theorem publicBatchWrapper86_f18369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 27) = a (.wire 61 35) * a (.virt 12180) := by
  have c57501 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57502 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57503 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_936_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_6
  simp only [← c57501, ← c57502, ← c57503] at e_936_6
  have hr := e_936_6
  linear_combination hr

theorem publicBatchWrapper86_f18370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 31) = a (.wire 61 35) * a (.virt 12181) := by
  have c57504 := (publicBatchWrapper86_copies1797 a h).1
  have c57505 := (publicBatchWrapper86_copies1797 a h).2.1
  have c57506 := (publicBatchWrapper86_copies1797 a h).2.2.1
  have e_936_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_7
  simp only [← c57504, ← c57505, ← c57506] at e_936_7
  have hr := e_936_7
  linear_combination hr

theorem publicBatchWrapper86_f18371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 35) = a (.wire 61 35) * a (.virt 12182) := by
  have c57507 := (publicBatchWrapper86_copies1797 a h).2.2.2.1
  have c57508 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.1
  have c57509 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.1
  have e_936_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_8
  simp only [← c57507, ← c57508, ← c57509] at e_936_8
  have hr := e_936_8
  linear_combination hr

theorem publicBatchWrapper86_f18372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 39) = a (.wire 61 35) * a (.virt 12183) := by
  have c57510 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.1
  have c57511 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.1
  have c57512 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.1
  have e_936_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_9
  simp only [← c57510, ← c57511, ← c57512] at e_936_9
  have hr := e_936_9
  linear_combination hr

theorem publicBatchWrapper86_f18373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 43) = a (.wire 61 35) * a (.virt 12184) := by
  have c57513 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.1
  have c57514 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57515 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_10
  simp only [← c57513, ← c57514, ← c57515] at e_936_10
  have hr := e_936_10
  linear_combination hr

theorem publicBatchWrapper86_f18374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 47) = a (.wire 61 35) * a (.virt 12185) := by
  have c57516 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57517 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57518 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_11
  simp only [← c57516, ← c57517, ← c57518] at e_936_11
  have hr := e_936_11
  linear_combination hr

theorem publicBatchWrapper86_f18375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 51) = a (.wire 61 35) * a (.virt 12186) := by
  have c57519 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57520 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57521 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_12
  simp only [← c57519, ← c57520, ← c57521] at e_936_12
  have hr := e_936_12
  linear_combination hr

theorem publicBatchWrapper86_f18376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 55) = a (.wire 61 35) * a (.virt 12187) := by
  have c57522 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57523 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57524 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_13
  simp only [← c57522, ← c57523, ← c57524] at e_936_13
  have hr := e_936_13
  linear_combination hr

theorem publicBatchWrapper86_f18377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 59) = a (.wire 61 35) * a (.virt 12188) := by
  have c57525 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57526 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57527 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_14
  simp only [← c57525, ← c57526, ← c57527] at e_936_14
  have hr := e_936_14
  linear_combination hr

theorem publicBatchWrapper86_f18378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 63) = a (.wire 61 35) * a (.virt 12189) := by
  have c57528 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57529 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57530 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_15
  simp only [← c57528, ← c57529, ← c57530] at e_936_15
  have hr := e_936_15
  linear_combination hr

theorem publicBatchWrapper86_f18379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 67) = a (.wire 61 35) * a (.virt 12190) := by
  have c57531 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57532 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57533 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_16
  simp only [← c57531, ← c57532, ← c57533] at e_936_16
  have hr := e_936_16
  linear_combination hr

theorem publicBatchWrapper86_f18380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 71) = a (.wire 61 35) * a (.virt 12191) := by
  have c57534 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57535 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57536 := (publicBatchWrapper86_copies1798 a h).1
  have e_936_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_17
  simp only [← c57534, ← c57535, ← c57536] at e_936_17
  have hr := e_936_17
  linear_combination hr

theorem publicBatchWrapper86_f18381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 75) = a (.wire 61 35) * a (.virt 12192) := by
  have c57537 := (publicBatchWrapper86_copies1798 a h).2.1
  have c57538 := (publicBatchWrapper86_copies1798 a h).2.2.1
  have c57539 := (publicBatchWrapper86_copies1798 a h).2.2.2.1
  have e_936_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_18
  simp only [← c57537, ← c57538, ← c57539] at e_936_18
  have hr := e_936_18
  linear_combination hr

theorem publicBatchWrapper86_f18382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 79) = a (.wire 61 35) * a (.virt 12193) := by
  have c57540 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.1
  have c57541 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.1
  have c57542 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.1
  have e_936_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_19
  simp only [← c57540, ← c57541, ← c57542] at e_936_19
  have hr := e_936_19
  linear_combination hr

theorem publicBatchWrapper86_f18383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 3) = a (.wire 61 35) * a (.virt 12194) := by
  have c57543 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.1
  have c57544 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.1
  have c57545 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.1
  have e_937_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_0
  simp only [← c57543, ← c57544, ← c57545] at e_937_0
  have hr := e_937_0
  linear_combination hr

theorem publicBatchWrapper86_f18384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 7) = a (.wire 61 35) * a (.virt 12195) := by
  have c57546 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57547 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57548 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_1
  simp only [← c57546, ← c57547, ← c57548] at e_937_1
  have hr := e_937_1
  linear_combination hr

theorem publicBatchWrapper86_f18385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 11) = a (.wire 61 35) * a (.virt 12196) := by
  have c57549 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57550 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57551 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_2
  simp only [← c57549, ← c57550, ← c57551] at e_937_2
  have hr := e_937_2
  linear_combination hr

theorem publicBatchWrapper86_f18386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 15) = a (.wire 61 35) * a (.virt 12197) := by
  have c57552 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57553 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57554 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_3
  simp only [← c57552, ← c57553, ← c57554] at e_937_3
  have hr := e_937_3
  linear_combination hr

theorem publicBatchWrapper86_f18387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 19) = a (.wire 61 35) * a (.virt 12198) := by
  have c57555 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57556 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57557 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_4
  simp only [← c57555, ← c57556, ← c57557] at e_937_4
  have hr := e_937_4
  linear_combination hr

theorem publicBatchWrapper86_f18388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 23) = a (.wire 61 35) * a (.virt 12199) := by
  have c57558 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57559 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57560 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_5
  simp only [← c57558, ← c57559, ← c57560] at e_937_5
  have hr := e_937_5
  linear_combination hr

theorem publicBatchWrapper86_f18389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 27) = a (.wire 61 35) * a (.virt 12200) := by
  have c57561 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57562 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57563 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_6
  simp only [← c57561, ← c57562, ← c57563] at e_937_6
  have hr := e_937_6
  linear_combination hr

theorem publicBatchWrapper86_f18390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 31) = a (.wire 61 35) * a (.virt 12201) := by
  have c57564 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57565 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57566 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_7
  simp only [← c57564, ← c57565, ← c57566] at e_937_7
  have hr := e_937_7
  linear_combination hr

theorem publicBatchWrapper86_f18391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 35) = a (.wire 61 71) * a (.virt 12370) := by
  have c57567 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57568 := (publicBatchWrapper86_copies1799 a h).1
  have c57569 := (publicBatchWrapper86_copies1799 a h).2.1
  have e_937_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_8
  simp only [← c57567, ← c57568, ← c57569] at e_937_8
  have hr := e_937_8
  linear_combination hr

theorem publicBatchWrapper86_f18392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 39) = a (.wire 61 71) * a (.virt 12371) := by
  have c57570 := (publicBatchWrapper86_copies1799 a h).2.2.1
  have c57571 := (publicBatchWrapper86_copies1799 a h).2.2.2.1
  have c57572 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.1
  have e_937_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_9
  simp only [← c57570, ← c57571, ← c57572] at e_937_9
  have hr := e_937_9
  linear_combination hr

theorem publicBatchWrapper86_f18393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 43) = a (.wire 61 71) * a (.virt 12372) := by
  have c57573 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.1
  have c57574 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.1
  have c57575 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.1
  have e_937_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_10
  simp only [← c57573, ← c57574, ← c57575] at e_937_10
  have hr := e_937_10
  linear_combination hr

theorem publicBatchWrapper86_f18394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 47) = a (.wire 61 71) * a (.virt 12373) := by
  have c57576 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.1
  have c57577 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.1
  have c57578 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_937_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_11
  simp only [← c57576, ← c57577, ← c57578] at e_937_11
  have hr := e_937_11
  linear_combination hr

theorem publicBatchWrapper86_f18395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 51) = a (.wire 61 71) * a (.virt 12374) := by
  have c57579 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57580 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57581 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_12
  simp only [← c57579, ← c57580, ← c57581] at e_937_12
  have hr := e_937_12
  linear_combination hr

theorem publicBatchWrapper86_f18396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 55) = a (.wire 61 71) * a (.virt 12375) := by
  have c57582 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57583 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57584 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_13
  simp only [← c57582, ← c57583, ← c57584] at e_937_13
  have hr := e_937_13
  linear_combination hr

theorem publicBatchWrapper86_f18397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 59) = a (.wire 61 71) * a (.virt 12376) := by
  have c57585 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57586 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57587 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_14
  simp only [← c57585, ← c57586, ← c57587] at e_937_14
  have hr := e_937_14
  linear_combination hr

theorem publicBatchWrapper86_f18398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 63) = a (.wire 61 71) * a (.virt 12377) := by
  have c57588 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57589 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57590 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_15
  simp only [← c57588, ← c57589, ← c57590] at e_937_15
  have hr := e_937_15
  linear_combination hr

theorem publicBatchWrapper86_f18399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 67) = a (.wire 61 71) * a (.virt 12378) := by
  have c57591 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57592 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57593 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_16
  simp only [← c57591, ← c57592, ← c57593] at e_937_16
  have hr := e_937_16
  linear_combination hr

theorem publicBatchWrapper86_f18400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 71) = a (.wire 61 71) * a (.virt 12379) := by
  have c57594 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57595 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57596 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_17
  simp only [← c57594, ← c57595, ← c57596] at e_937_17
  have hr := e_937_17
  linear_combination hr

theorem publicBatchWrapper86_f18401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 75) = a (.wire 61 71) * a (.virt 12380) := by
  have c57597 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57598 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57599 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_937_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_18
  simp only [← c57597, ← c57598, ← c57599] at e_937_18
  have hr := e_937_18
  linear_combination hr

theorem publicBatchWrapper86_f18402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 79) = a (.wire 61 71) * a (.virt 12381) := by
  have c57600 := (publicBatchWrapper86_copies1800 a h).1
  have c57601 := (publicBatchWrapper86_copies1800 a h).2.1
  have c57602 := (publicBatchWrapper86_copies1800 a h).2.2.1
  have e_937_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_19
  simp only [← c57600, ← c57601, ← c57602] at e_937_19
  have hr := e_937_19
  linear_combination hr

theorem publicBatchWrapper86_f18403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 3) = a (.wire 61 71) * a (.virt 12382) := by
  have c57603 := (publicBatchWrapper86_copies1800 a h).2.2.2.1
  have c57604 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.1
  have c57605 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.1
  have e_938_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_0
  simp only [← c57603, ← c57604, ← c57605] at e_938_0
  have hr := e_938_0
  linear_combination hr

theorem publicBatchWrapper86_f18404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 7) = a (.wire 61 71) * a (.virt 12383) := by
  have c57606 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.1
  have c57607 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.1
  have c57608 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.1
  have e_938_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_1
  simp only [← c57606, ← c57607, ← c57608] at e_938_1
  have hr := e_938_1
  linear_combination hr

theorem publicBatchWrapper86_f18405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 11) = a (.wire 61 71) * a (.virt 12384) := by
  have c57609 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.1
  have c57610 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57611 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_2
  simp only [← c57609, ← c57610, ← c57611] at e_938_2
  have hr := e_938_2
  linear_combination hr

theorem publicBatchWrapper86_f18406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 15) = a (.wire 61 71) * a (.virt 12385) := by
  have c57612 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57613 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57614 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_3
  simp only [← c57612, ← c57613, ← c57614] at e_938_3
  have hr := e_938_3
  linear_combination hr

theorem publicBatchWrapper86_f18407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 19) = a (.wire 61 71) * a (.virt 12386) := by
  have c57615 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57616 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57617 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_4
  simp only [← c57615, ← c57616, ← c57617] at e_938_4
  have hr := e_938_4
  linear_combination hr

theorem publicBatchWrapper86_f18408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 23) = a (.wire 61 71) * a (.virt 12387) := by
  have c57618 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57619 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57620 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_5
  simp only [← c57618, ← c57619, ← c57620] at e_938_5
  have hr := e_938_5
  linear_combination hr

theorem publicBatchWrapper86_f18409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 27) = a (.wire 61 71) * a (.virt 12388) := by
  have c57621 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57622 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57623 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_6
  simp only [← c57621, ← c57622, ← c57623] at e_938_6
  have hr := e_938_6
  linear_combination hr

theorem publicBatchWrapper86_f18410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 31) = a (.wire 61 71) * a (.virt 12389) := by
  have c57624 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57625 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57626 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_7
  simp only [← c57624, ← c57625, ← c57626] at e_938_7
  have hr := e_938_7
  linear_combination hr

theorem publicBatchWrapper86_f18411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 35) = a (.wire 61 71) * a (.virt 12390) := by
  have c57627 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57628 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57629 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_8
  simp only [← c57627, ← c57628, ← c57629] at e_938_8
  have hr := e_938_8
  linear_combination hr

theorem publicBatchWrapper86_f18412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 39) = a (.wire 61 71) * a (.virt 12391) := by
  have c57630 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57631 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57632 := (publicBatchWrapper86_copies1801 a h).1
  have e_938_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_9
  simp only [← c57630, ← c57631, ← c57632] at e_938_9
  have hr := e_938_9
  linear_combination hr

theorem publicBatchWrapper86_f18413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 43) = a (.wire 61 71) * a (.virt 12392) := by
  have c57633 := (publicBatchWrapper86_copies1801 a h).2.1
  have c57634 := (publicBatchWrapper86_copies1801 a h).2.2.1
  have c57635 := (publicBatchWrapper86_copies1801 a h).2.2.2.1
  have e_938_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_10
  simp only [← c57633, ← c57634, ← c57635] at e_938_10
  have hr := e_938_10
  linear_combination hr

theorem publicBatchWrapper86_f18414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 47) = a (.wire 61 71) * a (.virt 12393) := by
  have c57636 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.1
  have c57637 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.1
  have c57638 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.1
  have e_938_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_11
  simp only [← c57636, ← c57637, ← c57638] at e_938_11
  have hr := e_938_11
  linear_combination hr

theorem publicBatchWrapper86_f18415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 51) = a (.wire 61 71) * a (.virt 12394) := by
  have c57639 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.1
  have c57640 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.1
  have c57641 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.1
  have e_938_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_12
  simp only [← c57639, ← c57640, ← c57641] at e_938_12
  have hr := e_938_12
  linear_combination hr

theorem publicBatchWrapper86_f18416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 55) = a (.wire 61 71) * a (.virt 12395) := by
  have c57642 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57643 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57644 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_13
  simp only [← c57642, ← c57643, ← c57644] at e_938_13
  have hr := e_938_13
  linear_combination hr

theorem publicBatchWrapper86_f18417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 59) = a (.wire 61 71) * a (.virt 12396) := by
  have c57645 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57646 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57647 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_14
  simp only [← c57645, ← c57646, ← c57647] at e_938_14
  have hr := e_938_14
  linear_combination hr

theorem publicBatchWrapper86_f18418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 63) = a (.wire 61 71) * a (.virt 12397) := by
  have c57648 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57649 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57650 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_15
  simp only [← c57648, ← c57649, ← c57650] at e_938_15
  have hr := e_938_15
  linear_combination hr

theorem publicBatchWrapper86_f18419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 67) = a (.wire 61 71) * a (.virt 12398) := by
  have c57651 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57652 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57653 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_16
  simp only [← c57651, ← c57652, ← c57653] at e_938_16
  have hr := e_938_16
  linear_combination hr

theorem publicBatchWrapper86_f18420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 71) = a (.wire 61 71) * a (.virt 12399) := by
  have c57654 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57655 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57656 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_17
  simp only [← c57654, ← c57655, ← c57656] at e_938_17
  have hr := e_938_17
  linear_combination hr

theorem publicBatchWrapper86_f18421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 75) = a (.wire 61 71) * a (.virt 12400) := by
  have c57657 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57658 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57659 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_18
  simp only [← c57657, ← c57658, ← c57659] at e_938_18
  have hr := e_938_18
  linear_combination hr

theorem publicBatchWrapper86_f18422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 79) = a (.wire 61 71) * a (.virt 12401) := by
  have c57660 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57661 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57662 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_19
  simp only [← c57660, ← c57661, ← c57662] at e_938_19
  have hr := e_938_19
  linear_combination hr

theorem publicBatchWrapper86_f18423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 3) = a (.wire 63 27) * a (.virt 12570) := by
  have c57663 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57664 := (publicBatchWrapper86_copies1802 a h).1
  have c57665 := (publicBatchWrapper86_copies1802 a h).2.1
  have e_939_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_0
  simp only [← c57663, ← c57664, ← c57665] at e_939_0
  have hr := e_939_0
  linear_combination hr

theorem publicBatchWrapper86_f18424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 7) = a (.wire 63 27) * a (.virt 12571) := by
  have c57666 := (publicBatchWrapper86_copies1802 a h).2.2.1
  have c57667 := (publicBatchWrapper86_copies1802 a h).2.2.2.1
  have c57668 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.1
  have e_939_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_1
  simp only [← c57666, ← c57667, ← c57668] at e_939_1
  have hr := e_939_1
  linear_combination hr

theorem publicBatchWrapper86_f18425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 11) = a (.wire 63 27) * a (.virt 12572) := by
  have c57669 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.1
  have c57670 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.1
  have c57671 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.1
  have e_939_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_2
  simp only [← c57669, ← c57670, ← c57671] at e_939_2
  have hr := e_939_2
  linear_combination hr

theorem publicBatchWrapper86_f18426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 15) = a (.wire 63 27) * a (.virt 12573) := by
  have c57672 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.1
  have c57673 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.1
  have c57674 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_939_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_3
  simp only [← c57672, ← c57673, ← c57674] at e_939_3
  have hr := e_939_3
  linear_combination hr

theorem publicBatchWrapper86_f18427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 19) = a (.wire 63 27) * a (.virt 12574) := by
  have c57675 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57676 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57677 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_4
  simp only [← c57675, ← c57676, ← c57677] at e_939_4
  have hr := e_939_4
  linear_combination hr

theorem publicBatchWrapper86_f18428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 23) = a (.wire 63 27) * a (.virt 12575) := by
  have c57678 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57679 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57680 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_5
  simp only [← c57678, ← c57679, ← c57680] at e_939_5
  have hr := e_939_5
  linear_combination hr

theorem publicBatchWrapper86_f18429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 27) = a (.wire 63 27) * a (.virt 12576) := by
  have c57681 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57682 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57683 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_6
  simp only [← c57681, ← c57682, ← c57683] at e_939_6
  have hr := e_939_6
  linear_combination hr

theorem publicBatchWrapper86_f18430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 31) = a (.wire 63 27) * a (.virt 12577) := by
  have c57684 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57685 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57686 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_7
  simp only [← c57684, ← c57685, ← c57686] at e_939_7
  have hr := e_939_7
  linear_combination hr

theorem publicBatchWrapper86_f18431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 35) = a (.wire 63 27) * a (.virt 12578) := by
  have c57687 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57688 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57689 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_8
  simp only [← c57687, ← c57688, ← c57689] at e_939_8
  have hr := e_939_8
  linear_combination hr

theorem publicBatchWrapper86_f18432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 39) = a (.wire 63 27) * a (.virt 12579) := by
  have c57690 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57691 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57692 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_9
  simp only [← c57690, ← c57691, ← c57692] at e_939_9
  have hr := e_939_9
  linear_combination hr

theorem publicBatchWrapper86_f18433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 43) = a (.wire 63 27) * a (.virt 12580) := by
  have c57693 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57694 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57695 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_939_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_10
  simp only [← c57693, ← c57694, ← c57695] at e_939_10
  have hr := e_939_10
  linear_combination hr

theorem publicBatchWrapper86_f18434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 47) = a (.wire 63 27) * a (.virt 12581) := by
  have c57696 := (publicBatchWrapper86_copies1803 a h).1
  have c57697 := (publicBatchWrapper86_copies1803 a h).2.1
  have c57698 := (publicBatchWrapper86_copies1803 a h).2.2.1
  have e_939_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_11
  simp only [← c57696, ← c57697, ← c57698] at e_939_11
  have hr := e_939_11
  linear_combination hr

theorem publicBatchWrapper86_f18435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 51) = a (.wire 63 27) * a (.virt 12582) := by
  have c57699 := (publicBatchWrapper86_copies1803 a h).2.2.2.1
  have c57700 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.1
  have c57701 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.1
  have e_939_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_12
  simp only [← c57699, ← c57700, ← c57701] at e_939_12
  have hr := e_939_12
  linear_combination hr

theorem publicBatchWrapper86_f18436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 55) = a (.wire 63 27) * a (.virt 12583) := by
  have c57702 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.1
  have c57703 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.1
  have c57704 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.1
  have e_939_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_13
  simp only [← c57702, ← c57703, ← c57704] at e_939_13
  have hr := e_939_13
  linear_combination hr

theorem publicBatchWrapper86_f18437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 59) = a (.wire 63 27) * a (.virt 12584) := by
  have c57705 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.1
  have c57706 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57707 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_14
  simp only [← c57705, ← c57706, ← c57707] at e_939_14
  have hr := e_939_14
  linear_combination hr

theorem publicBatchWrapper86_f18438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 63) = a (.wire 63 27) * a (.virt 12585) := by
  have c57708 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57709 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57710 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_15
  simp only [← c57708, ← c57709, ← c57710] at e_939_15
  have hr := e_939_15
  linear_combination hr

theorem publicBatchWrapper86_f18439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 67) = a (.wire 63 27) * a (.virt 12586) := by
  have c57711 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57712 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57713 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_16
  simp only [← c57711, ← c57712, ← c57713] at e_939_16
  have hr := e_939_16
  linear_combination hr

theorem publicBatchWrapper86_f18440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 71) = a (.wire 63 27) * a (.virt 12587) := by
  have c57714 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57715 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57716 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_17
  simp only [← c57714, ← c57715, ← c57716] at e_939_17
  have hr := e_939_17
  linear_combination hr

theorem publicBatchWrapper86_f18441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 75) = a (.wire 63 27) * a (.virt 12588) := by
  have c57717 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57718 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57719 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_18
  simp only [← c57717, ← c57718, ← c57719] at e_939_18
  have hr := e_939_18
  linear_combination hr

theorem publicBatchWrapper86_f18442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 79) = a (.wire 63 27) * a (.virt 12589) := by
  have c57720 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57721 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57722 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_19
  simp only [← c57720, ← c57721, ← c57722] at e_939_19
  have hr := e_939_19
  linear_combination hr

theorem publicBatchWrapper86_f18443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 3) = a (.wire 63 27) * a (.virt 12590) := by
  have c57723 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57724 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57725 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_0
  simp only [← c57723, ← c57724, ← c57725] at e_940_0
  have hr := e_940_0
  linear_combination hr

theorem publicBatchWrapper86_f18444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 7) = a (.wire 63 27) * a (.virt 12591) := by
  have c57726 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57727 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57728 := (publicBatchWrapper86_copies1804 a h).1
  have e_940_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_1
  simp only [← c57726, ← c57727, ← c57728] at e_940_1
  have hr := e_940_1
  linear_combination hr

theorem publicBatchWrapper86_f18445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 11) = a (.wire 63 27) * a (.virt 12592) := by
  have c57729 := (publicBatchWrapper86_copies1804 a h).2.1
  have c57730 := (publicBatchWrapper86_copies1804 a h).2.2.1
  have c57731 := (publicBatchWrapper86_copies1804 a h).2.2.2.1
  have e_940_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_2
  simp only [← c57729, ← c57730, ← c57731] at e_940_2
  have hr := e_940_2
  linear_combination hr

theorem publicBatchWrapper86_f18446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 15) = a (.wire 63 27) * a (.virt 12593) := by
  have c57732 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.1
  have c57733 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.1
  have c57734 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.1
  have e_940_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_3
  simp only [← c57732, ← c57733, ← c57734] at e_940_3
  have hr := e_940_3
  linear_combination hr

theorem publicBatchWrapper86_f18447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 19) = a (.wire 63 27) * a (.virt 12594) := by
  have c57735 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.1
  have c57736 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.1
  have c57737 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.1
  have e_940_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_4
  simp only [← c57735, ← c57736, ← c57737] at e_940_4
  have hr := e_940_4
  linear_combination hr

theorem publicBatchWrapper86_f18448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 23) = a (.wire 63 27) * a (.virt 12595) := by
  have c57738 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57739 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57740 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_5
  simp only [← c57738, ← c57739, ← c57740] at e_940_5
  have hr := e_940_5
  linear_combination hr

theorem publicBatchWrapper86_f18449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 27) = a (.wire 63 27) * a (.virt 12596) := by
  have c57741 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57742 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57743 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_6
  simp only [← c57741, ← c57742, ← c57743] at e_940_6
  have hr := e_940_6
  linear_combination hr

theorem publicBatchWrapper86_f18450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 31) = a (.wire 63 27) * a (.virt 12597) := by
  have c57744 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57745 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57746 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_7
  simp only [← c57744, ← c57745, ← c57746] at e_940_7
  have hr := e_940_7
  linear_combination hr

theorem publicBatchWrapper86_f18451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 35) = a (.wire 63 27) * a (.virt 12598) := by
  have c57747 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57748 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57749 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_8
  simp only [← c57747, ← c57748, ← c57749] at e_940_8
  have hr := e_940_8
  linear_combination hr

theorem publicBatchWrapper86_f18452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 39) = a (.wire 63 27) * a (.virt 12599) := by
  have c57750 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57751 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57752 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_9
  simp only [← c57750, ← c57751, ← c57752] at e_940_9
  have hr := e_940_9
  linear_combination hr

theorem publicBatchWrapper86_f18453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 43) = a (.wire 63 27) * a (.virt 12600) := by
  have c57753 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57754 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57755 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_10
  simp only [← c57753, ← c57754, ← c57755] at e_940_10
  have hr := e_940_10
  linear_combination hr

theorem publicBatchWrapper86_f18454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 47) = a (.wire 63 27) * a (.virt 12601) := by
  have c57756 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57757 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57758 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_11
  simp only [← c57756, ← c57757, ← c57758] at e_940_11
  have hr := e_940_11
  linear_combination hr

theorem publicBatchWrapper86_f18455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 51) = a (.wire 63 63) * a (.virt 12770) := by
  have c57759 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57760 := (publicBatchWrapper86_copies1805 a h).1
  have c57761 := (publicBatchWrapper86_copies1805 a h).2.1
  have e_940_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_12
  simp only [← c57759, ← c57760, ← c57761] at e_940_12
  have hr := e_940_12
  linear_combination hr

theorem publicBatchWrapper86_f18456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 55) = a (.wire 63 63) * a (.virt 12771) := by
  have c57762 := (publicBatchWrapper86_copies1805 a h).2.2.1
  have c57763 := (publicBatchWrapper86_copies1805 a h).2.2.2.1
  have c57764 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.1
  have e_940_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_13
  simp only [← c57762, ← c57763, ← c57764] at e_940_13
  have hr := e_940_13
  linear_combination hr

theorem publicBatchWrapper86_f18457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 59) = a (.wire 63 63) * a (.virt 12772) := by
  have c57765 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.1
  have c57766 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.1
  have c57767 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.1
  have e_940_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_14
  simp only [← c57765, ← c57766, ← c57767] at e_940_14
  have hr := e_940_14
  linear_combination hr

theorem publicBatchWrapper86_f18458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 63) = a (.wire 63 63) * a (.virt 12773) := by
  have c57768 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.1
  have c57769 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.1
  have c57770 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_940_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_15
  simp only [← c57768, ← c57769, ← c57770] at e_940_15
  have hr := e_940_15
  linear_combination hr

theorem publicBatchWrapper86_f18459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 67) = a (.wire 63 63) * a (.virt 12774) := by
  have c57771 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57772 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57773 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_16
  simp only [← c57771, ← c57772, ← c57773] at e_940_16
  have hr := e_940_16
  linear_combination hr

theorem publicBatchWrapper86_f18460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 71) = a (.wire 63 63) * a (.virt 12775) := by
  have c57774 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57775 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57776 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_17
  simp only [← c57774, ← c57775, ← c57776] at e_940_17
  have hr := e_940_17
  linear_combination hr

theorem publicBatchWrapper86_f18461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 75) = a (.wire 63 63) * a (.virt 12776) := by
  have c57777 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57778 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57779 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_18
  simp only [← c57777, ← c57778, ← c57779] at e_940_18
  have hr := e_940_18
  linear_combination hr

theorem publicBatchWrapper86_f18462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 79) = a (.wire 63 63) * a (.virt 12777) := by
  have c57780 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57781 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57782 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_19
  simp only [← c57780, ← c57781, ← c57782] at e_940_19
  have hr := e_940_19
  linear_combination hr

theorem publicBatchWrapper86_f18463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 3) = a (.wire 63 63) * a (.virt 12778) := by
  have c57783 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57784 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57785 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_0
  simp only [← c57783, ← c57784, ← c57785] at e_941_0
  have hr := e_941_0
  linear_combination hr

theorem publicBatchWrapper86_f18464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 7) = a (.wire 63 63) * a (.virt 12779) := by
  have c57786 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57787 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57788 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_1
  simp only [← c57786, ← c57787, ← c57788] at e_941_1
  have hr := e_941_1
  linear_combination hr

theorem publicBatchWrapper86_f18465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 11) = a (.wire 63 63) * a (.virt 12780) := by
  have c57789 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57790 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57791 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_941_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_2
  simp only [← c57789, ← c57790, ← c57791] at e_941_2
  have hr := e_941_2
  linear_combination hr

theorem publicBatchWrapper86_f18466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 15) = a (.wire 63 63) * a (.virt 12781) := by
  have c57792 := (publicBatchWrapper86_copies1806 a h).1
  have c57793 := (publicBatchWrapper86_copies1806 a h).2.1
  have c57794 := (publicBatchWrapper86_copies1806 a h).2.2.1
  have e_941_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_3
  simp only [← c57792, ← c57793, ← c57794] at e_941_3
  have hr := e_941_3
  linear_combination hr

theorem publicBatchWrapper86_f18467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 19) = a (.wire 63 63) * a (.virt 12782) := by
  have c57795 := (publicBatchWrapper86_copies1806 a h).2.2.2.1
  have c57796 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.1
  have c57797 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.1
  have e_941_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_4
  simp only [← c57795, ← c57796, ← c57797] at e_941_4
  have hr := e_941_4
  linear_combination hr

theorem publicBatchWrapper86_f18468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 23) = a (.wire 63 63) * a (.virt 12783) := by
  have c57798 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.1
  have c57799 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.1
  have c57800 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.1
  have e_941_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_5
  simp only [← c57798, ← c57799, ← c57800] at e_941_5
  have hr := e_941_5
  linear_combination hr

theorem publicBatchWrapper86_f18469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 27) = a (.wire 63 63) * a (.virt 12784) := by
  have c57801 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.1
  have c57802 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57803 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_6
  simp only [← c57801, ← c57802, ← c57803] at e_941_6
  have hr := e_941_6
  linear_combination hr

theorem publicBatchWrapper86_f18470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 31) = a (.wire 63 63) * a (.virt 12785) := by
  have c57804 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57805 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57806 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_7
  simp only [← c57804, ← c57805, ← c57806] at e_941_7
  have hr := e_941_7
  linear_combination hr

theorem publicBatchWrapper86_f18471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 35) = a (.wire 63 63) * a (.virt 12786) := by
  have c57807 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57808 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57809 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_8
  simp only [← c57807, ← c57808, ← c57809] at e_941_8
  have hr := e_941_8
  linear_combination hr

theorem publicBatchWrapper86_f18472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 39) = a (.wire 63 63) * a (.virt 12787) := by
  have c57810 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57811 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57812 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_9
  simp only [← c57810, ← c57811, ← c57812] at e_941_9
  have hr := e_941_9
  linear_combination hr

theorem publicBatchWrapper86_f18473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 43) = a (.wire 63 63) * a (.virt 12788) := by
  have c57813 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57814 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57815 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_10
  simp only [← c57813, ← c57814, ← c57815] at e_941_10
  have hr := e_941_10
  linear_combination hr

theorem publicBatchWrapper86_f18474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 47) = a (.wire 63 63) * a (.virt 12789) := by
  have c57816 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57817 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57818 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_11
  simp only [← c57816, ← c57817, ← c57818] at e_941_11
  have hr := e_941_11
  linear_combination hr

theorem publicBatchWrapper86_f18475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 51) = a (.wire 63 63) * a (.virt 12790) := by
  have c57819 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57820 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57821 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_12
  simp only [← c57819, ← c57820, ← c57821] at e_941_12
  have hr := e_941_12
  linear_combination hr

theorem publicBatchWrapper86_f18476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 55) = a (.wire 63 63) * a (.virt 12791) := by
  have c57822 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57823 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57824 := (publicBatchWrapper86_copies1807 a h).1
  have e_941_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_13
  simp only [← c57822, ← c57823, ← c57824] at e_941_13
  have hr := e_941_13
  linear_combination hr

theorem publicBatchWrapper86_f18477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 59) = a (.wire 63 63) * a (.virt 12792) := by
  have c57825 := (publicBatchWrapper86_copies1807 a h).2.1
  have c57826 := (publicBatchWrapper86_copies1807 a h).2.2.1
  have c57827 := (publicBatchWrapper86_copies1807 a h).2.2.2.1
  have e_941_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_14
  simp only [← c57825, ← c57826, ← c57827] at e_941_14
  have hr := e_941_14
  linear_combination hr

theorem publicBatchWrapper86_f18478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 63) = a (.wire 63 63) * a (.virt 12793) := by
  have c57828 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.1
  have c57829 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.1
  have c57830 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.1
  have e_941_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_15
  simp only [← c57828, ← c57829, ← c57830] at e_941_15
  have hr := e_941_15
  linear_combination hr

theorem publicBatchWrapper86_f18479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 67) = a (.wire 63 63) * a (.virt 12794) := by
  have c57831 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.1
  have c57832 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.1
  have c57833 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.1
  have e_941_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_16
  simp only [← c57831, ← c57832, ← c57833] at e_941_16
  have hr := e_941_16
  linear_combination hr

theorem publicBatchWrapper86_f18480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 71) = a (.wire 63 63) * a (.virt 12795) := by
  have c57834 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57835 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57836 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_17
  simp only [← c57834, ← c57835, ← c57836] at e_941_17
  have hr := e_941_17
  linear_combination hr

theorem publicBatchWrapper86_f18481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 75) = a (.wire 63 63) * a (.virt 12796) := by
  have c57837 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57838 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57839 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_18
  simp only [← c57837, ← c57838, ← c57839] at e_941_18
  have hr := e_941_18
  linear_combination hr

theorem publicBatchWrapper86_f18482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 79) = a (.wire 63 63) * a (.virt 12797) := by
  have c57840 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57841 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57842 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_19
  simp only [← c57840, ← c57841, ← c57842] at e_941_19
  have hr := e_941_19
  linear_combination hr

theorem publicBatchWrapper86_f18483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 3) = a (.wire 63 63) * a (.virt 12798) := by
  have c57843 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57844 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57845 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_0
  simp only [← c57843, ← c57844, ← c57845] at e_942_0
  have hr := e_942_0
  linear_combination hr

theorem publicBatchWrapper86_f18484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 7) = a (.wire 63 63) * a (.virt 12799) := by
  have c57846 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57847 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57848 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_1
  simp only [← c57846, ← c57847, ← c57848] at e_942_1
  have hr := e_942_1
  linear_combination hr

theorem publicBatchWrapper86_f18485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 11) = a (.wire 63 63) * a (.virt 12800) := by
  have c57849 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57850 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57851 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_2
  simp only [← c57849, ← c57850, ← c57851] at e_942_2
  have hr := e_942_2
  linear_combination hr

theorem publicBatchWrapper86_f18486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 15) = a (.wire 63 63) * a (.virt 12801) := by
  have c57852 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57853 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57854 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_3
  simp only [← c57852, ← c57853, ← c57854] at e_942_3
  have hr := e_942_3
  linear_combination hr

theorem publicBatchWrapper86_f18487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 19) = a (.wire 66 19) * a (.virt 12970) := by
  have c57855 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57856 := (publicBatchWrapper86_copies1808 a h).1
  have c57857 := (publicBatchWrapper86_copies1808 a h).2.1
  have e_942_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_4
  simp only [← c57855, ← c57856, ← c57857] at e_942_4
  have hr := e_942_4
  linear_combination hr

theorem publicBatchWrapper86_f18488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 23) = a (.wire 66 19) * a (.virt 12971) := by
  have c57858 := (publicBatchWrapper86_copies1808 a h).2.2.1
  have c57859 := (publicBatchWrapper86_copies1808 a h).2.2.2.1
  have c57860 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.1
  have e_942_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_5
  simp only [← c57858, ← c57859, ← c57860] at e_942_5
  have hr := e_942_5
  linear_combination hr

theorem publicBatchWrapper86_f18489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 27) = a (.wire 66 19) * a (.virt 12972) := by
  have c57861 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.1
  have c57862 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.1
  have c57863 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.1
  have e_942_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_6
  simp only [← c57861, ← c57862, ← c57863] at e_942_6
  have hr := e_942_6
  linear_combination hr

theorem publicBatchWrapper86_f18490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 31) = a (.wire 66 19) * a (.virt 12973) := by
  have c57864 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.1
  have c57865 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.1
  have c57866 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_942_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_7
  simp only [← c57864, ← c57865, ← c57866] at e_942_7
  have hr := e_942_7
  linear_combination hr

theorem publicBatchWrapper86_f18491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 35) = a (.wire 66 19) * a (.virt 12974) := by
  have c57867 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57868 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57869 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_8
  simp only [← c57867, ← c57868, ← c57869] at e_942_8
  have hr := e_942_8
  linear_combination hr

theorem publicBatchWrapper86_f18492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 39) = a (.wire 66 19) * a (.virt 12975) := by
  have c57870 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57871 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57872 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_9
  simp only [← c57870, ← c57871, ← c57872] at e_942_9
  have hr := e_942_9
  linear_combination hr

theorem publicBatchWrapper86_f18493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 43) = a (.wire 66 19) * a (.virt 12976) := by
  have c57873 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57874 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57875 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_10
  simp only [← c57873, ← c57874, ← c57875] at e_942_10
  have hr := e_942_10
  linear_combination hr

theorem publicBatchWrapper86_f18494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 47) = a (.wire 66 19) * a (.virt 12977) := by
  have c57876 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57877 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57878 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_11
  simp only [← c57876, ← c57877, ← c57878] at e_942_11
  have hr := e_942_11
  linear_combination hr

theorem publicBatchWrapper86_f18495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 51) = a (.wire 66 19) * a (.virt 12978) := by
  have c57879 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57880 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57881 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_12
  simp only [← c57879, ← c57880, ← c57881] at e_942_12
  have hr := e_942_12
  linear_combination hr

theorem publicBatchWrapper86_f18496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 55) = a (.wire 66 19) * a (.virt 12979) := by
  have c57882 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57883 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57884 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_13
  simp only [← c57882, ← c57883, ← c57884] at e_942_13
  have hr := e_942_13
  linear_combination hr

theorem publicBatchWrapper86_f18497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 59) = a (.wire 66 19) * a (.virt 12980) := by
  have c57885 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57886 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57887 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_942_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_14
  simp only [← c57885, ← c57886, ← c57887] at e_942_14
  have hr := e_942_14
  linear_combination hr

theorem publicBatchWrapper86_f18498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 63) = a (.wire 66 19) * a (.virt 12981) := by
  have c57888 := (publicBatchWrapper86_copies1809 a h).1
  have c57889 := (publicBatchWrapper86_copies1809 a h).2.1
  have c57890 := (publicBatchWrapper86_copies1809 a h).2.2.1
  have e_942_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_15
  simp only [← c57888, ← c57889, ← c57890] at e_942_15
  have hr := e_942_15
  linear_combination hr

theorem publicBatchWrapper86_f18499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 67) = a (.wire 66 19) * a (.virt 12982) := by
  have c57891 := (publicBatchWrapper86_copies1809 a h).2.2.2.1
  have c57892 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.1
  have c57893 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.1
  have e_942_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_16
  simp only [← c57891, ← c57892, ← c57893] at e_942_16
  have hr := e_942_16
  linear_combination hr

theorem publicBatchWrapper86_f18500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 71) = a (.wire 66 19) * a (.virt 12983) := by
  have c57894 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.1
  have c57895 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.1
  have c57896 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.1
  have e_942_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_17
  simp only [← c57894, ← c57895, ← c57896] at e_942_17
  have hr := e_942_17
  linear_combination hr

theorem publicBatchWrapper86_f18501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 75) = a (.wire 66 19) * a (.virt 12984) := by
  have c57897 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.1
  have c57898 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57899 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_18
  simp only [← c57897, ← c57898, ← c57899] at e_942_18
  have hr := e_942_18
  linear_combination hr

theorem publicBatchWrapper86_f18502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 79) = a (.wire 66 19) * a (.virt 12985) := by
  have c57900 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57901 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57902 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_19
  simp only [← c57900, ← c57901, ← c57902] at e_942_19
  have hr := e_942_19
  linear_combination hr

theorem publicBatchWrapper86_f18503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 3) = a (.wire 66 19) * a (.virt 12986) := by
  have c57903 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57904 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57905 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_0
  simp only [← c57903, ← c57904, ← c57905] at e_943_0
  have hr := e_943_0
  linear_combination hr

theorem publicBatchWrapper86_f18504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 7) = a (.wire 66 19) * a (.virt 12987) := by
  have c57906 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57907 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57908 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_1
  simp only [← c57906, ← c57907, ← c57908] at e_943_1
  have hr := e_943_1
  linear_combination hr

theorem publicBatchWrapper86_f18505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 11) = a (.wire 66 19) * a (.virt 12988) := by
  have c57909 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57910 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57911 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_2
  simp only [← c57909, ← c57910, ← c57911] at e_943_2
  have hr := e_943_2
  linear_combination hr

theorem publicBatchWrapper86_f18506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 15) = a (.wire 66 19) * a (.virt 12989) := by
  have c57912 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57913 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57914 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_3
  simp only [← c57912, ← c57913, ← c57914] at e_943_3
  have hr := e_943_3
  linear_combination hr

theorem publicBatchWrapper86_f18507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 19) = a (.wire 66 19) * a (.virt 12990) := by
  have c57915 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57916 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57917 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_4
  simp only [← c57915, ← c57916, ← c57917] at e_943_4
  have hr := e_943_4
  linear_combination hr

theorem publicBatchWrapper86_f18508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 23) = a (.wire 66 19) * a (.virt 12991) := by
  have c57918 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57919 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57920 := (publicBatchWrapper86_copies1810 a h).1
  have e_943_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_5
  simp only [← c57918, ← c57919, ← c57920] at e_943_5
  have hr := e_943_5
  linear_combination hr

theorem publicBatchWrapper86_f18509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 27) = a (.wire 66 19) * a (.virt 12992) := by
  have c57921 := (publicBatchWrapper86_copies1810 a h).2.1
  have c57922 := (publicBatchWrapper86_copies1810 a h).2.2.1
  have c57923 := (publicBatchWrapper86_copies1810 a h).2.2.2.1
  have e_943_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_6
  simp only [← c57921, ← c57922, ← c57923] at e_943_6
  have hr := e_943_6
  linear_combination hr

theorem publicBatchWrapper86_f18510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 31) = a (.wire 66 19) * a (.virt 12993) := by
  have c57924 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.1
  have c57925 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.1
  have c57926 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.1
  have e_943_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_7
  simp only [← c57924, ← c57925, ← c57926] at e_943_7
  have hr := e_943_7
  linear_combination hr

theorem publicBatchWrapper86_f18511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 35) = a (.wire 66 19) * a (.virt 12994) := by
  have c57927 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.1
  have c57928 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.1
  have c57929 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.1
  have e_943_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_8
  simp only [← c57927, ← c57928, ← c57929] at e_943_8
  have hr := e_943_8
  linear_combination hr

theorem publicBatchWrapper86_f18512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 39) = a (.wire 66 19) * a (.virt 12995) := by
  have c57930 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57931 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57932 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_9
  simp only [← c57930, ← c57931, ← c57932] at e_943_9
  have hr := e_943_9
  linear_combination hr

theorem publicBatchWrapper86_f18513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 43) = a (.wire 66 19) * a (.virt 12996) := by
  have c57933 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57934 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57935 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_10
  simp only [← c57933, ← c57934, ← c57935] at e_943_10
  have hr := e_943_10
  linear_combination hr

theorem publicBatchWrapper86_f18514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 47) = a (.wire 66 19) * a (.virt 12997) := by
  have c57936 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57937 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57938 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_11
  simp only [← c57936, ← c57937, ← c57938] at e_943_11
  have hr := e_943_11
  linear_combination hr

theorem publicBatchWrapper86_f18515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 51) = a (.wire 66 19) * a (.virt 12998) := by
  have c57939 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57940 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57941 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_12
  simp only [← c57939, ← c57940, ← c57941] at e_943_12
  have hr := e_943_12
  linear_combination hr

theorem publicBatchWrapper86_f18516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 55) = a (.wire 66 19) * a (.virt 12999) := by
  have c57942 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57943 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57944 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_13
  simp only [← c57942, ← c57943, ← c57944] at e_943_13
  have hr := e_943_13
  linear_combination hr

theorem publicBatchWrapper86_f18517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 59) = a (.wire 66 19) * a (.virt 13000) := by
  have c57945 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57946 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57947 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_14
  simp only [← c57945, ← c57946, ← c57947] at e_943_14
  have hr := e_943_14
  linear_combination hr

theorem publicBatchWrapper86_f18518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 63) = a (.wire 66 19) * a (.virt 13001) := by
  have c57948 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57949 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57950 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_15
  simp only [← c57948, ← c57949, ← c57950] at e_943_15
  have hr := e_943_15
  linear_combination hr

theorem publicBatchWrapper86_f18519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 67) = a (.wire 66 55) * a (.virt 13170) := by
  have c57951 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57952 := (publicBatchWrapper86_copies1811 a h).1
  have c57953 := (publicBatchWrapper86_copies1811 a h).2.1
  have e_943_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_16
  simp only [← c57951, ← c57952, ← c57953] at e_943_16
  have hr := e_943_16
  linear_combination hr

theorem publicBatchWrapper86_f18520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 71) = a (.wire 66 55) * a (.virt 13171) := by
  have c57954 := (publicBatchWrapper86_copies1811 a h).2.2.1
  have c57955 := (publicBatchWrapper86_copies1811 a h).2.2.2.1
  have c57956 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.1
  have e_943_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_17
  simp only [← c57954, ← c57955, ← c57956] at e_943_17
  have hr := e_943_17
  linear_combination hr

theorem publicBatchWrapper86_f18521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 75) = a (.wire 66 55) * a (.virt 13172) := by
  have c57957 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.1
  have c57958 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.1
  have c57959 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.1
  have e_943_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_18
  simp only [← c57957, ← c57958, ← c57959] at e_943_18
  have hr := e_943_18
  linear_combination hr

theorem publicBatchWrapper86_f18522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 79) = a (.wire 66 55) * a (.virt 13173) := by
  have c57960 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.1
  have c57961 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.1
  have c57962 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_943_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_19
  simp only [← c57960, ← c57961, ← c57962] at e_943_19
  have hr := e_943_19
  linear_combination hr

theorem publicBatchWrapper86_f18523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 3) = a (.wire 66 55) * a (.virt 13174) := by
  have c57963 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57964 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57965 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_0
  simp only [← c57963, ← c57964, ← c57965] at e_944_0
  have hr := e_944_0
  linear_combination hr

theorem publicBatchWrapper86_f18524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 7) = a (.wire 66 55) * a (.virt 13175) := by
  have c57966 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57967 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57968 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_1
  simp only [← c57966, ← c57967, ← c57968] at e_944_1
  have hr := e_944_1
  linear_combination hr

theorem publicBatchWrapper86_f18525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 11) = a (.wire 66 55) * a (.virt 13176) := by
  have c57969 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57970 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57971 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_2
  simp only [← c57969, ← c57970, ← c57971] at e_944_2
  have hr := e_944_2
  linear_combination hr

theorem publicBatchWrapper86_f18526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 15) = a (.wire 66 55) * a (.virt 13177) := by
  have c57972 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57973 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57974 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_3
  simp only [← c57972, ← c57973, ← c57974] at e_944_3
  have hr := e_944_3
  linear_combination hr

theorem publicBatchWrapper86_f18527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 19) = a (.wire 66 55) * a (.virt 13178) := by
  have c57975 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57976 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57977 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_4
  simp only [← c57975, ← c57976, ← c57977] at e_944_4
  have hr := e_944_4
  linear_combination hr

theorem publicBatchWrapper86_f18528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 23) = a (.wire 66 55) * a (.virt 13179) := by
  have c57978 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57979 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57980 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_5
  simp only [← c57978, ← c57979, ← c57980] at e_944_5
  have hr := e_944_5
  linear_combination hr

theorem publicBatchWrapper86_f18529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 27) = a (.wire 66 55) * a (.virt 13180) := by
  have c57981 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57982 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57983 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_944_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_6
  simp only [← c57981, ← c57982, ← c57983] at e_944_6
  have hr := e_944_6
  linear_combination hr

theorem publicBatchWrapper86_f18530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 31) = a (.wire 66 55) * a (.virt 13181) := by
  have c57984 := (publicBatchWrapper86_copies1812 a h).1
  have c57985 := (publicBatchWrapper86_copies1812 a h).2.1
  have c57986 := (publicBatchWrapper86_copies1812 a h).2.2.1
  have e_944_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_7
  simp only [← c57984, ← c57985, ← c57986] at e_944_7
  have hr := e_944_7
  linear_combination hr

theorem publicBatchWrapper86_f18531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 35) = a (.wire 66 55) * a (.virt 13182) := by
  have c57987 := (publicBatchWrapper86_copies1812 a h).2.2.2.1
  have c57988 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.1
  have c57989 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.1
  have e_944_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_8
  simp only [← c57987, ← c57988, ← c57989] at e_944_8
  have hr := e_944_8
  linear_combination hr

theorem publicBatchWrapper86_f18532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 39) = a (.wire 66 55) * a (.virt 13183) := by
  have c57990 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.1
  have c57991 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.1
  have c57992 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.1
  have e_944_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_9
  simp only [← c57990, ← c57991, ← c57992] at e_944_9
  have hr := e_944_9
  linear_combination hr

theorem publicBatchWrapper86_f18533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 43) = a (.wire 66 55) * a (.virt 13184) := by
  have c57993 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.1
  have c57994 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57995 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_10
  simp only [← c57993, ← c57994, ← c57995] at e_944_10
  have hr := e_944_10
  linear_combination hr

theorem publicBatchWrapper86_f18534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 47) = a (.wire 66 55) * a (.virt 13185) := by
  have c57996 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57997 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57998 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_11
  simp only [← c57996, ← c57997, ← c57998] at e_944_11
  have hr := e_944_11
  linear_combination hr

theorem publicBatchWrapper86_f18535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 51) = a (.wire 66 55) * a (.virt 13186) := by
  have c57999 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58000 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58001 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_12
  simp only [← c57999, ← c58000, ← c58001] at e_944_12
  have hr := e_944_12
  linear_combination hr

theorem publicBatchWrapper86_f18536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 55) = a (.wire 66 55) * a (.virt 13187) := by
  have c58002 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58003 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58004 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_13
  simp only [← c58002, ← c58003, ← c58004] at e_944_13
  have hr := e_944_13
  linear_combination hr

theorem publicBatchWrapper86_f18537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 59) = a (.wire 66 55) * a (.virt 13188) := by
  have c58005 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58006 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58007 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_14
  simp only [← c58005, ← c58006, ← c58007] at e_944_14
  have hr := e_944_14
  linear_combination hr

theorem publicBatchWrapper86_f18538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 63) = a (.wire 66 55) * a (.virt 13189) := by
  have c58008 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58009 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58010 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_15
  simp only [← c58008, ← c58009, ← c58010] at e_944_15
  have hr := e_944_15
  linear_combination hr

theorem publicBatchWrapper86_f18539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 67) = a (.wire 66 55) * a (.virt 13190) := by
  have c58011 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58012 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58013 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_16
  simp only [← c58011, ← c58012, ← c58013] at e_944_16
  have hr := e_944_16
  linear_combination hr

theorem publicBatchWrapper86_f18540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 71) = a (.wire 66 55) * a (.virt 13191) := by
  have c58014 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58015 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58016 := (publicBatchWrapper86_copies1813 a h).1
  have e_944_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_17
  simp only [← c58014, ← c58015, ← c58016] at e_944_17
  have hr := e_944_17
  linear_combination hr

theorem publicBatchWrapper86_f18541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 75) = a (.wire 66 55) * a (.virt 13192) := by
  have c58017 := (publicBatchWrapper86_copies1813 a h).2.1
  have c58018 := (publicBatchWrapper86_copies1813 a h).2.2.1
  have c58019 := (publicBatchWrapper86_copies1813 a h).2.2.2.1
  have e_944_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_18
  simp only [← c58017, ← c58018, ← c58019] at e_944_18
  have hr := e_944_18
  linear_combination hr

theorem publicBatchWrapper86_f18542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 79) = a (.wire 66 55) * a (.virt 13193) := by
  have c58020 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.1
  have c58021 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.1
  have c58022 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.1
  have e_944_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_19
  simp only [← c58020, ← c58021, ← c58022] at e_944_19
  have hr := e_944_19
  linear_combination hr

theorem publicBatchWrapper86_f18543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 3) = a (.wire 66 55) * a (.virt 13194) := by
  have c58023 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.1
  have c58024 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.1
  have c58025 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.1
  have e_945_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_0
  simp only [← c58023, ← c58024, ← c58025] at e_945_0
  have hr := e_945_0
  linear_combination hr

theorem publicBatchWrapper86_f18544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 7) = a (.wire 66 55) * a (.virt 13195) := by
  have c58026 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58027 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58028 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_1
  simp only [← c58026, ← c58027, ← c58028] at e_945_1
  have hr := e_945_1
  linear_combination hr

theorem publicBatchWrapper86_f18545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 11) = a (.wire 66 55) * a (.virt 13196) := by
  have c58029 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58030 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58031 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_2
  simp only [← c58029, ← c58030, ← c58031] at e_945_2
  have hr := e_945_2
  linear_combination hr

theorem publicBatchWrapper86_f18546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 15) = a (.wire 66 55) * a (.virt 13197) := by
  have c58032 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58033 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58034 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_3
  simp only [← c58032, ← c58033, ← c58034] at e_945_3
  have hr := e_945_3
  linear_combination hr

theorem publicBatchWrapper86_f18547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 19) = a (.wire 66 55) * a (.virt 13198) := by
  have c58035 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58036 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58037 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_4
  simp only [← c58035, ← c58036, ← c58037] at e_945_4
  have hr := e_945_4
  linear_combination hr

theorem publicBatchWrapper86_f18548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 23) = a (.wire 66 55) * a (.virt 13199) := by
  have c58038 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58039 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58040 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_5
  simp only [← c58038, ← c58039, ← c58040] at e_945_5
  have hr := e_945_5
  linear_combination hr

theorem publicBatchWrapper86_f18549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 27) = a (.wire 66 55) * a (.virt 13200) := by
  have c58041 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58042 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58043 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_6
  simp only [← c58041, ← c58042, ← c58043] at e_945_6
  have hr := e_945_6
  linear_combination hr

theorem publicBatchWrapper86_f18550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 31) = a (.wire 66 55) * a (.virt 13201) := by
  have c58044 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58045 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58046 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_7
  simp only [← c58044, ← c58045, ← c58046] at e_945_7
  have hr := e_945_7
  linear_combination hr

theorem publicBatchWrapper86_f18551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 35) = a (.wire 68 11) * a (.virt 13370) := by
  have c58047 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58048 := (publicBatchWrapper86_copies1814 a h).1
  have c58049 := (publicBatchWrapper86_copies1814 a h).2.1
  have e_945_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_8
  simp only [← c58047, ← c58048, ← c58049] at e_945_8
  have hr := e_945_8
  linear_combination hr

theorem publicBatchWrapper86_f18552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 39) = a (.wire 68 11) * a (.virt 13371) := by
  have c58050 := (publicBatchWrapper86_copies1814 a h).2.2.1
  have c58051 := (publicBatchWrapper86_copies1814 a h).2.2.2.1
  have c58052 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.1
  have e_945_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_9
  simp only [← c58050, ← c58051, ← c58052] at e_945_9
  have hr := e_945_9
  linear_combination hr

theorem publicBatchWrapper86_f18553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 43) = a (.wire 68 11) * a (.virt 13372) := by
  have c58053 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.1
  have c58054 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.1
  have c58055 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.1
  have e_945_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_10
  simp only [← c58053, ← c58054, ← c58055] at e_945_10
  have hr := e_945_10
  linear_combination hr

theorem publicBatchWrapper86_f18554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 47) = a (.wire 68 11) * a (.virt 13373) := by
  have c58056 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.1
  have c58057 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.1
  have c58058 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_945_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_11
  simp only [← c58056, ← c58057, ← c58058] at e_945_11
  have hr := e_945_11
  linear_combination hr

theorem publicBatchWrapper86_f18555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 51) = a (.wire 68 11) * a (.virt 13374) := by
  have c58059 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58060 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58061 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_12
  simp only [← c58059, ← c58060, ← c58061] at e_945_12
  have hr := e_945_12
  linear_combination hr

theorem publicBatchWrapper86_f18556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 55) = a (.wire 68 11) * a (.virt 13375) := by
  have c58062 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58063 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58064 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_13
  simp only [← c58062, ← c58063, ← c58064] at e_945_13
  have hr := e_945_13
  linear_combination hr

theorem publicBatchWrapper86_f18557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 59) = a (.wire 68 11) * a (.virt 13376) := by
  have c58065 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58066 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58067 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_14
  simp only [← c58065, ← c58066, ← c58067] at e_945_14
  have hr := e_945_14
  linear_combination hr

theorem publicBatchWrapper86_f18558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 63) = a (.wire 68 11) * a (.virt 13377) := by
  have c58068 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58069 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58070 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_15
  simp only [← c58068, ← c58069, ← c58070] at e_945_15
  have hr := e_945_15
  linear_combination hr

theorem publicBatchWrapper86_f18559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 67) = a (.wire 68 11) * a (.virt 13378) := by
  have c58071 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58072 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58073 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_16
  simp only [← c58071, ← c58072, ← c58073] at e_945_16
  have hr := e_945_16
  linear_combination hr

theorem publicBatchWrapper86_f18560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 71) = a (.wire 68 11) * a (.virt 13379) := by
  have c58074 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58075 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58076 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_17
  simp only [← c58074, ← c58075, ← c58076] at e_945_17
  have hr := e_945_17
  linear_combination hr

theorem publicBatchWrapper86_f18561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 75) = a (.wire 68 11) * a (.virt 13380) := by
  have c58077 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58078 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58079 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_945_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_18
  simp only [← c58077, ← c58078, ← c58079] at e_945_18
  have hr := e_945_18
  linear_combination hr

theorem publicBatchWrapper86_f18562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 79) = a (.wire 68 11) * a (.virt 13381) := by
  have c58080 := (publicBatchWrapper86_copies1815 a h).1
  have c58081 := (publicBatchWrapper86_copies1815 a h).2.1
  have c58082 := (publicBatchWrapper86_copies1815 a h).2.2.1
  have e_945_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_19
  simp only [← c58080, ← c58081, ← c58082] at e_945_19
  have hr := e_945_19
  linear_combination hr

theorem publicBatchWrapper86_f18563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 3) = a (.wire 68 11) * a (.virt 13382) := by
  have c58083 := (publicBatchWrapper86_copies1815 a h).2.2.2.1
  have c58084 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.1
  have c58085 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.1
  have e_946_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_0
  simp only [← c58083, ← c58084, ← c58085] at e_946_0
  have hr := e_946_0
  linear_combination hr

theorem publicBatchWrapper86_f18564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 7) = a (.wire 68 11) * a (.virt 13383) := by
  have c58086 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.1
  have c58087 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.1
  have c58088 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.1
  have e_946_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_1
  simp only [← c58086, ← c58087, ← c58088] at e_946_1
  have hr := e_946_1
  linear_combination hr

theorem publicBatchWrapper86_f18565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 11) = a (.wire 68 11) * a (.virt 13384) := by
  have c58089 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.1
  have c58090 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58091 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_2
  simp only [← c58089, ← c58090, ← c58091] at e_946_2
  have hr := e_946_2
  linear_combination hr

theorem publicBatchWrapper86_f18566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 15) = a (.wire 68 11) * a (.virt 13385) := by
  have c58092 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58093 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58094 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_3
  simp only [← c58092, ← c58093, ← c58094] at e_946_3
  have hr := e_946_3
  linear_combination hr

theorem publicBatchWrapper86_f18567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 19) = a (.wire 68 11) * a (.virt 13386) := by
  have c58095 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58096 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58097 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_4
  simp only [← c58095, ← c58096, ← c58097] at e_946_4
  have hr := e_946_4
  linear_combination hr

theorem publicBatchWrapper86_f18568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 23) = a (.wire 68 11) * a (.virt 13387) := by
  have c58098 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58099 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58100 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_5
  simp only [← c58098, ← c58099, ← c58100] at e_946_5
  have hr := e_946_5
  linear_combination hr

theorem publicBatchWrapper86_f18569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 27) = a (.wire 68 11) * a (.virt 13388) := by
  have c58101 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58102 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58103 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_6
  simp only [← c58101, ← c58102, ← c58103] at e_946_6
  have hr := e_946_6
  linear_combination hr

theorem publicBatchWrapper86_f18570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 31) = a (.wire 68 11) * a (.virt 13389) := by
  have c58104 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58105 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58106 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_7
  simp only [← c58104, ← c58105, ← c58106] at e_946_7
  have hr := e_946_7
  linear_combination hr

theorem publicBatchWrapper86_f18571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 35) = a (.wire 68 11) * a (.virt 13390) := by
  have c58107 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58108 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58109 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_8
  simp only [← c58107, ← c58108, ← c58109] at e_946_8
  have hr := e_946_8
  linear_combination hr

theorem publicBatchWrapper86_f18572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 39) = a (.wire 68 11) * a (.virt 13391) := by
  have c58110 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58111 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58112 := (publicBatchWrapper86_copies1816 a h).1
  have e_946_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_9
  simp only [← c58110, ← c58111, ← c58112] at e_946_9
  have hr := e_946_9
  linear_combination hr

theorem publicBatchWrapper86_f18573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 43) = a (.wire 68 11) * a (.virt 13392) := by
  have c58113 := (publicBatchWrapper86_copies1816 a h).2.1
  have c58114 := (publicBatchWrapper86_copies1816 a h).2.2.1
  have c58115 := (publicBatchWrapper86_copies1816 a h).2.2.2.1
  have e_946_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_10
  simp only [← c58113, ← c58114, ← c58115] at e_946_10
  have hr := e_946_10
  linear_combination hr

theorem publicBatchWrapper86_f18574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 47) = a (.wire 68 11) * a (.virt 13393) := by
  have c58116 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.1
  have c58117 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.1
  have c58118 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.1
  have e_946_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_11
  simp only [← c58116, ← c58117, ← c58118] at e_946_11
  have hr := e_946_11
  linear_combination hr

theorem publicBatchWrapper86_f18575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 51) = a (.wire 68 11) * a (.virt 13394) := by
  have c58119 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.1
  have c58120 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.1
  have c58121 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.1
  have e_946_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_12
  simp only [← c58119, ← c58120, ← c58121] at e_946_12
  have hr := e_946_12
  linear_combination hr

theorem publicBatchWrapper86_f18576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 55) = a (.wire 68 11) * a (.virt 13395) := by
  have c58122 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58123 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58124 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_13
  simp only [← c58122, ← c58123, ← c58124] at e_946_13
  have hr := e_946_13
  linear_combination hr

theorem publicBatchWrapper86_f18577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 59) = a (.wire 68 11) * a (.virt 13396) := by
  have c58125 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58126 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58127 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_14
  simp only [← c58125, ← c58126, ← c58127] at e_946_14
  have hr := e_946_14
  linear_combination hr

theorem publicBatchWrapper86_f18578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 63) = a (.wire 68 11) * a (.virt 13397) := by
  have c58128 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58129 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58130 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_15
  simp only [← c58128, ← c58129, ← c58130] at e_946_15
  have hr := e_946_15
  linear_combination hr

theorem publicBatchWrapper86_f18579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 67) = a (.wire 68 11) * a (.virt 13398) := by
  have c58131 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58132 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58133 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_16
  simp only [← c58131, ← c58132, ← c58133] at e_946_16
  have hr := e_946_16
  linear_combination hr

theorem publicBatchWrapper86_f18580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 71) = a (.wire 68 11) * a (.virt 13399) := by
  have c58134 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58135 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58136 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_17
  simp only [← c58134, ← c58135, ← c58136] at e_946_17
  have hr := e_946_17
  linear_combination hr

theorem publicBatchWrapper86_f18581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 75) = a (.wire 68 11) * a (.virt 13400) := by
  have c58137 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58138 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58139 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_18
  simp only [← c58137, ← c58138, ← c58139] at e_946_18
  have hr := e_946_18
  linear_combination hr

theorem publicBatchWrapper86_f18582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 79) = a (.wire 68 11) * a (.virt 13401) := by
  have c58140 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58141 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58142 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_19
  simp only [← c58140, ← c58141, ← c58142] at e_946_19
  have hr := e_946_19
  linear_combination hr

theorem publicBatchWrapper86_f18583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 3) = a (.wire 68 47) * a (.virt 13570) := by
  have c58143 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58144 := (publicBatchWrapper86_copies1817 a h).1
  have c58145 := (publicBatchWrapper86_copies1817 a h).2.1
  have e_947_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_0
  simp only [← c58143, ← c58144, ← c58145] at e_947_0
  have hr := e_947_0
  linear_combination hr

theorem publicBatchWrapper86_f18584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 7) = a (.wire 68 47) * a (.virt 13571) := by
  have c58146 := (publicBatchWrapper86_copies1817 a h).2.2.1
  have c58147 := (publicBatchWrapper86_copies1817 a h).2.2.2.1
  have c58148 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.1
  have e_947_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_1
  simp only [← c58146, ← c58147, ← c58148] at e_947_1
  have hr := e_947_1
  linear_combination hr

theorem publicBatchWrapper86_f18585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 11) = a (.wire 68 47) * a (.virt 13572) := by
  have c58149 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.1
  have c58150 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.1
  have c58151 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.1
  have e_947_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_2
  simp only [← c58149, ← c58150, ← c58151] at e_947_2
  have hr := e_947_2
  linear_combination hr

theorem publicBatchWrapper86_f18586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 15) = a (.wire 68 47) * a (.virt 13573) := by
  have c58152 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.1
  have c58153 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.1
  have c58154 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_947_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_3
  simp only [← c58152, ← c58153, ← c58154] at e_947_3
  have hr := e_947_3
  linear_combination hr

theorem publicBatchWrapper86_f18587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 19) = a (.wire 68 47) * a (.virt 13574) := by
  have c58155 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58156 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58157 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_4
  simp only [← c58155, ← c58156, ← c58157] at e_947_4
  have hr := e_947_4
  linear_combination hr

theorem publicBatchWrapper86_f18588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 23) = a (.wire 68 47) * a (.virt 13575) := by
  have c58158 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58159 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58160 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_5
  simp only [← c58158, ← c58159, ← c58160] at e_947_5
  have hr := e_947_5
  linear_combination hr

theorem publicBatchWrapper86_f18589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 27) = a (.wire 68 47) * a (.virt 13576) := by
  have c58161 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58162 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58163 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_6
  simp only [← c58161, ← c58162, ← c58163] at e_947_6
  have hr := e_947_6
  linear_combination hr

theorem publicBatchWrapper86_f18590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 31) = a (.wire 68 47) * a (.virt 13577) := by
  have c58164 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58165 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58166 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_7
  simp only [← c58164, ← c58165, ← c58166] at e_947_7
  have hr := e_947_7
  linear_combination hr

theorem publicBatchWrapper86_f18591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 35) = a (.wire 68 47) * a (.virt 13578) := by
  have c58167 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58168 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58169 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_8
  simp only [← c58167, ← c58168, ← c58169] at e_947_8
  have hr := e_947_8
  linear_combination hr

theorem publicBatchWrapper86_f18592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 39) = a (.wire 68 47) * a (.virt 13579) := by
  have c58170 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58171 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58172 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_9
  simp only [← c58170, ← c58171, ← c58172] at e_947_9
  have hr := e_947_9
  linear_combination hr

theorem publicBatchWrapper86_f18593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 43) = a (.wire 68 47) * a (.virt 13580) := by
  have c58173 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58174 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58175 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_947_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_10
  simp only [← c58173, ← c58174, ← c58175] at e_947_10
  have hr := e_947_10
  linear_combination hr

theorem publicBatchWrapper86_f18594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 47) = a (.wire 68 47) * a (.virt 13581) := by
  have c58176 := (publicBatchWrapper86_copies1818 a h).1
  have c58177 := (publicBatchWrapper86_copies1818 a h).2.1
  have c58178 := (publicBatchWrapper86_copies1818 a h).2.2.1
  have e_947_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_11
  simp only [← c58176, ← c58177, ← c58178] at e_947_11
  have hr := e_947_11
  linear_combination hr

theorem publicBatchWrapper86_f18595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 51) = a (.wire 68 47) * a (.virt 13582) := by
  have c58179 := (publicBatchWrapper86_copies1818 a h).2.2.2.1
  have c58180 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.1
  have c58181 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.1
  have e_947_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_12
  simp only [← c58179, ← c58180, ← c58181] at e_947_12
  have hr := e_947_12
  linear_combination hr

theorem publicBatchWrapper86_f18596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 55) = a (.wire 68 47) * a (.virt 13583) := by
  have c58182 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.1
  have c58183 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.1
  have c58184 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.1
  have e_947_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_13
  simp only [← c58182, ← c58183, ← c58184] at e_947_13
  have hr := e_947_13
  linear_combination hr

theorem publicBatchWrapper86_f18597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 59) = a (.wire 68 47) * a (.virt 13584) := by
  have c58185 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.1
  have c58186 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58187 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_14
  simp only [← c58185, ← c58186, ← c58187] at e_947_14
  have hr := e_947_14
  linear_combination hr

theorem publicBatchWrapper86_f18598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 63) = a (.wire 68 47) * a (.virt 13585) := by
  have c58188 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58189 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58190 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_15
  simp only [← c58188, ← c58189, ← c58190] at e_947_15
  have hr := e_947_15
  linear_combination hr

theorem publicBatchWrapper86_f18599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 67) = a (.wire 68 47) * a (.virt 13586) := by
  have c58191 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58192 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58193 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_16
  simp only [← c58191, ← c58192, ← c58193] at e_947_16
  have hr := e_947_16
  linear_combination hr

theorem publicBatchWrapper86_f18600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 71) = a (.wire 68 47) * a (.virt 13587) := by
  have c58194 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58195 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58196 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_17
  simp only [← c58194, ← c58195, ← c58196] at e_947_17
  have hr := e_947_17
  linear_combination hr

theorem publicBatchWrapper86_f18601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 75) = a (.wire 68 47) * a (.virt 13588) := by
  have c58197 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58198 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58199 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_18
  simp only [← c58197, ← c58198, ← c58199] at e_947_18
  have hr := e_947_18
  linear_combination hr

theorem publicBatchWrapper86_f18602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 79) = a (.wire 68 47) * a (.virt 13589) := by
  have c58200 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58201 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58202 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_19
  simp only [← c58200, ← c58201, ← c58202] at e_947_19
  have hr := e_947_19
  linear_combination hr

theorem publicBatchWrapper86_f18603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 3) = a (.wire 68 47) * a (.virt 13590) := by
  have c58203 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58204 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58205 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_0
  simp only [← c58203, ← c58204, ← c58205] at e_948_0
  have hr := e_948_0
  linear_combination hr

theorem publicBatchWrapper86_f18604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 7) = a (.wire 68 47) * a (.virt 13591) := by
  have c58206 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58207 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58208 := (publicBatchWrapper86_copies1819 a h).1
  have e_948_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_1
  simp only [← c58206, ← c58207, ← c58208] at e_948_1
  have hr := e_948_1
  linear_combination hr

theorem publicBatchWrapper86_f18605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 11) = a (.wire 68 47) * a (.virt 13592) := by
  have c58209 := (publicBatchWrapper86_copies1819 a h).2.1
  have c58210 := (publicBatchWrapper86_copies1819 a h).2.2.1
  have c58211 := (publicBatchWrapper86_copies1819 a h).2.2.2.1
  have e_948_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_2
  simp only [← c58209, ← c58210, ← c58211] at e_948_2
  have hr := e_948_2
  linear_combination hr

theorem publicBatchWrapper86_f18606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 15) = a (.wire 68 47) * a (.virt 13593) := by
  have c58212 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.1
  have c58213 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.1
  have c58214 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.1
  have e_948_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_3
  simp only [← c58212, ← c58213, ← c58214] at e_948_3
  have hr := e_948_3
  linear_combination hr

theorem publicBatchWrapper86_f18607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 19) = a (.wire 68 47) * a (.virt 13594) := by
  have c58215 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.1
  have c58216 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.1
  have c58217 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.1
  have e_948_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_4
  simp only [← c58215, ← c58216, ← c58217] at e_948_4
  have hr := e_948_4
  linear_combination hr

theorem publicBatchWrapper86_f18608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 23) = a (.wire 68 47) * a (.virt 13595) := by
  have c58218 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58219 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58220 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_5
  simp only [← c58218, ← c58219, ← c58220] at e_948_5
  have hr := e_948_5
  linear_combination hr

theorem publicBatchWrapper86_f18609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 27) = a (.wire 68 47) * a (.virt 13596) := by
  have c58221 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58222 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58223 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_6
  simp only [← c58221, ← c58222, ← c58223] at e_948_6
  have hr := e_948_6
  linear_combination hr

theorem publicBatchWrapper86_f18610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 31) = a (.wire 68 47) * a (.virt 13597) := by
  have c58224 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58225 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58226 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_7
  simp only [← c58224, ← c58225, ← c58226] at e_948_7
  have hr := e_948_7
  linear_combination hr

theorem publicBatchWrapper86_f18611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 35) = a (.wire 68 47) * a (.virt 13598) := by
  have c58227 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58228 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58229 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_8
  simp only [← c58227, ← c58228, ← c58229] at e_948_8
  have hr := e_948_8
  linear_combination hr

theorem publicBatchWrapper86_f18612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 39) = a (.wire 68 47) * a (.virt 13599) := by
  have c58230 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58231 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58232 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_9
  simp only [← c58230, ← c58231, ← c58232] at e_948_9
  have hr := e_948_9
  linear_combination hr

theorem publicBatchWrapper86_f18613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 43) = a (.wire 68 47) * a (.virt 13600) := by
  have c58233 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58234 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58235 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_10
  simp only [← c58233, ← c58234, ← c58235] at e_948_10
  have hr := e_948_10
  linear_combination hr

theorem publicBatchWrapper86_f18614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 47) = a (.wire 68 47) * a (.virt 13601) := by
  have c58236 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58237 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58238 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_11
  simp only [← c58236, ← c58237, ← c58238] at e_948_11
  have hr := e_948_11
  linear_combination hr

theorem publicBatchWrapper86_f18615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 51) = a (.wire 70 3) * a (.virt 13770) := by
  have c58239 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58240 := (publicBatchWrapper86_copies1820 a h).1
  have c58241 := (publicBatchWrapper86_copies1820 a h).2.1
  have e_948_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_12
  simp only [← c58239, ← c58240, ← c58241] at e_948_12
  have hr := e_948_12
  linear_combination hr

theorem publicBatchWrapper86_f18616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 55) = a (.wire 70 3) * a (.virt 13771) := by
  have c58242 := (publicBatchWrapper86_copies1820 a h).2.2.1
  have c58243 := (publicBatchWrapper86_copies1820 a h).2.2.2.1
  have c58244 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.1
  have e_948_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_13
  simp only [← c58242, ← c58243, ← c58244] at e_948_13
  have hr := e_948_13
  linear_combination hr

theorem publicBatchWrapper86_f18617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 59) = a (.wire 70 3) * a (.virt 13772) := by
  have c58245 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.1
  have c58246 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.1
  have c58247 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.1
  have e_948_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_14
  simp only [← c58245, ← c58246, ← c58247] at e_948_14
  have hr := e_948_14
  linear_combination hr

theorem publicBatchWrapper86_f18618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 63) = a (.wire 70 3) * a (.virt 13773) := by
  have c58248 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.1
  have c58249 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.1
  have c58250 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_948_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_15
  simp only [← c58248, ← c58249, ← c58250] at e_948_15
  have hr := e_948_15
  linear_combination hr

theorem publicBatchWrapper86_f18619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 67) = a (.wire 70 3) * a (.virt 13774) := by
  have c58251 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58252 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58253 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_16
  simp only [← c58251, ← c58252, ← c58253] at e_948_16
  have hr := e_948_16
  linear_combination hr

theorem publicBatchWrapper86_f18620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 71) = a (.wire 70 3) * a (.virt 13775) := by
  have c58254 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58255 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58256 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_17
  simp only [← c58254, ← c58255, ← c58256] at e_948_17
  have hr := e_948_17
  linear_combination hr

theorem publicBatchWrapper86_f18621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 75) = a (.wire 70 3) * a (.virt 13776) := by
  have c58257 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58258 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58259 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_18
  simp only [← c58257, ← c58258, ← c58259] at e_948_18
  have hr := e_948_18
  linear_combination hr

theorem publicBatchWrapper86_f18622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 79) = a (.wire 70 3) * a (.virt 13777) := by
  have c58260 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58261 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58262 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_19
  simp only [← c58260, ← c58261, ← c58262] at e_948_19
  have hr := e_948_19
  linear_combination hr

theorem publicBatchWrapper86_f18623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 3) = a (.wire 70 3) * a (.virt 13778) := by
  have c58263 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58264 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58265 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_0
  simp only [← c58263, ← c58264, ← c58265] at e_949_0
  have hr := e_949_0
  linear_combination hr

theorem publicBatchWrapper86_f18624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 7) = a (.wire 70 3) * a (.virt 13779) := by
  have c58266 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58267 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58268 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_1
  simp only [← c58266, ← c58267, ← c58268] at e_949_1
  have hr := e_949_1
  linear_combination hr

theorem publicBatchWrapper86_f18625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 11) = a (.wire 70 3) * a (.virt 13780) := by
  have c58269 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58270 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58271 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_949_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_2
  simp only [← c58269, ← c58270, ← c58271] at e_949_2
  have hr := e_949_2
  linear_combination hr

theorem publicBatchWrapper86_f18626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 15) = a (.wire 70 3) * a (.virt 13781) := by
  have c58272 := (publicBatchWrapper86_copies1821 a h).1
  have c58273 := (publicBatchWrapper86_copies1821 a h).2.1
  have c58274 := (publicBatchWrapper86_copies1821 a h).2.2.1
  have e_949_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_3
  simp only [← c58272, ← c58273, ← c58274] at e_949_3
  have hr := e_949_3
  linear_combination hr

theorem publicBatchWrapper86_f18627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 19) = a (.wire 70 3) * a (.virt 13782) := by
  have c58275 := (publicBatchWrapper86_copies1821 a h).2.2.2.1
  have c58276 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.1
  have c58277 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.1
  have e_949_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_4
  simp only [← c58275, ← c58276, ← c58277] at e_949_4
  have hr := e_949_4
  linear_combination hr

theorem publicBatchWrapper86_f18628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 23) = a (.wire 70 3) * a (.virt 13783) := by
  have c58278 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.1
  have c58279 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.1
  have c58280 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.1
  have e_949_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_5
  simp only [← c58278, ← c58279, ← c58280] at e_949_5
  have hr := e_949_5
  linear_combination hr

theorem publicBatchWrapper86_f18629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 27) = a (.wire 70 3) * a (.virt 13784) := by
  have c58281 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.1
  have c58282 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58283 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_6
  simp only [← c58281, ← c58282, ← c58283] at e_949_6
  have hr := e_949_6
  linear_combination hr

theorem publicBatchWrapper86_f18630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 31) = a (.wire 70 3) * a (.virt 13785) := by
  have c58284 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58285 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58286 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_7
  simp only [← c58284, ← c58285, ← c58286] at e_949_7
  have hr := e_949_7
  linear_combination hr

theorem publicBatchWrapper86_f18631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 35) = a (.wire 70 3) * a (.virt 13786) := by
  have c58287 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58288 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58289 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_8
  simp only [← c58287, ← c58288, ← c58289] at e_949_8
  have hr := e_949_8
  linear_combination hr

theorem publicBatchWrapper86_f18632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 39) = a (.wire 70 3) * a (.virt 13787) := by
  have c58290 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58291 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58292 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_9
  simp only [← c58290, ← c58291, ← c58292] at e_949_9
  have hr := e_949_9
  linear_combination hr

theorem publicBatchWrapper86_f18633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 43) = a (.wire 70 3) * a (.virt 13788) := by
  have c58293 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58294 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58295 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_10
  simp only [← c58293, ← c58294, ← c58295] at e_949_10
  have hr := e_949_10
  linear_combination hr

theorem publicBatchWrapper86_f18634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 47) = a (.wire 70 3) * a (.virt 13789) := by
  have c58296 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58297 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58298 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_11
  simp only [← c58296, ← c58297, ← c58298] at e_949_11
  have hr := e_949_11
  linear_combination hr

theorem publicBatchWrapper86_f18635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 51) = a (.wire 70 3) * a (.virt 13790) := by
  have c58299 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58300 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58301 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_12
  simp only [← c58299, ← c58300, ← c58301] at e_949_12
  have hr := e_949_12
  linear_combination hr

theorem publicBatchWrapper86_f18636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 55) = a (.wire 70 3) * a (.virt 13791) := by
  have c58302 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58303 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58304 := (publicBatchWrapper86_copies1822 a h).1
  have e_949_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_13
  simp only [← c58302, ← c58303, ← c58304] at e_949_13
  have hr := e_949_13
  linear_combination hr

theorem publicBatchWrapper86_f18637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 59) = a (.wire 70 3) * a (.virt 13792) := by
  have c58305 := (publicBatchWrapper86_copies1822 a h).2.1
  have c58306 := (publicBatchWrapper86_copies1822 a h).2.2.1
  have c58307 := (publicBatchWrapper86_copies1822 a h).2.2.2.1
  have e_949_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_14
  simp only [← c58305, ← c58306, ← c58307] at e_949_14
  have hr := e_949_14
  linear_combination hr

theorem publicBatchWrapper86_f18638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 63) = a (.wire 70 3) * a (.virt 13793) := by
  have c58308 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.1
  have c58309 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.1
  have c58310 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.1
  have e_949_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_15
  simp only [← c58308, ← c58309, ← c58310] at e_949_15
  have hr := e_949_15
  linear_combination hr

theorem publicBatchWrapper86_f18639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 67) = a (.wire 70 3) * a (.virt 13794) := by
  have c58311 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.1
  have c58312 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.1
  have c58313 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.1
  have e_949_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_16
  simp only [← c58311, ← c58312, ← c58313] at e_949_16
  have hr := e_949_16
  linear_combination hr

theorem publicBatchWrapper86_f18640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 71) = a (.wire 70 3) * a (.virt 13795) := by
  have c58314 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58315 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58316 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_17
  simp only [← c58314, ← c58315, ← c58316] at e_949_17
  have hr := e_949_17
  linear_combination hr

theorem publicBatchWrapper86_f18641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 75) = a (.wire 70 3) * a (.virt 13796) := by
  have c58317 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58318 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58319 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_18
  simp only [← c58317, ← c58318, ← c58319] at e_949_18
  have hr := e_949_18
  linear_combination hr

theorem publicBatchWrapper86_f18642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 79) = a (.wire 70 3) * a (.virt 13797) := by
  have c58320 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58321 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58322 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_19
  simp only [← c58320, ← c58321, ← c58322] at e_949_19
  have hr := e_949_19
  linear_combination hr

theorem publicBatchWrapper86_f18643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 3) = a (.wire 70 3) * a (.virt 13798) := by
  have c58323 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58324 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58325 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_0
  simp only [← c58323, ← c58324, ← c58325] at e_950_0
  have hr := e_950_0
  linear_combination hr

theorem publicBatchWrapper86_f18644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 7) = a (.wire 70 3) * a (.virt 13799) := by
  have c58326 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58327 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58328 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_1
  simp only [← c58326, ← c58327, ← c58328] at e_950_1
  have hr := e_950_1
  linear_combination hr

theorem publicBatchWrapper86_f18645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 11) = a (.wire 70 3) * a (.virt 13800) := by
  have c58329 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58330 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58331 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_2
  simp only [← c58329, ← c58330, ← c58331] at e_950_2
  have hr := e_950_2
  linear_combination hr

theorem publicBatchWrapper86_f18646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 15) = a (.wire 70 3) * a (.virt 13801) := by
  have c58332 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58333 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58334 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_3
  simp only [← c58332, ← c58333, ← c58334] at e_950_3
  have hr := e_950_3
  linear_combination hr

theorem publicBatchWrapper86_f18647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 19) = a (.wire 70 39) * a (.virt 13970) := by
  have c58335 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58336 := (publicBatchWrapper86_copies1823 a h).1
  have c58337 := (publicBatchWrapper86_copies1823 a h).2.1
  have e_950_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_4
  simp only [← c58335, ← c58336, ← c58337] at e_950_4
  have hr := e_950_4
  linear_combination hr

theorem publicBatchWrapper86_f18648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 23) = a (.wire 70 39) * a (.virt 13971) := by
  have c58338 := (publicBatchWrapper86_copies1823 a h).2.2.1
  have c58339 := (publicBatchWrapper86_copies1823 a h).2.2.2.1
  have c58340 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.1
  have e_950_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_5
  simp only [← c58338, ← c58339, ← c58340] at e_950_5
  have hr := e_950_5
  linear_combination hr

theorem publicBatchWrapper86_f18649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 27) = a (.wire 70 39) * a (.virt 13972) := by
  have c58341 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.1
  have c58342 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.1
  have c58343 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.1
  have e_950_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_6
  simp only [← c58341, ← c58342, ← c58343] at e_950_6
  have hr := e_950_6
  linear_combination hr

theorem publicBatchWrapper86_f18650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 31) = a (.wire 70 39) * a (.virt 13973) := by
  have c58344 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.1
  have c58345 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.1
  have c58346 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_950_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_7
  simp only [← c58344, ← c58345, ← c58346] at e_950_7
  have hr := e_950_7
  linear_combination hr

theorem publicBatchWrapper86_f18651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 35) = a (.wire 70 39) * a (.virt 13974) := by
  have c58347 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58348 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58349 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_8
  simp only [← c58347, ← c58348, ← c58349] at e_950_8
  have hr := e_950_8
  linear_combination hr

theorem publicBatchWrapper86_f18652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 39) = a (.wire 70 39) * a (.virt 13975) := by
  have c58350 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58351 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58352 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_9
  simp only [← c58350, ← c58351, ← c58352] at e_950_9
  have hr := e_950_9
  linear_combination hr

theorem publicBatchWrapper86_f18653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 43) = a (.wire 70 39) * a (.virt 13976) := by
  have c58353 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58354 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58355 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_10
  simp only [← c58353, ← c58354, ← c58355] at e_950_10
  have hr := e_950_10
  linear_combination hr

theorem publicBatchWrapper86_f18654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 47) = a (.wire 70 39) * a (.virt 13977) := by
  have c58356 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58357 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58358 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_11
  simp only [← c58356, ← c58357, ← c58358] at e_950_11
  have hr := e_950_11
  linear_combination hr

theorem publicBatchWrapper86_f18655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 51) = a (.wire 70 39) * a (.virt 13978) := by
  have c58359 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58360 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58361 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_12
  simp only [← c58359, ← c58360, ← c58361] at e_950_12
  have hr := e_950_12
  linear_combination hr

theorem publicBatchWrapper86_f18656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 55) = a (.wire 70 39) * a (.virt 13979) := by
  have c58362 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58363 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58364 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_13
  simp only [← c58362, ← c58363, ← c58364] at e_950_13
  have hr := e_950_13
  linear_combination hr

theorem publicBatchWrapper86_f18657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 59) = a (.wire 70 39) * a (.virt 13980) := by
  have c58365 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58366 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58367 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_950_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_14
  simp only [← c58365, ← c58366, ← c58367] at e_950_14
  have hr := e_950_14
  linear_combination hr

theorem publicBatchWrapper86_f18658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 63) = a (.wire 70 39) * a (.virt 13981) := by
  have c58368 := (publicBatchWrapper86_copies1824 a h).1
  have c58369 := (publicBatchWrapper86_copies1824 a h).2.1
  have c58370 := (publicBatchWrapper86_copies1824 a h).2.2.1
  have e_950_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_15
  simp only [← c58368, ← c58369, ← c58370] at e_950_15
  have hr := e_950_15
  linear_combination hr

theorem publicBatchWrapper86_f18659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 67) = a (.wire 70 39) * a (.virt 13982) := by
  have c58371 := (publicBatchWrapper86_copies1824 a h).2.2.2.1
  have c58372 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.1
  have c58373 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.1
  have e_950_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_16
  simp only [← c58371, ← c58372, ← c58373] at e_950_16
  have hr := e_950_16
  linear_combination hr

theorem publicBatchWrapper86_f18660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 71) = a (.wire 70 39) * a (.virt 13983) := by
  have c58374 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.1
  have c58375 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.1
  have c58376 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.1
  have e_950_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_17
  simp only [← c58374, ← c58375, ← c58376] at e_950_17
  have hr := e_950_17
  linear_combination hr

theorem publicBatchWrapper86_f18661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 75) = a (.wire 70 39) * a (.virt 13984) := by
  have c58377 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.1
  have c58378 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58379 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_18
  simp only [← c58377, ← c58378, ← c58379] at e_950_18
  have hr := e_950_18
  linear_combination hr

theorem publicBatchWrapper86_f18662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 79) = a (.wire 70 39) * a (.virt 13985) := by
  have c58380 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58381 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58382 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_19
  simp only [← c58380, ← c58381, ← c58382] at e_950_19
  have hr := e_950_19
  linear_combination hr

theorem publicBatchWrapper86_f18663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 3) = a (.wire 70 39) * a (.virt 13986) := by
  have c58383 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58384 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58385 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_0
  simp only [← c58383, ← c58384, ← c58385] at e_951_0
  have hr := e_951_0
  linear_combination hr

theorem publicBatchWrapper86_f18664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 7) = a (.wire 70 39) * a (.virt 13987) := by
  have c58386 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58387 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58388 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_1
  simp only [← c58386, ← c58387, ← c58388] at e_951_1
  have hr := e_951_1
  linear_combination hr

theorem publicBatchWrapper86_f18665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 11) = a (.wire 70 39) * a (.virt 13988) := by
  have c58389 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58390 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58391 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_2
  simp only [← c58389, ← c58390, ← c58391] at e_951_2
  have hr := e_951_2
  linear_combination hr

theorem publicBatchWrapper86_f18666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 15) = a (.wire 70 39) * a (.virt 13989) := by
  have c58392 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58393 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58394 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_3
  simp only [← c58392, ← c58393, ← c58394] at e_951_3
  have hr := e_951_3
  linear_combination hr

theorem publicBatchWrapper86_f18667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 19) = a (.wire 70 39) * a (.virt 13990) := by
  have c58395 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58396 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58397 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_4
  simp only [← c58395, ← c58396, ← c58397] at e_951_4
  have hr := e_951_4
  linear_combination hr

theorem publicBatchWrapper86_f18668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 23) = a (.wire 70 39) * a (.virt 13991) := by
  have c58398 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58399 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58400 := (publicBatchWrapper86_copies1825 a h).1
  have e_951_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_5
  simp only [← c58398, ← c58399, ← c58400] at e_951_5
  have hr := e_951_5
  linear_combination hr

theorem publicBatchWrapper86_f18669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 27) = a (.wire 70 39) * a (.virt 13992) := by
  have c58401 := (publicBatchWrapper86_copies1825 a h).2.1
  have c58402 := (publicBatchWrapper86_copies1825 a h).2.2.1
  have c58403 := (publicBatchWrapper86_copies1825 a h).2.2.2.1
  have e_951_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_6
  simp only [← c58401, ← c58402, ← c58403] at e_951_6
  have hr := e_951_6
  linear_combination hr

theorem publicBatchWrapper86_f18670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 31) = a (.wire 70 39) * a (.virt 13993) := by
  have c58404 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.1
  have c58405 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.1
  have c58406 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.1
  have e_951_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_7
  simp only [← c58404, ← c58405, ← c58406] at e_951_7
  have hr := e_951_7
  linear_combination hr

theorem publicBatchWrapper86_f18671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 35) = a (.wire 70 39) * a (.virt 13994) := by
  have c58407 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.1
  have c58408 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.1
  have c58409 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.1
  have e_951_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_8
  simp only [← c58407, ← c58408, ← c58409] at e_951_8
  have hr := e_951_8
  linear_combination hr

theorem publicBatchWrapper86_f18672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 39) = a (.wire 70 39) * a (.virt 13995) := by
  have c58410 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58411 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58412 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_9
  simp only [← c58410, ← c58411, ← c58412] at e_951_9
  have hr := e_951_9
  linear_combination hr

theorem publicBatchWrapper86_f18673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 43) = a (.wire 70 39) * a (.virt 13996) := by
  have c58413 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58414 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58415 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_10
  simp only [← c58413, ← c58414, ← c58415] at e_951_10
  have hr := e_951_10
  linear_combination hr

theorem publicBatchWrapper86_f18674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 47) = a (.wire 70 39) * a (.virt 13997) := by
  have c58416 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58417 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58418 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_11
  simp only [← c58416, ← c58417, ← c58418] at e_951_11
  have hr := e_951_11
  linear_combination hr

theorem publicBatchWrapper86_f18675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 51) = a (.wire 70 39) * a (.virt 13998) := by
  have c58419 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58420 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58421 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_12
  simp only [← c58419, ← c58420, ← c58421] at e_951_12
  have hr := e_951_12
  linear_combination hr

theorem publicBatchWrapper86_f18676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 55) = a (.wire 70 39) * a (.virt 13999) := by
  have c58422 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58423 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58424 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_13
  simp only [← c58422, ← c58423, ← c58424] at e_951_13
  have hr := e_951_13
  linear_combination hr

theorem publicBatchWrapper86_f18677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 59) = a (.wire 70 39) * a (.virt 14000) := by
  have c58425 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58426 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58427 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_14
  simp only [← c58425, ← c58426, ← c58427] at e_951_14
  have hr := e_951_14
  linear_combination hr

theorem publicBatchWrapper86_f18678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 63) = a (.wire 70 39) * a (.virt 14001) := by
  have c58428 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58429 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58430 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_15
  simp only [← c58428, ← c58429, ← c58430] at e_951_15
  have hr := e_951_15
  linear_combination hr

theorem publicBatchWrapper86_f18679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 67) = a (.wire 70 75) * a (.virt 14170) := by
  have c58431 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58432 := (publicBatchWrapper86_copies1826 a h).1
  have c58433 := (publicBatchWrapper86_copies1826 a h).2.1
  have e_951_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_16
  simp only [← c58431, ← c58432, ← c58433] at e_951_16
  have hr := e_951_16
  linear_combination hr

theorem publicBatchWrapper86_f18680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 71) = a (.wire 70 75) * a (.virt 14171) := by
  have c58434 := (publicBatchWrapper86_copies1826 a h).2.2.1
  have c58435 := (publicBatchWrapper86_copies1826 a h).2.2.2.1
  have c58436 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.1
  have e_951_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_17
  simp only [← c58434, ← c58435, ← c58436] at e_951_17
  have hr := e_951_17
  linear_combination hr

theorem publicBatchWrapper86_f18681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 75) = a (.wire 70 75) * a (.virt 14172) := by
  have c58437 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.1
  have c58438 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.1
  have c58439 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.1
  have e_951_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_18
  simp only [← c58437, ← c58438, ← c58439] at e_951_18
  have hr := e_951_18
  linear_combination hr

theorem publicBatchWrapper86_f18682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 79) = a (.wire 70 75) * a (.virt 14173) := by
  have c58440 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.1
  have c58441 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.1
  have c58442 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_951_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_19
  simp only [← c58440, ← c58441, ← c58442] at e_951_19
  have hr := e_951_19
  linear_combination hr

theorem publicBatchWrapper86_f18683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 3) = a (.wire 70 75) * a (.virt 14174) := by
  have c58443 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58444 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58445 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_0
  simp only [← c58443, ← c58444, ← c58445] at e_952_0
  have hr := e_952_0
  linear_combination hr

theorem publicBatchWrapper86_f18684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 7) = a (.wire 70 75) * a (.virt 14175) := by
  have c58446 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58447 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58448 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_1
  simp only [← c58446, ← c58447, ← c58448] at e_952_1
  have hr := e_952_1
  linear_combination hr

theorem publicBatchWrapper86_f18685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 11) = a (.wire 70 75) * a (.virt 14176) := by
  have c58449 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58450 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58451 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_2
  simp only [← c58449, ← c58450, ← c58451] at e_952_2
  have hr := e_952_2
  linear_combination hr

theorem publicBatchWrapper86_f18686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 15) = a (.wire 70 75) * a (.virt 14177) := by
  have c58452 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58453 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58454 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_3
  simp only [← c58452, ← c58453, ← c58454] at e_952_3
  have hr := e_952_3
  linear_combination hr

theorem publicBatchWrapper86_f18687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 19) = a (.wire 70 75) * a (.virt 14178) := by
  have c58455 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58456 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58457 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_4
  simp only [← c58455, ← c58456, ← c58457] at e_952_4
  have hr := e_952_4
  linear_combination hr

theorem publicBatchWrapper86_f18688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 23) = a (.wire 70 75) * a (.virt 14179) := by
  have c58458 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58459 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58460 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_5
  simp only [← c58458, ← c58459, ← c58460] at e_952_5
  have hr := e_952_5
  linear_combination hr

theorem publicBatchWrapper86_f18689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 27) = a (.wire 70 75) * a (.virt 14180) := by
  have c58461 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58462 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58463 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_952_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_6
  simp only [← c58461, ← c58462, ← c58463] at e_952_6
  have hr := e_952_6
  linear_combination hr

theorem publicBatchWrapper86_f18690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 31) = a (.wire 70 75) * a (.virt 14181) := by
  have c58464 := (publicBatchWrapper86_copies1827 a h).1
  have c58465 := (publicBatchWrapper86_copies1827 a h).2.1
  have c58466 := (publicBatchWrapper86_copies1827 a h).2.2.1
  have e_952_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_7
  simp only [← c58464, ← c58465, ← c58466] at e_952_7
  have hr := e_952_7
  linear_combination hr

theorem publicBatchWrapper86_f18691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 35) = a (.wire 70 75) * a (.virt 14182) := by
  have c58467 := (publicBatchWrapper86_copies1827 a h).2.2.2.1
  have c58468 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.1
  have c58469 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.1
  have e_952_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_8
  simp only [← c58467, ← c58468, ← c58469] at e_952_8
  have hr := e_952_8
  linear_combination hr

theorem publicBatchWrapper86_f18692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 39) = a (.wire 70 75) * a (.virt 14183) := by
  have c58470 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.1
  have c58471 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.1
  have c58472 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.1
  have e_952_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_9
  simp only [← c58470, ← c58471, ← c58472] at e_952_9
  have hr := e_952_9
  linear_combination hr

theorem publicBatchWrapper86_f18693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 43) = a (.wire 70 75) * a (.virt 14184) := by
  have c58473 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.1
  have c58474 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58475 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_10
  simp only [← c58473, ← c58474, ← c58475] at e_952_10
  have hr := e_952_10
  linear_combination hr

theorem publicBatchWrapper86_f18694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 47) = a (.wire 70 75) * a (.virt 14185) := by
  have c58476 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58477 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58478 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_11
  simp only [← c58476, ← c58477, ← c58478] at e_952_11
  have hr := e_952_11
  linear_combination hr

theorem publicBatchWrapper86_f18695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 51) = a (.wire 70 75) * a (.virt 14186) := by
  have c58479 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58480 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58481 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_12
  simp only [← c58479, ← c58480, ← c58481] at e_952_12
  have hr := e_952_12
  linear_combination hr

theorem publicBatchWrapper86_f18696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 55) = a (.wire 70 75) * a (.virt 14187) := by
  have c58482 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58483 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58484 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_13
  simp only [← c58482, ← c58483, ← c58484] at e_952_13
  have hr := e_952_13
  linear_combination hr

theorem publicBatchWrapper86_f18697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 59) = a (.wire 70 75) * a (.virt 14188) := by
  have c58485 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58486 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58487 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_14
  simp only [← c58485, ← c58486, ← c58487] at e_952_14
  have hr := e_952_14
  linear_combination hr

theorem publicBatchWrapper86_f18698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 63) = a (.wire 70 75) * a (.virt 14189) := by
  have c58488 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58489 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58490 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_15
  simp only [← c58488, ← c58489, ← c58490] at e_952_15
  have hr := e_952_15
  linear_combination hr

theorem publicBatchWrapper86_f18699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 67) = a (.wire 70 75) * a (.virt 14190) := by
  have c58491 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58492 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58493 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_16
  simp only [← c58491, ← c58492, ← c58493] at e_952_16
  have hr := e_952_16
  linear_combination hr

theorem publicBatchWrapper86_f18700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 71) = a (.wire 70 75) * a (.virt 14191) := by
  have c58494 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58495 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58496 := (publicBatchWrapper86_copies1828 a h).1
  have e_952_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_17
  simp only [← c58494, ← c58495, ← c58496] at e_952_17
  have hr := e_952_17
  linear_combination hr

theorem publicBatchWrapper86_f18701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 75) = a (.wire 70 75) * a (.virt 14192) := by
  have c58497 := (publicBatchWrapper86_copies1828 a h).2.1
  have c58498 := (publicBatchWrapper86_copies1828 a h).2.2.1
  have c58499 := (publicBatchWrapper86_copies1828 a h).2.2.2.1
  have e_952_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_18
  simp only [← c58497, ← c58498, ← c58499] at e_952_18
  have hr := e_952_18
  linear_combination hr

theorem publicBatchWrapper86_f18702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 79) = a (.wire 70 75) * a (.virt 14193) := by
  have c58500 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.1
  have c58501 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.1
  have c58502 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.1
  have e_952_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_19
  simp only [← c58500, ← c58501, ← c58502] at e_952_19
  have hr := e_952_19
  linear_combination hr

theorem publicBatchWrapper86_f18703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 3) = a (.wire 70 75) * a (.virt 14194) := by
  have c58503 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.1
  have c58504 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.1
  have c58505 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.1
  have e_953_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_0
  simp only [← c58503, ← c58504, ← c58505] at e_953_0
  have hr := e_953_0
  linear_combination hr

theorem publicBatchWrapper86_f18704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 7) = a (.wire 70 75) * a (.virt 14195) := by
  have c58506 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58507 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58508 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_1
  simp only [← c58506, ← c58507, ← c58508] at e_953_1
  have hr := e_953_1
  linear_combination hr

theorem publicBatchWrapper86_f18705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 11) = a (.wire 70 75) * a (.virt 14196) := by
  have c58509 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58510 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58511 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_2
  simp only [← c58509, ← c58510, ← c58511] at e_953_2
  have hr := e_953_2
  linear_combination hr

theorem publicBatchWrapper86_f18706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 15) = a (.wire 70 75) * a (.virt 14197) := by
  have c58512 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58513 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58514 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_3
  simp only [← c58512, ← c58513, ← c58514] at e_953_3
  have hr := e_953_3
  linear_combination hr

theorem publicBatchWrapper86_f18707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 19) = a (.wire 70 75) * a (.virt 14198) := by
  have c58515 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58516 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58517 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_4
  simp only [← c58515, ← c58516, ← c58517] at e_953_4
  have hr := e_953_4
  linear_combination hr

theorem publicBatchWrapper86_f18708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 23) = a (.wire 70 75) * a (.virt 14199) := by
  have c58518 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58519 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58520 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_5
  simp only [← c58518, ← c58519, ← c58520] at e_953_5
  have hr := e_953_5
  linear_combination hr

theorem publicBatchWrapper86_f18709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 27) = a (.wire 70 75) * a (.virt 14200) := by
  have c58521 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58522 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58523 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_6
  simp only [← c58521, ← c58522, ← c58523] at e_953_6
  have hr := e_953_6
  linear_combination hr

theorem publicBatchWrapper86_f18710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 31) = a (.wire 70 75) * a (.virt 14201) := by
  have c58524 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58525 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58526 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_7
  simp only [← c58524, ← c58525, ← c58526] at e_953_7
  have hr := e_953_7
  linear_combination hr

end Plonky2Spec.Generated
