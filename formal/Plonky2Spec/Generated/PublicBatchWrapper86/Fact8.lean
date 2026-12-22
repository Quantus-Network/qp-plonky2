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

theorem publicBatchWrapper86_f7711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 35) = a (.wire 39 79) * a (.virt 7861) := by
  have c25527 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25528 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25529 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_8
  simp only [← c25527, ← c25528, ← c25529] at e_403_8
  have hr := e_403_8
  linear_combination hr

theorem publicBatchWrapper86_f7712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 39) = a (.wire 39 79) * a (.virt 7862) := by
  have c25530 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25531 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25532 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_9
  simp only [← c25530, ← c25531, ← c25532] at e_403_9
  have hr := e_403_9
  linear_combination hr

theorem publicBatchWrapper86_f7713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 43) = a (.wire 39 79) * a (.virt 7863) := by
  have c25533 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25534 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25535 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_403_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_10
  simp only [← c25533, ← c25534, ← c25535] at e_403_10
  have hr := e_403_10
  linear_combination hr

theorem publicBatchWrapper86_f7714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 47) = a (.wire 39 79) * a (.virt 7864) := by
  have c25536 := (publicBatchWrapper86_copies798 a h).1
  have c25537 := (publicBatchWrapper86_copies798 a h).2.1
  have c25538 := (publicBatchWrapper86_copies798 a h).2.2.1
  have e_403_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_11
  simp only [← c25536, ← c25537, ← c25538] at e_403_11
  have hr := e_403_11
  linear_combination hr

theorem publicBatchWrapper86_f7715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 51) = a (.wire 39 79) * a (.virt 7866) := by
  have c25539 := (publicBatchWrapper86_copies798 a h).2.2.2.1
  have c25540 := (publicBatchWrapper86_copies798 a h).2.2.2.2.1
  have c25541 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.1
  have e_403_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_12
  simp only [← c25539, ← c25540, ← c25541] at e_403_12
  have hr := e_403_12
  linear_combination hr

theorem publicBatchWrapper86_f7716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 55) = a (.wire 39 79) * a (.virt 7867) := by
  have c25542 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.1
  have c25543 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.1
  have c25544 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.1
  have e_403_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_13
  simp only [← c25542, ← c25543, ← c25544] at e_403_13
  have hr := e_403_13
  linear_combination hr

theorem publicBatchWrapper86_f7717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 59) = a (.wire 39 79) * a (.virt 7868) := by
  have c25545 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.1
  have c25546 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25547 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_14
  simp only [← c25545, ← c25546, ← c25547] at e_403_14
  have hr := e_403_14
  linear_combination hr

theorem publicBatchWrapper86_f7718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 63) = a (.wire 39 79) * a (.virt 7869) := by
  have c25548 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25549 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25550 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_15
  simp only [← c25548, ← c25549, ← c25550] at e_403_15
  have hr := e_403_15
  linear_combination hr

theorem publicBatchWrapper86_f7719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 67) = a (.wire 39 79) * a (.virt 7871) := by
  have c25551 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25552 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25553 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_16
  simp only [← c25551, ← c25552, ← c25553] at e_403_16
  have hr := e_403_16
  linear_combination hr

theorem publicBatchWrapper86_f7720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 71) = a (.wire 39 79) * a (.virt 7872) := by
  have c25554 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25555 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25556 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_17
  simp only [← c25554, ← c25555, ← c25556] at e_403_17
  have hr := e_403_17
  linear_combination hr

theorem publicBatchWrapper86_f7721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 75) = a (.wire 39 79) * a (.virt 7873) := by
  have c25557 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25558 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25559 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_18
  simp only [← c25557, ← c25558, ← c25559] at e_403_18
  have hr := e_403_18
  linear_combination hr

theorem publicBatchWrapper86_f7722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 79) = a (.wire 39 79) * a (.virt 7874) := by
  have c25560 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25561 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25562 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_19
  simp only [← c25560, ← c25561, ← c25562] at e_403_19
  have hr := e_403_19
  linear_combination hr

theorem publicBatchWrapper86_f7723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 3) = a (.wire 39 79) * a (.virt 7876) := by
  have c25563 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25564 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25565 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_0
  simp only [← c25563, ← c25564, ← c25565] at e_404_0
  have hr := e_404_0
  linear_combination hr

theorem publicBatchWrapper86_f7724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 7) = a (.wire 39 79) * a (.virt 7877) := by
  have c25566 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25567 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25568 := (publicBatchWrapper86_copies799 a h).1
  have e_404_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_1
  simp only [← c25566, ← c25567, ← c25568] at e_404_1
  have hr := e_404_1
  linear_combination hr

theorem publicBatchWrapper86_f7725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 11) = a (.wire 39 79) * a (.virt 7878) := by
  have c25569 := (publicBatchWrapper86_copies799 a h).2.1
  have c25570 := (publicBatchWrapper86_copies799 a h).2.2.1
  have c25571 := (publicBatchWrapper86_copies799 a h).2.2.2.1
  have e_404_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_2
  simp only [← c25569, ← c25570, ← c25571] at e_404_2
  have hr := e_404_2
  linear_combination hr

theorem publicBatchWrapper86_f7726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 15) = a (.wire 39 79) * a (.virt 7879) := by
  have c25572 := (publicBatchWrapper86_copies799 a h).2.2.2.2.1
  have c25573 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.1
  have c25574 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.1
  have e_404_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_3
  simp only [← c25572, ← c25573, ← c25574] at e_404_3
  have hr := e_404_3
  linear_combination hr

theorem publicBatchWrapper86_f7727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 19) = a (.wire 39 79) * a (.virt 7881) := by
  have c25575 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.1
  have c25576 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.1
  have c25577 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.1
  have e_404_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_4
  simp only [← c25575, ← c25576, ← c25577] at e_404_4
  have hr := e_404_4
  linear_combination hr

theorem publicBatchWrapper86_f7728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 23) = a (.wire 39 79) * a (.virt 7882) := by
  have c25578 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25579 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25580 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_5
  simp only [← c25578, ← c25579, ← c25580] at e_404_5
  have hr := e_404_5
  linear_combination hr

theorem publicBatchWrapper86_f7729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 27) = a (.wire 39 79) * a (.virt 7883) := by
  have c25581 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25582 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25583 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_6
  simp only [← c25581, ← c25582, ← c25583] at e_404_6
  have hr := e_404_6
  linear_combination hr

theorem publicBatchWrapper86_f7730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 31) = a (.wire 39 79) * a (.virt 7884) := by
  have c25584 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25585 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25586 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_7
  simp only [← c25584, ← c25585, ← c25586] at e_404_7
  have hr := e_404_7
  linear_combination hr

theorem publicBatchWrapper86_f7731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 35) = a (.wire 39 79) * a (.virt 7886) := by
  have c25587 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25588 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25589 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_8
  simp only [← c25587, ← c25588, ← c25589] at e_404_8
  have hr := e_404_8
  linear_combination hr

theorem publicBatchWrapper86_f7732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 39) = a (.wire 39 79) * a (.virt 7887) := by
  have c25590 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25591 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25592 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_9
  simp only [← c25590, ← c25591, ← c25592] at e_404_9
  have hr := e_404_9
  linear_combination hr

theorem publicBatchWrapper86_f7733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 43) = a (.wire 39 79) * a (.virt 7888) := by
  have c25593 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25594 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25595 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_10
  simp only [← c25593, ← c25594, ← c25595] at e_404_10
  have hr := e_404_10
  linear_combination hr

theorem publicBatchWrapper86_f7734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 47) = a (.wire 39 79) * a (.virt 7889) := by
  have c25596 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25597 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25598 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_11
  simp only [← c25596, ← c25597, ← c25598] at e_404_11
  have hr := e_404_11
  linear_combination hr

theorem publicBatchWrapper86_f7735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 51) = a (.wire 39 79) * a (.virt 7891) := by
  have c25599 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25600 := (publicBatchWrapper86_copies800 a h).1
  have c25601 := (publicBatchWrapper86_copies800 a h).2.1
  have e_404_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_12
  simp only [← c25599, ← c25600, ← c25601] at e_404_12
  have hr := e_404_12
  linear_combination hr

theorem publicBatchWrapper86_f7736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 55) = a (.wire 39 79) * a (.virt 7892) := by
  have c25602 := (publicBatchWrapper86_copies800 a h).2.2.1
  have c25603 := (publicBatchWrapper86_copies800 a h).2.2.2.1
  have c25604 := (publicBatchWrapper86_copies800 a h).2.2.2.2.1
  have e_404_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_13
  simp only [← c25602, ← c25603, ← c25604] at e_404_13
  have hr := e_404_13
  linear_combination hr

theorem publicBatchWrapper86_f7737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 59) = a (.wire 39 79) * a (.virt 7893) := by
  have c25605 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.1
  have c25606 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.1
  have c25607 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.1
  have e_404_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_14
  simp only [← c25605, ← c25606, ← c25607] at e_404_14
  have hr := e_404_14
  linear_combination hr

theorem publicBatchWrapper86_f7738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 63) = a (.wire 39 79) * a (.virt 7894) := by
  have c25608 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.1
  have c25609 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.1
  have c25610 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_404_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_15
  simp only [← c25608, ← c25609, ← c25610] at e_404_15
  have hr := e_404_15
  linear_combination hr

theorem publicBatchWrapper86_f7739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 67) = a (.wire 39 79) * a (.virt 7896) := by
  have c25611 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25612 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25613 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_16
  simp only [← c25611, ← c25612, ← c25613] at e_404_16
  have hr := e_404_16
  linear_combination hr

theorem publicBatchWrapper86_f7740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 71) = a (.wire 39 79) * a (.virt 7897) := by
  have c25614 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25615 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25616 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_17
  simp only [← c25614, ← c25615, ← c25616] at e_404_17
  have hr := e_404_17
  linear_combination hr

theorem publicBatchWrapper86_f7741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 75) = a (.wire 39 79) * a (.virt 7898) := by
  have c25617 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25618 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25619 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_18
  simp only [← c25617, ← c25618, ← c25619] at e_404_18
  have hr := e_404_18
  linear_combination hr

theorem publicBatchWrapper86_f7742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 79) = a (.wire 39 79) * a (.virt 7899) := by
  have c25620 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25621 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25622 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_19
  simp only [← c25620, ← c25621, ← c25622] at e_404_19
  have hr := e_404_19
  linear_combination hr

theorem publicBatchWrapper86_f7743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 3) = a (.wire 39 79) * a (.virt 7901) := by
  have c25623 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25624 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25625 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_0
  simp only [← c25623, ← c25624, ← c25625] at e_405_0
  have hr := e_405_0
  linear_combination hr

theorem publicBatchWrapper86_f7744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 7) = a (.wire 39 79) * a (.virt 7902) := by
  have c25626 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25627 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25628 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_1
  simp only [← c25626, ← c25627, ← c25628] at e_405_1
  have hr := e_405_1
  linear_combination hr

theorem publicBatchWrapper86_f7745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 11) = a (.wire 39 79) * a (.virt 7903) := by
  have c25629 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25630 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25631 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_405_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_2
  simp only [← c25629, ← c25630, ← c25631] at e_405_2
  have hr := e_405_2
  linear_combination hr

theorem publicBatchWrapper86_f7746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 15) = a (.wire 39 79) * a (.virt 7904) := by
  have c25632 := (publicBatchWrapper86_copies801 a h).1
  have c25633 := (publicBatchWrapper86_copies801 a h).2.1
  have c25634 := (publicBatchWrapper86_copies801 a h).2.2.1
  have e_405_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_3
  simp only [← c25632, ← c25633, ← c25634] at e_405_3
  have hr := e_405_3
  linear_combination hr

theorem publicBatchWrapper86_f7747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 19) = a (.wire 39 79) * a (.virt 7906) := by
  have c25635 := (publicBatchWrapper86_copies801 a h).2.2.2.1
  have c25636 := (publicBatchWrapper86_copies801 a h).2.2.2.2.1
  have c25637 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.1
  have e_405_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_4
  simp only [← c25635, ← c25636, ← c25637] at e_405_4
  have hr := e_405_4
  linear_combination hr

theorem publicBatchWrapper86_f7748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 23) = a (.wire 39 79) * a (.virt 7907) := by
  have c25638 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.1
  have c25639 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.1
  have c25640 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.1
  have e_405_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_5
  simp only [← c25638, ← c25639, ← c25640] at e_405_5
  have hr := e_405_5
  linear_combination hr

theorem publicBatchWrapper86_f7749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 27) = a (.wire 39 79) * a (.virt 7908) := by
  have c25641 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.1
  have c25642 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25643 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_6
  simp only [← c25641, ← c25642, ← c25643] at e_405_6
  have hr := e_405_6
  linear_combination hr

theorem publicBatchWrapper86_f7750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 31) = a (.wire 39 79) * a (.virt 7909) := by
  have c25644 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25645 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25646 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_7
  simp only [← c25644, ← c25645, ← c25646] at e_405_7
  have hr := e_405_7
  linear_combination hr

theorem publicBatchWrapper86_f7751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 35) = a (.wire 39 79) * a (.virt 7911) := by
  have c25647 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25648 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25649 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_8
  simp only [← c25647, ← c25648, ← c25649] at e_405_8
  have hr := e_405_8
  linear_combination hr

theorem publicBatchWrapper86_f7752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 39) = a (.wire 39 79) * a (.virt 7912) := by
  have c25650 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25651 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25652 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_9
  simp only [← c25650, ← c25651, ← c25652] at e_405_9
  have hr := e_405_9
  linear_combination hr

theorem publicBatchWrapper86_f7753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 43) = a (.wire 39 79) * a (.virt 7913) := by
  have c25653 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25654 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25655 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_10
  simp only [← c25653, ← c25654, ← c25655] at e_405_10
  have hr := e_405_10
  linear_combination hr

theorem publicBatchWrapper86_f7754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 47) = a (.wire 39 79) * a (.virt 7914) := by
  have c25656 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25657 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25658 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_11
  simp only [← c25656, ← c25657, ← c25658] at e_405_11
  have hr := e_405_11
  linear_combination hr

theorem publicBatchWrapper86_f7755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 51) = a (.wire 39 79) * a (.virt 7916) := by
  have c25659 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25660 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25661 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_12
  simp only [← c25659, ← c25660, ← c25661] at e_405_12
  have hr := e_405_12
  linear_combination hr

theorem publicBatchWrapper86_f7756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 55) = a (.wire 39 79) * a (.virt 7917) := by
  have c25662 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25663 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25664 := (publicBatchWrapper86_copies802 a h).1
  have e_405_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_13
  simp only [← c25662, ← c25663, ← c25664] at e_405_13
  have hr := e_405_13
  linear_combination hr

theorem publicBatchWrapper86_f7757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 59) = a (.wire 39 79) * a (.virt 7918) := by
  have c25665 := (publicBatchWrapper86_copies802 a h).2.1
  have c25666 := (publicBatchWrapper86_copies802 a h).2.2.1
  have c25667 := (publicBatchWrapper86_copies802 a h).2.2.2.1
  have e_405_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_14
  simp only [← c25665, ← c25666, ← c25667] at e_405_14
  have hr := e_405_14
  linear_combination hr

theorem publicBatchWrapper86_f7758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 63) = a (.wire 39 79) * a (.virt 7919) := by
  have c25668 := (publicBatchWrapper86_copies802 a h).2.2.2.2.1
  have c25669 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.1
  have c25670 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.1
  have e_405_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_15
  simp only [← c25668, ← c25669, ← c25670] at e_405_15
  have hr := e_405_15
  linear_combination hr

theorem publicBatchWrapper86_f7759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 67) = a (.wire 39 79) * a (.virt 7921) := by
  have c25671 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.1
  have c25672 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.1
  have c25673 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.1
  have e_405_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_16
  simp only [← c25671, ← c25672, ← c25673] at e_405_16
  have hr := e_405_16
  linear_combination hr

theorem publicBatchWrapper86_f7760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 71) = a (.wire 39 79) * a (.virt 7922) := by
  have c25674 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25675 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25676 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_17
  simp only [← c25674, ← c25675, ← c25676] at e_405_17
  have hr := e_405_17
  linear_combination hr

theorem publicBatchWrapper86_f7761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 75) = a (.wire 39 79) * a (.virt 7923) := by
  have c25677 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25678 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25679 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_18
  simp only [← c25677, ← c25678, ← c25679] at e_405_18
  have hr := e_405_18
  linear_combination hr

theorem publicBatchWrapper86_f7762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 79) = a (.wire 39 79) * a (.virt 7924) := by
  have c25680 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25681 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25682 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_19
  simp only [← c25680, ← c25681, ← c25682] at e_405_19
  have hr := e_405_19
  linear_combination hr

theorem publicBatchWrapper86_f7763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 3) = a (.wire 39 79) * a (.virt 7926) := by
  have c25683 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25684 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25685 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_0
  simp only [← c25683, ← c25684, ← c25685] at e_406_0
  have hr := e_406_0
  linear_combination hr

theorem publicBatchWrapper86_f7764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 7) = a (.wire 39 79) * a (.virt 7927) := by
  have c25686 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25687 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25688 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_1
  simp only [← c25686, ← c25687, ← c25688] at e_406_1
  have hr := e_406_1
  linear_combination hr

theorem publicBatchWrapper86_f7765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 11) = a (.wire 39 79) * a (.virt 7928) := by
  have c25689 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25690 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25691 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_2
  simp only [← c25689, ← c25690, ← c25691] at e_406_2
  have hr := e_406_2
  linear_combination hr

theorem publicBatchWrapper86_f7766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 15) = a (.wire 39 79) * a (.virt 7929) := by
  have c25692 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25693 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25694 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_3
  simp only [← c25692, ← c25693, ← c25694] at e_406_3
  have hr := e_406_3
  linear_combination hr

theorem publicBatchWrapper86_f7767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 19) = a (.wire 39 79) * a (.virt 7931) := by
  have c25695 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25696 := (publicBatchWrapper86_copies803 a h).1
  have c25697 := (publicBatchWrapper86_copies803 a h).2.1
  have e_406_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_4
  simp only [← c25695, ← c25696, ← c25697] at e_406_4
  have hr := e_406_4
  linear_combination hr

theorem publicBatchWrapper86_f7768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 23) = a (.wire 39 79) * a (.virt 7932) := by
  have c25698 := (publicBatchWrapper86_copies803 a h).2.2.1
  have c25699 := (publicBatchWrapper86_copies803 a h).2.2.2.1
  have c25700 := (publicBatchWrapper86_copies803 a h).2.2.2.2.1
  have e_406_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_5
  simp only [← c25698, ← c25699, ← c25700] at e_406_5
  have hr := e_406_5
  linear_combination hr

theorem publicBatchWrapper86_f7769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 27) = a (.wire 39 79) * a (.virt 7933) := by
  have c25701 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.1
  have c25702 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.1
  have c25703 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.1
  have e_406_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_6
  simp only [← c25701, ← c25702, ← c25703] at e_406_6
  have hr := e_406_6
  linear_combination hr

theorem publicBatchWrapper86_f7770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 31) = a (.wire 39 79) * a (.virt 7934) := by
  have c25704 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.1
  have c25705 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.1
  have c25706 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_406_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_7
  simp only [← c25704, ← c25705, ← c25706] at e_406_7
  have hr := e_406_7
  linear_combination hr

theorem publicBatchWrapper86_f7771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 35) = a (.wire 39 79) * a (.virt 7936) := by
  have c25707 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25708 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25709 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_8
  simp only [← c25707, ← c25708, ← c25709] at e_406_8
  have hr := e_406_8
  linear_combination hr

theorem publicBatchWrapper86_f7772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 39) = a (.wire 39 79) * a (.virt 7937) := by
  have c25710 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25711 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25712 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_9
  simp only [← c25710, ← c25711, ← c25712] at e_406_9
  have hr := e_406_9
  linear_combination hr

theorem publicBatchWrapper86_f7773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 43) = a (.wire 39 79) * a (.virt 7938) := by
  have c25713 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25714 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25715 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_10
  simp only [← c25713, ← c25714, ← c25715] at e_406_10
  have hr := e_406_10
  linear_combination hr

theorem publicBatchWrapper86_f7774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 47) = a (.wire 39 79) * a (.virt 7939) := by
  have c25716 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25717 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25718 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_11
  simp only [← c25716, ← c25717, ← c25718] at e_406_11
  have hr := e_406_11
  linear_combination hr

theorem publicBatchWrapper86_f7775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 51) = a (.wire 39 79) * a (.virt 7941) := by
  have c25719 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25720 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25721 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_12
  simp only [← c25719, ← c25720, ← c25721] at e_406_12
  have hr := e_406_12
  linear_combination hr

theorem publicBatchWrapper86_f7776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 55) = a (.wire 39 79) * a (.virt 7942) := by
  have c25722 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25723 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25724 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_13
  simp only [← c25722, ← c25723, ← c25724] at e_406_13
  have hr := e_406_13
  linear_combination hr

theorem publicBatchWrapper86_f7777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 59) = a (.wire 39 79) * a (.virt 7943) := by
  have c25725 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25726 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25727 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_406_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_14
  simp only [← c25725, ← c25726, ← c25727] at e_406_14
  have hr := e_406_14
  linear_combination hr

theorem publicBatchWrapper86_f7778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 63) = a (.wire 39 79) * a (.virt 7944) := by
  have c25728 := (publicBatchWrapper86_copies804 a h).1
  have c25729 := (publicBatchWrapper86_copies804 a h).2.1
  have c25730 := (publicBatchWrapper86_copies804 a h).2.2.1
  have e_406_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_15
  simp only [← c25728, ← c25729, ← c25730] at e_406_15
  have hr := e_406_15
  linear_combination hr

theorem publicBatchWrapper86_f7779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 67) = a (.wire 39 79) * a (.virt 7946) := by
  have c25731 := (publicBatchWrapper86_copies804 a h).2.2.2.1
  have c25732 := (publicBatchWrapper86_copies804 a h).2.2.2.2.1
  have c25733 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.1
  have e_406_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_16
  simp only [← c25731, ← c25732, ← c25733] at e_406_16
  have hr := e_406_16
  linear_combination hr

theorem publicBatchWrapper86_f7780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 71) = a (.wire 39 79) * a (.virt 7947) := by
  have c25734 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.1
  have c25735 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.1
  have c25736 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.1
  have e_406_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_17
  simp only [← c25734, ← c25735, ← c25736] at e_406_17
  have hr := e_406_17
  linear_combination hr

theorem publicBatchWrapper86_f7781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 75) = a (.wire 39 79) * a (.virt 7948) := by
  have c25737 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.1
  have c25738 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25739 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_18
  simp only [← c25737, ← c25738, ← c25739] at e_406_18
  have hr := e_406_18
  linear_combination hr

theorem publicBatchWrapper86_f7782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 79) = a (.wire 39 79) * a (.virt 7949) := by
  have c25740 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25741 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25742 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_19
  simp only [← c25740, ← c25741, ← c25742] at e_406_19
  have hr := e_406_19
  linear_combination hr

theorem publicBatchWrapper86_f7783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 3) = a (.wire 39 79) * a (.virt 7951) := by
  have c25743 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25744 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25745 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_0
  simp only [← c25743, ← c25744, ← c25745] at e_407_0
  have hr := e_407_0
  linear_combination hr

theorem publicBatchWrapper86_f7784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 7) = a (.wire 39 79) * a (.virt 7952) := by
  have c25746 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25747 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25748 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_1
  simp only [← c25746, ← c25747, ← c25748] at e_407_1
  have hr := e_407_1
  linear_combination hr

theorem publicBatchWrapper86_f7785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 11) = a (.wire 39 79) * a (.virt 7953) := by
  have c25749 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25750 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25751 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_2
  simp only [← c25749, ← c25750, ← c25751] at e_407_2
  have hr := e_407_2
  linear_combination hr

theorem publicBatchWrapper86_f7786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 15) = a (.wire 39 79) * a (.virt 7954) := by
  have c25752 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25753 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25754 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_3
  simp only [← c25752, ← c25753, ← c25754] at e_407_3
  have hr := e_407_3
  linear_combination hr

theorem publicBatchWrapper86_f7787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 19) = a (.wire 39 79) * a (.virt 7956) := by
  have c25755 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25756 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25757 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_4
  simp only [← c25755, ← c25756, ← c25757] at e_407_4
  have hr := e_407_4
  linear_combination hr

theorem publicBatchWrapper86_f7788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 23) = a (.wire 39 79) * a (.virt 7957) := by
  have c25758 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25759 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25760 := (publicBatchWrapper86_copies805 a h).1
  have e_407_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_5
  simp only [← c25758, ← c25759, ← c25760] at e_407_5
  have hr := e_407_5
  linear_combination hr

theorem publicBatchWrapper86_f7789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 27) = a (.wire 39 79) * a (.virt 7958) := by
  have c25761 := (publicBatchWrapper86_copies805 a h).2.1
  have c25762 := (publicBatchWrapper86_copies805 a h).2.2.1
  have c25763 := (publicBatchWrapper86_copies805 a h).2.2.2.1
  have e_407_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_6
  simp only [← c25761, ← c25762, ← c25763] at e_407_6
  have hr := e_407_6
  linear_combination hr

theorem publicBatchWrapper86_f7790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 31) = a (.wire 39 79) * a (.virt 7959) := by
  have c25764 := (publicBatchWrapper86_copies805 a h).2.2.2.2.1
  have c25765 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.1
  have c25766 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.1
  have e_407_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_7
  simp only [← c25764, ← c25765, ← c25766] at e_407_7
  have hr := e_407_7
  linear_combination hr

theorem publicBatchWrapper86_f7791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 35) = a (.wire 39 79) * a (.virt 7961) := by
  have c25767 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.1
  have c25768 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.1
  have c25769 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.1
  have e_407_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_8
  simp only [← c25767, ← c25768, ← c25769] at e_407_8
  have hr := e_407_8
  linear_combination hr

theorem publicBatchWrapper86_f7792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 39) = a (.wire 39 79) * a (.virt 7962) := by
  have c25770 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25771 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25772 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_9
  simp only [← c25770, ← c25771, ← c25772] at e_407_9
  have hr := e_407_9
  linear_combination hr

theorem publicBatchWrapper86_f7793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 43) = a (.wire 39 79) * a (.virt 7963) := by
  have c25773 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25774 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25775 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_10
  simp only [← c25773, ← c25774, ← c25775] at e_407_10
  have hr := e_407_10
  linear_combination hr

theorem publicBatchWrapper86_f7794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 47) = a (.wire 39 79) * a (.virt 7964) := by
  have c25776 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25777 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25778 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_11
  simp only [← c25776, ← c25777, ← c25778] at e_407_11
  have hr := e_407_11
  linear_combination hr

theorem publicBatchWrapper86_f7795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 51) = a (.wire 39 79) * a (.virt 7966) := by
  have c25779 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25780 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25781 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_12
  simp only [← c25779, ← c25780, ← c25781] at e_407_12
  have hr := e_407_12
  linear_combination hr

theorem publicBatchWrapper86_f7796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 55) = a (.wire 39 79) * a (.virt 7967) := by
  have c25782 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25783 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25784 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_13
  simp only [← c25782, ← c25783, ← c25784] at e_407_13
  have hr := e_407_13
  linear_combination hr

theorem publicBatchWrapper86_f7797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 59) = a (.wire 39 79) * a (.virt 7968) := by
  have c25785 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25786 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25787 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_14
  simp only [← c25785, ← c25786, ← c25787] at e_407_14
  have hr := e_407_14
  linear_combination hr

theorem publicBatchWrapper86_f7798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 63) = a (.wire 39 79) * a (.virt 7969) := by
  have c25788 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25789 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25790 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_15
  simp only [← c25788, ← c25789, ← c25790] at e_407_15
  have hr := e_407_15
  linear_combination hr

theorem publicBatchWrapper86_f7799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 67) = a (.wire 41 35) * a (.virt 8011) := by
  have c25791 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25792 := (publicBatchWrapper86_copies806 a h).1
  have c25793 := (publicBatchWrapper86_copies806 a h).2.1
  have e_407_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_16
  simp only [← c25791, ← c25792, ← c25793] at e_407_16
  have hr := e_407_16
  linear_combination hr

theorem publicBatchWrapper86_f7800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 71) = a (.wire 41 35) * a (.virt 8012) := by
  have c25794 := (publicBatchWrapper86_copies806 a h).2.2.1
  have c25795 := (publicBatchWrapper86_copies806 a h).2.2.2.1
  have c25796 := (publicBatchWrapper86_copies806 a h).2.2.2.2.1
  have e_407_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_17
  simp only [← c25794, ← c25795, ← c25796] at e_407_17
  have hr := e_407_17
  linear_combination hr

theorem publicBatchWrapper86_f7801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 75) = a (.wire 41 35) * a (.virt 8013) := by
  have c25797 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.1
  have c25798 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.1
  have c25799 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.1
  have e_407_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_18
  simp only [← c25797, ← c25798, ← c25799] at e_407_18
  have hr := e_407_18
  linear_combination hr

theorem publicBatchWrapper86_f7802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 79) = a (.wire 41 35) * a (.virt 8014) := by
  have c25800 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.1
  have c25801 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.1
  have c25802 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_407_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_19
  simp only [← c25800, ← c25801, ← c25802] at e_407_19
  have hr := e_407_19
  linear_combination hr

theorem publicBatchWrapper86_f7803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 3) = a (.wire 41 35) * a (.virt 8016) := by
  have c25803 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25804 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25805 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_0
  simp only [← c25803, ← c25804, ← c25805] at e_408_0
  have hr := e_408_0
  linear_combination hr

theorem publicBatchWrapper86_f7804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 7) = a (.wire 41 35) * a (.virt 8017) := by
  have c25806 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25807 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25808 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_1
  simp only [← c25806, ← c25807, ← c25808] at e_408_1
  have hr := e_408_1
  linear_combination hr

theorem publicBatchWrapper86_f7805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 11) = a (.wire 41 35) * a (.virt 8018) := by
  have c25809 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25810 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25811 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_2
  simp only [← c25809, ← c25810, ← c25811] at e_408_2
  have hr := e_408_2
  linear_combination hr

theorem publicBatchWrapper86_f7806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 15) = a (.wire 41 35) * a (.virt 8019) := by
  have c25812 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25813 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25814 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_3
  simp only [← c25812, ← c25813, ← c25814] at e_408_3
  have hr := e_408_3
  linear_combination hr

theorem publicBatchWrapper86_f7807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 19) = a (.wire 41 35) * a (.virt 8021) := by
  have c25815 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25816 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25817 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_4
  simp only [← c25815, ← c25816, ← c25817] at e_408_4
  have hr := e_408_4
  linear_combination hr

theorem publicBatchWrapper86_f7808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 23) = a (.wire 41 35) * a (.virt 8022) := by
  have c25818 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25819 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25820 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_5
  simp only [← c25818, ← c25819, ← c25820] at e_408_5
  have hr := e_408_5
  linear_combination hr

theorem publicBatchWrapper86_f7809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 27) = a (.wire 41 35) * a (.virt 8023) := by
  have c25821 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25822 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25823 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_408_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_6
  simp only [← c25821, ← c25822, ← c25823] at e_408_6
  have hr := e_408_6
  linear_combination hr

theorem publicBatchWrapper86_f7810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 31) = a (.wire 41 35) * a (.virt 8024) := by
  have c25824 := (publicBatchWrapper86_copies807 a h).1
  have c25825 := (publicBatchWrapper86_copies807 a h).2.1
  have c25826 := (publicBatchWrapper86_copies807 a h).2.2.1
  have e_408_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_7
  simp only [← c25824, ← c25825, ← c25826] at e_408_7
  have hr := e_408_7
  linear_combination hr

theorem publicBatchWrapper86_f7811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 35) = a (.wire 41 35) * a (.virt 8026) := by
  have c25827 := (publicBatchWrapper86_copies807 a h).2.2.2.1
  have c25828 := (publicBatchWrapper86_copies807 a h).2.2.2.2.1
  have c25829 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.1
  have e_408_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_8
  simp only [← c25827, ← c25828, ← c25829] at e_408_8
  have hr := e_408_8
  linear_combination hr

theorem publicBatchWrapper86_f7812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 39) = a (.wire 41 35) * a (.virt 8027) := by
  have c25830 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.1
  have c25831 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.1
  have c25832 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.1
  have e_408_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_9
  simp only [← c25830, ← c25831, ← c25832] at e_408_9
  have hr := e_408_9
  linear_combination hr

theorem publicBatchWrapper86_f7813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 43) = a (.wire 41 35) * a (.virt 8028) := by
  have c25833 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.1
  have c25834 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25835 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_10
  simp only [← c25833, ← c25834, ← c25835] at e_408_10
  have hr := e_408_10
  linear_combination hr

theorem publicBatchWrapper86_f7814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 47) = a (.wire 41 35) * a (.virt 8029) := by
  have c25836 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25837 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25838 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_11
  simp only [← c25836, ← c25837, ← c25838] at e_408_11
  have hr := e_408_11
  linear_combination hr

theorem publicBatchWrapper86_f7815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 51) = a (.wire 41 35) * a (.virt 8031) := by
  have c25839 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25840 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25841 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_12
  simp only [← c25839, ← c25840, ← c25841] at e_408_12
  have hr := e_408_12
  linear_combination hr

theorem publicBatchWrapper86_f7816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 55) = a (.wire 41 35) * a (.virt 8032) := by
  have c25842 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25843 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25844 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_13
  simp only [← c25842, ← c25843, ← c25844] at e_408_13
  have hr := e_408_13
  linear_combination hr

theorem publicBatchWrapper86_f7817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 59) = a (.wire 41 35) * a (.virt 8033) := by
  have c25845 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25846 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25847 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_14
  simp only [← c25845, ← c25846, ← c25847] at e_408_14
  have hr := e_408_14
  linear_combination hr

theorem publicBatchWrapper86_f7818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 63) = a (.wire 41 35) * a (.virt 8034) := by
  have c25848 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25849 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25850 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_15
  simp only [← c25848, ← c25849, ← c25850] at e_408_15
  have hr := e_408_15
  linear_combination hr

theorem publicBatchWrapper86_f7819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 67) = a (.wire 41 35) * a (.virt 8036) := by
  have c25851 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25852 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25853 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_16
  simp only [← c25851, ← c25852, ← c25853] at e_408_16
  have hr := e_408_16
  linear_combination hr

theorem publicBatchWrapper86_f7820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 71) = a (.wire 41 35) * a (.virt 8037) := by
  have c25854 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25855 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25856 := (publicBatchWrapper86_copies808 a h).1
  have e_408_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_17
  simp only [← c25854, ← c25855, ← c25856] at e_408_17
  have hr := e_408_17
  linear_combination hr

theorem publicBatchWrapper86_f7821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 75) = a (.wire 41 35) * a (.virt 8038) := by
  have c25857 := (publicBatchWrapper86_copies808 a h).2.1
  have c25858 := (publicBatchWrapper86_copies808 a h).2.2.1
  have c25859 := (publicBatchWrapper86_copies808 a h).2.2.2.1
  have e_408_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_18
  simp only [← c25857, ← c25858, ← c25859] at e_408_18
  have hr := e_408_18
  linear_combination hr

theorem publicBatchWrapper86_f7822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 79) = a (.wire 41 35) * a (.virt 8039) := by
  have c25860 := (publicBatchWrapper86_copies808 a h).2.2.2.2.1
  have c25861 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.1
  have c25862 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.1
  have e_408_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_19
  simp only [← c25860, ← c25861, ← c25862] at e_408_19
  have hr := e_408_19
  linear_combination hr

theorem publicBatchWrapper86_f7823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 3) = a (.wire 41 35) * a (.virt 8041) := by
  have c25863 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.1
  have c25864 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.1
  have c25865 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.1
  have e_409_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_0
  simp only [← c25863, ← c25864, ← c25865] at e_409_0
  have hr := e_409_0
  linear_combination hr

theorem publicBatchWrapper86_f7824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 7) = a (.wire 41 35) * a (.virt 8042) := by
  have c25866 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25867 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25868 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_1
  simp only [← c25866, ← c25867, ← c25868] at e_409_1
  have hr := e_409_1
  linear_combination hr

theorem publicBatchWrapper86_f7825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 11) = a (.wire 41 35) * a (.virt 8043) := by
  have c25869 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25870 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25871 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_2
  simp only [← c25869, ← c25870, ← c25871] at e_409_2
  have hr := e_409_2
  linear_combination hr

theorem publicBatchWrapper86_f7826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 15) = a (.wire 41 35) * a (.virt 8044) := by
  have c25872 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25873 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25874 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_3
  simp only [← c25872, ← c25873, ← c25874] at e_409_3
  have hr := e_409_3
  linear_combination hr

theorem publicBatchWrapper86_f7827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 19) = a (.wire 41 35) * a (.virt 8046) := by
  have c25875 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25876 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25877 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_4
  simp only [← c25875, ← c25876, ← c25877] at e_409_4
  have hr := e_409_4
  linear_combination hr

theorem publicBatchWrapper86_f7828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 23) = a (.wire 41 35) * a (.virt 8047) := by
  have c25878 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25879 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25880 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_5
  simp only [← c25878, ← c25879, ← c25880] at e_409_5
  have hr := e_409_5
  linear_combination hr

theorem publicBatchWrapper86_f7829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 27) = a (.wire 41 35) * a (.virt 8048) := by
  have c25881 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25882 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25883 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_6
  simp only [← c25881, ← c25882, ← c25883] at e_409_6
  have hr := e_409_6
  linear_combination hr

theorem publicBatchWrapper86_f7830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 31) = a (.wire 41 35) * a (.virt 8049) := by
  have c25884 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25885 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25886 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_7
  simp only [← c25884, ← c25885, ← c25886] at e_409_7
  have hr := e_409_7
  linear_combination hr

theorem publicBatchWrapper86_f7831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 35) = a (.wire 41 35) * a (.virt 8051) := by
  have c25887 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25888 := (publicBatchWrapper86_copies809 a h).1
  have c25889 := (publicBatchWrapper86_copies809 a h).2.1
  have e_409_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_8
  simp only [← c25887, ← c25888, ← c25889] at e_409_8
  have hr := e_409_8
  linear_combination hr

theorem publicBatchWrapper86_f7832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 39) = a (.wire 41 35) * a (.virt 8052) := by
  have c25890 := (publicBatchWrapper86_copies809 a h).2.2.1
  have c25891 := (publicBatchWrapper86_copies809 a h).2.2.2.1
  have c25892 := (publicBatchWrapper86_copies809 a h).2.2.2.2.1
  have e_409_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_9
  simp only [← c25890, ← c25891, ← c25892] at e_409_9
  have hr := e_409_9
  linear_combination hr

theorem publicBatchWrapper86_f7833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 43) = a (.wire 41 35) * a (.virt 8053) := by
  have c25893 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.1
  have c25894 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.1
  have c25895 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.1
  have e_409_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_10
  simp only [← c25893, ← c25894, ← c25895] at e_409_10
  have hr := e_409_10
  linear_combination hr

theorem publicBatchWrapper86_f7834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 47) = a (.wire 41 35) * a (.virt 8054) := by
  have c25896 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.1
  have c25897 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.1
  have c25898 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_409_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_11
  simp only [← c25896, ← c25897, ← c25898] at e_409_11
  have hr := e_409_11
  linear_combination hr

theorem publicBatchWrapper86_f7835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 51) = a (.wire 41 35) * a (.virt 8056) := by
  have c25899 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25900 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25901 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_12
  simp only [← c25899, ← c25900, ← c25901] at e_409_12
  have hr := e_409_12
  linear_combination hr

theorem publicBatchWrapper86_f7836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 55) = a (.wire 41 35) * a (.virt 8057) := by
  have c25902 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25903 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25904 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_13
  simp only [← c25902, ← c25903, ← c25904] at e_409_13
  have hr := e_409_13
  linear_combination hr

theorem publicBatchWrapper86_f7837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 59) = a (.wire 41 35) * a (.virt 8058) := by
  have c25905 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25906 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25907 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_14
  simp only [← c25905, ← c25906, ← c25907] at e_409_14
  have hr := e_409_14
  linear_combination hr

theorem publicBatchWrapper86_f7838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 63) = a (.wire 41 35) * a (.virt 8059) := by
  have c25908 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25909 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25910 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_15
  simp only [← c25908, ← c25909, ← c25910] at e_409_15
  have hr := e_409_15
  linear_combination hr

theorem publicBatchWrapper86_f7839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 67) = a (.wire 41 35) * a (.virt 8061) := by
  have c25911 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25912 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25913 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_16
  simp only [← c25911, ← c25912, ← c25913] at e_409_16
  have hr := e_409_16
  linear_combination hr

theorem publicBatchWrapper86_f7840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 71) = a (.wire 41 35) * a (.virt 8062) := by
  have c25914 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25915 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25916 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_17
  simp only [← c25914, ← c25915, ← c25916] at e_409_17
  have hr := e_409_17
  linear_combination hr

theorem publicBatchWrapper86_f7841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 75) = a (.wire 41 35) * a (.virt 8063) := by
  have c25917 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25918 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25919 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_409_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_18
  simp only [← c25917, ← c25918, ← c25919] at e_409_18
  have hr := e_409_18
  linear_combination hr

theorem publicBatchWrapper86_f7842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 79) = a (.wire 41 35) * a (.virt 8064) := by
  have c25920 := (publicBatchWrapper86_copies810 a h).1
  have c25921 := (publicBatchWrapper86_copies810 a h).2.1
  have c25922 := (publicBatchWrapper86_copies810 a h).2.2.1
  have e_409_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_19
  simp only [← c25920, ← c25921, ← c25922] at e_409_19
  have hr := e_409_19
  linear_combination hr

theorem publicBatchWrapper86_f7843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 3) = a (.wire 41 35) * a (.virt 8066) := by
  have c25923 := (publicBatchWrapper86_copies810 a h).2.2.2.1
  have c25924 := (publicBatchWrapper86_copies810 a h).2.2.2.2.1
  have c25925 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.1
  have e_410_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_0
  simp only [← c25923, ← c25924, ← c25925] at e_410_0
  have hr := e_410_0
  linear_combination hr

theorem publicBatchWrapper86_f7844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 7) = a (.wire 41 35) * a (.virt 8067) := by
  have c25926 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.1
  have c25927 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.1
  have c25928 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.1
  have e_410_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_1
  simp only [← c25926, ← c25927, ← c25928] at e_410_1
  have hr := e_410_1
  linear_combination hr

theorem publicBatchWrapper86_f7845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 11) = a (.wire 41 35) * a (.virt 8068) := by
  have c25929 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.1
  have c25930 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25931 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_2
  simp only [← c25929, ← c25930, ← c25931] at e_410_2
  have hr := e_410_2
  linear_combination hr

theorem publicBatchWrapper86_f7846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 15) = a (.wire 41 35) * a (.virt 8069) := by
  have c25932 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25933 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25934 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_3
  simp only [← c25932, ← c25933, ← c25934] at e_410_3
  have hr := e_410_3
  linear_combination hr

theorem publicBatchWrapper86_f7847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 19) = a (.wire 41 35) * a (.virt 8071) := by
  have c25935 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25936 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25937 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_4
  simp only [← c25935, ← c25936, ← c25937] at e_410_4
  have hr := e_410_4
  linear_combination hr

theorem publicBatchWrapper86_f7848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 23) = a (.wire 41 35) * a (.virt 8072) := by
  have c25938 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25939 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25940 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_5
  simp only [← c25938, ← c25939, ← c25940] at e_410_5
  have hr := e_410_5
  linear_combination hr

theorem publicBatchWrapper86_f7849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 27) = a (.wire 41 35) * a (.virt 8073) := by
  have c25941 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25942 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25943 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_6
  simp only [← c25941, ← c25942, ← c25943] at e_410_6
  have hr := e_410_6
  linear_combination hr

theorem publicBatchWrapper86_f7850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 31) = a (.wire 41 35) * a (.virt 8074) := by
  have c25944 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25945 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25946 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_7
  simp only [← c25944, ← c25945, ← c25946] at e_410_7
  have hr := e_410_7
  linear_combination hr

theorem publicBatchWrapper86_f7851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 35) = a (.wire 41 35) * a (.virt 8076) := by
  have c25947 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25948 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25949 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_8
  simp only [← c25947, ← c25948, ← c25949] at e_410_8
  have hr := e_410_8
  linear_combination hr

theorem publicBatchWrapper86_f7852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 39) = a (.wire 41 35) * a (.virt 8077) := by
  have c25950 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25951 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25952 := (publicBatchWrapper86_copies811 a h).1
  have e_410_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_9
  simp only [← c25950, ← c25951, ← c25952] at e_410_9
  have hr := e_410_9
  linear_combination hr

theorem publicBatchWrapper86_f7853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 43) = a (.wire 41 35) * a (.virt 8078) := by
  have c25953 := (publicBatchWrapper86_copies811 a h).2.1
  have c25954 := (publicBatchWrapper86_copies811 a h).2.2.1
  have c25955 := (publicBatchWrapper86_copies811 a h).2.2.2.1
  have e_410_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_10
  simp only [← c25953, ← c25954, ← c25955] at e_410_10
  have hr := e_410_10
  linear_combination hr

theorem publicBatchWrapper86_f7854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 47) = a (.wire 41 35) * a (.virt 8079) := by
  have c25956 := (publicBatchWrapper86_copies811 a h).2.2.2.2.1
  have c25957 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.1
  have c25958 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.1
  have e_410_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_11
  simp only [← c25956, ← c25957, ← c25958] at e_410_11
  have hr := e_410_11
  linear_combination hr

theorem publicBatchWrapper86_f7855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 51) = a (.wire 41 35) * a (.virt 8081) := by
  have c25959 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.1
  have c25960 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.1
  have c25961 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.1
  have e_410_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_12
  simp only [← c25959, ← c25960, ← c25961] at e_410_12
  have hr := e_410_12
  linear_combination hr

theorem publicBatchWrapper86_f7856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 55) = a (.wire 41 35) * a (.virt 8082) := by
  have c25962 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25963 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25964 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_13
  simp only [← c25962, ← c25963, ← c25964] at e_410_13
  have hr := e_410_13
  linear_combination hr

theorem publicBatchWrapper86_f7857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 59) = a (.wire 41 35) * a (.virt 8083) := by
  have c25965 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25966 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25967 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_14
  simp only [← c25965, ← c25966, ← c25967] at e_410_14
  have hr := e_410_14
  linear_combination hr

theorem publicBatchWrapper86_f7858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 63) = a (.wire 41 35) * a (.virt 8084) := by
  have c25968 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25969 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25970 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_15
  simp only [← c25968, ← c25969, ← c25970] at e_410_15
  have hr := e_410_15
  linear_combination hr

theorem publicBatchWrapper86_f7859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 67) = a (.wire 41 35) * a (.virt 8086) := by
  have c25971 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25972 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25973 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_16
  simp only [← c25971, ← c25972, ← c25973] at e_410_16
  have hr := e_410_16
  linear_combination hr

theorem publicBatchWrapper86_f7860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 71) = a (.wire 41 35) * a (.virt 8087) := by
  have c25974 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25975 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25976 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_17
  simp only [← c25974, ← c25975, ← c25976] at e_410_17
  have hr := e_410_17
  linear_combination hr

theorem publicBatchWrapper86_f7861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 75) = a (.wire 41 35) * a (.virt 8088) := by
  have c25977 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25978 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25979 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_18
  simp only [← c25977, ← c25978, ← c25979] at e_410_18
  have hr := e_410_18
  linear_combination hr

theorem publicBatchWrapper86_f7862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 79) = a (.wire 41 35) * a (.virt 8089) := by
  have c25980 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25981 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25982 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_19
  simp only [← c25980, ← c25981, ← c25982] at e_410_19
  have hr := e_410_19
  linear_combination hr

theorem publicBatchWrapper86_f7863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 3) = a (.wire 41 35) * a (.virt 8091) := by
  have c25983 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25984 := (publicBatchWrapper86_copies812 a h).1
  have c25985 := (publicBatchWrapper86_copies812 a h).2.1
  have e_411_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_0
  simp only [← c25983, ← c25984, ← c25985] at e_411_0
  have hr := e_411_0
  linear_combination hr

theorem publicBatchWrapper86_f7864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 7) = a (.wire 41 35) * a (.virt 8092) := by
  have c25986 := (publicBatchWrapper86_copies812 a h).2.2.1
  have c25987 := (publicBatchWrapper86_copies812 a h).2.2.2.1
  have c25988 := (publicBatchWrapper86_copies812 a h).2.2.2.2.1
  have e_411_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_1
  simp only [← c25986, ← c25987, ← c25988] at e_411_1
  have hr := e_411_1
  linear_combination hr

theorem publicBatchWrapper86_f7865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 11) = a (.wire 41 35) * a (.virt 8093) := by
  have c25989 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.1
  have c25990 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.1
  have c25991 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.1
  have e_411_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_2
  simp only [← c25989, ← c25990, ← c25991] at e_411_2
  have hr := e_411_2
  linear_combination hr

theorem publicBatchWrapper86_f7866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 15) = a (.wire 41 35) * a (.virt 8094) := by
  have c25992 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.1
  have c25993 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.1
  have c25994 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_411_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_3
  simp only [← c25992, ← c25993, ← c25994] at e_411_3
  have hr := e_411_3
  linear_combination hr

theorem publicBatchWrapper86_f7867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 19) = a (.wire 41 35) * a (.virt 8096) := by
  have c25995 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25996 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25997 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_4
  simp only [← c25995, ← c25996, ← c25997] at e_411_4
  have hr := e_411_4
  linear_combination hr

theorem publicBatchWrapper86_f7868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 23) = a (.wire 41 35) * a (.virt 8097) := by
  have c25998 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25999 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26000 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_5
  simp only [← c25998, ← c25999, ← c26000] at e_411_5
  have hr := e_411_5
  linear_combination hr

theorem publicBatchWrapper86_f7869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 27) = a (.wire 41 35) * a (.virt 8098) := by
  have c26001 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26002 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26003 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_6
  simp only [← c26001, ← c26002, ← c26003] at e_411_6
  have hr := e_411_6
  linear_combination hr

theorem publicBatchWrapper86_f7870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 31) = a (.wire 41 35) * a (.virt 8099) := by
  have c26004 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26005 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26006 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_7
  simp only [← c26004, ← c26005, ← c26006] at e_411_7
  have hr := e_411_7
  linear_combination hr

theorem publicBatchWrapper86_f7871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 35) = a (.wire 41 35) * a (.virt 8101) := by
  have c26007 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26008 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26009 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_8
  simp only [← c26007, ← c26008, ← c26009] at e_411_8
  have hr := e_411_8
  linear_combination hr

theorem publicBatchWrapper86_f7872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 39) = a (.wire 41 35) * a (.virt 8102) := by
  have c26010 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26011 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26012 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_9
  simp only [← c26010, ← c26011, ← c26012] at e_411_9
  have hr := e_411_9
  linear_combination hr

theorem publicBatchWrapper86_f7873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 43) = a (.wire 41 35) * a (.virt 8103) := by
  have c26013 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26014 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26015 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_411_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_10
  simp only [← c26013, ← c26014, ← c26015] at e_411_10
  have hr := e_411_10
  linear_combination hr

theorem publicBatchWrapper86_f7874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 47) = a (.wire 41 35) * a (.virt 8104) := by
  have c26016 := (publicBatchWrapper86_copies813 a h).1
  have c26017 := (publicBatchWrapper86_copies813 a h).2.1
  have c26018 := (publicBatchWrapper86_copies813 a h).2.2.1
  have e_411_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_11
  simp only [← c26016, ← c26017, ← c26018] at e_411_11
  have hr := e_411_11
  linear_combination hr

theorem publicBatchWrapper86_f7875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 51) = a (.wire 41 35) * a (.virt 8106) := by
  have c26019 := (publicBatchWrapper86_copies813 a h).2.2.2.1
  have c26020 := (publicBatchWrapper86_copies813 a h).2.2.2.2.1
  have c26021 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.1
  have e_411_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_12
  simp only [← c26019, ← c26020, ← c26021] at e_411_12
  have hr := e_411_12
  linear_combination hr

theorem publicBatchWrapper86_f7876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 55) = a (.wire 41 35) * a (.virt 8107) := by
  have c26022 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.1
  have c26023 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.1
  have c26024 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.1
  have e_411_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_13
  simp only [← c26022, ← c26023, ← c26024] at e_411_13
  have hr := e_411_13
  linear_combination hr

theorem publicBatchWrapper86_f7877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 59) = a (.wire 41 35) * a (.virt 8108) := by
  have c26025 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.1
  have c26026 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26027 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_14
  simp only [← c26025, ← c26026, ← c26027] at e_411_14
  have hr := e_411_14
  linear_combination hr

theorem publicBatchWrapper86_f7878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 63) = a (.wire 41 35) * a (.virt 8109) := by
  have c26028 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26029 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26030 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_15
  simp only [← c26028, ← c26029, ← c26030] at e_411_15
  have hr := e_411_15
  linear_combination hr

theorem publicBatchWrapper86_f7879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 67) = a (.wire 41 35) * a (.virt 8111) := by
  have c26031 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26032 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26033 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_16
  simp only [← c26031, ← c26032, ← c26033] at e_411_16
  have hr := e_411_16
  linear_combination hr

theorem publicBatchWrapper86_f7880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 71) = a (.wire 41 35) * a (.virt 8112) := by
  have c26034 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26035 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26036 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_17
  simp only [← c26034, ← c26035, ← c26036] at e_411_17
  have hr := e_411_17
  linear_combination hr

theorem publicBatchWrapper86_f7881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 75) = a (.wire 41 35) * a (.virt 8113) := by
  have c26037 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26038 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26039 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_18
  simp only [← c26037, ← c26038, ← c26039] at e_411_18
  have hr := e_411_18
  linear_combination hr

theorem publicBatchWrapper86_f7882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 79) = a (.wire 41 35) * a (.virt 8114) := by
  have c26040 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26041 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26042 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_19
  simp only [← c26040, ← c26041, ← c26042] at e_411_19
  have hr := e_411_19
  linear_combination hr

theorem publicBatchWrapper86_f7883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 3) = a (.wire 41 35) * a (.virt 8116) := by
  have c26043 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26044 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26045 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_0
  simp only [← c26043, ← c26044, ← c26045] at e_412_0
  have hr := e_412_0
  linear_combination hr

theorem publicBatchWrapper86_f7884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 7) = a (.wire 41 35) * a (.virt 8117) := by
  have c26046 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26047 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26048 := (publicBatchWrapper86_copies814 a h).1
  have e_412_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_1
  simp only [← c26046, ← c26047, ← c26048] at e_412_1
  have hr := e_412_1
  linear_combination hr

theorem publicBatchWrapper86_f7885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 11) = a (.wire 41 35) * a (.virt 8118) := by
  have c26049 := (publicBatchWrapper86_copies814 a h).2.1
  have c26050 := (publicBatchWrapper86_copies814 a h).2.2.1
  have c26051 := (publicBatchWrapper86_copies814 a h).2.2.2.1
  have e_412_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_2
  simp only [← c26049, ← c26050, ← c26051] at e_412_2
  have hr := e_412_2
  linear_combination hr

theorem publicBatchWrapper86_f7886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 15) = a (.wire 41 35) * a (.virt 8119) := by
  have c26052 := (publicBatchWrapper86_copies814 a h).2.2.2.2.1
  have c26053 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.1
  have c26054 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.1
  have e_412_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_3
  simp only [← c26052, ← c26053, ← c26054] at e_412_3
  have hr := e_412_3
  linear_combination hr

theorem publicBatchWrapper86_f7887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 19) = a (.wire 41 35) * a (.virt 8121) := by
  have c26055 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.1
  have c26056 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.1
  have c26057 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.1
  have e_412_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_4
  simp only [← c26055, ← c26056, ← c26057] at e_412_4
  have hr := e_412_4
  linear_combination hr

theorem publicBatchWrapper86_f7888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 23) = a (.wire 41 35) * a (.virt 8122) := by
  have c26058 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26059 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26060 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_5
  simp only [← c26058, ← c26059, ← c26060] at e_412_5
  have hr := e_412_5
  linear_combination hr

theorem publicBatchWrapper86_f7889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 27) = a (.wire 41 35) * a (.virt 8123) := by
  have c26061 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26062 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26063 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_6
  simp only [← c26061, ← c26062, ← c26063] at e_412_6
  have hr := e_412_6
  linear_combination hr

theorem publicBatchWrapper86_f7890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 31) = a (.wire 41 35) * a (.virt 8124) := by
  have c26064 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26065 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26066 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_7
  simp only [← c26064, ← c26065, ← c26066] at e_412_7
  have hr := e_412_7
  linear_combination hr

theorem publicBatchWrapper86_f7891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 35) = a (.wire 41 35) * a (.virt 8126) := by
  have c26067 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26068 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26069 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_8
  simp only [← c26067, ← c26068, ← c26069] at e_412_8
  have hr := e_412_8
  linear_combination hr

theorem publicBatchWrapper86_f7892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 39) = a (.wire 41 35) * a (.virt 8127) := by
  have c26070 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26071 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26072 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_9
  simp only [← c26070, ← c26071, ← c26072] at e_412_9
  have hr := e_412_9
  linear_combination hr

theorem publicBatchWrapper86_f7893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 43) = a (.wire 41 35) * a (.virt 8128) := by
  have c26073 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26074 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26075 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_10
  simp only [← c26073, ← c26074, ← c26075] at e_412_10
  have hr := e_412_10
  linear_combination hr

theorem publicBatchWrapper86_f7894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 47) = a (.wire 41 35) * a (.virt 8129) := by
  have c26076 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26077 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26078 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_11
  simp only [← c26076, ← c26077, ← c26078] at e_412_11
  have hr := e_412_11
  linear_combination hr

theorem publicBatchWrapper86_f7895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 51) = a (.wire 41 35) * a (.virt 8131) := by
  have c26079 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26080 := (publicBatchWrapper86_copies815 a h).1
  have c26081 := (publicBatchWrapper86_copies815 a h).2.1
  have e_412_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_12
  simp only [← c26079, ← c26080, ← c26081] at e_412_12
  have hr := e_412_12
  linear_combination hr

theorem publicBatchWrapper86_f7896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 55) = a (.wire 41 35) * a (.virt 8132) := by
  have c26082 := (publicBatchWrapper86_copies815 a h).2.2.1
  have c26083 := (publicBatchWrapper86_copies815 a h).2.2.2.1
  have c26084 := (publicBatchWrapper86_copies815 a h).2.2.2.2.1
  have e_412_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_13
  simp only [← c26082, ← c26083, ← c26084] at e_412_13
  have hr := e_412_13
  linear_combination hr

theorem publicBatchWrapper86_f7897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 59) = a (.wire 41 35) * a (.virt 8133) := by
  have c26085 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.1
  have c26086 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.1
  have c26087 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.1
  have e_412_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_14
  simp only [← c26085, ← c26086, ← c26087] at e_412_14
  have hr := e_412_14
  linear_combination hr

theorem publicBatchWrapper86_f7898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 63) = a (.wire 41 35) * a (.virt 8134) := by
  have c26088 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.1
  have c26089 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.1
  have c26090 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_412_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_15
  simp only [← c26088, ← c26089, ← c26090] at e_412_15
  have hr := e_412_15
  linear_combination hr

theorem publicBatchWrapper86_f7899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 67) = a (.wire 41 35) * a (.virt 8136) := by
  have c26091 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26092 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26093 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_16
  simp only [← c26091, ← c26092, ← c26093] at e_412_16
  have hr := e_412_16
  linear_combination hr

theorem publicBatchWrapper86_f7900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 71) = a (.wire 41 35) * a (.virt 8137) := by
  have c26094 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26095 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26096 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_17
  simp only [← c26094, ← c26095, ← c26096] at e_412_17
  have hr := e_412_17
  linear_combination hr

theorem publicBatchWrapper86_f7901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 75) = a (.wire 41 35) * a (.virt 8138) := by
  have c26097 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26098 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26099 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_18
  simp only [← c26097, ← c26098, ← c26099] at e_412_18
  have hr := e_412_18
  linear_combination hr

theorem publicBatchWrapper86_f7902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 79) = a (.wire 41 35) * a (.virt 8139) := by
  have c26100 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26101 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26102 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_19
  simp only [← c26100, ← c26101, ← c26102] at e_412_19
  have hr := e_412_19
  linear_combination hr

theorem publicBatchWrapper86_f7903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 3) = a (.wire 41 35) * a (.virt 8141) := by
  have c26103 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26104 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26105 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_0
  simp only [← c26103, ← c26104, ← c26105] at e_413_0
  have hr := e_413_0
  linear_combination hr

theorem publicBatchWrapper86_f7904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 7) = a (.wire 41 35) * a (.virt 8142) := by
  have c26106 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26107 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26108 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_1
  simp only [← c26106, ← c26107, ← c26108] at e_413_1
  have hr := e_413_1
  linear_combination hr

theorem publicBatchWrapper86_f7905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 11) = a (.wire 41 35) * a (.virt 8143) := by
  have c26109 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26110 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26111 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_413_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_2
  simp only [← c26109, ← c26110, ← c26111] at e_413_2
  have hr := e_413_2
  linear_combination hr

theorem publicBatchWrapper86_f7906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 15) = a (.wire 41 35) * a (.virt 8144) := by
  have c26112 := (publicBatchWrapper86_copies816 a h).1
  have c26113 := (publicBatchWrapper86_copies816 a h).2.1
  have c26114 := (publicBatchWrapper86_copies816 a h).2.2.1
  have e_413_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_3
  simp only [← c26112, ← c26113, ← c26114] at e_413_3
  have hr := e_413_3
  linear_combination hr

theorem publicBatchWrapper86_f7907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 19) = a (.wire 41 35) * a (.virt 8146) := by
  have c26115 := (publicBatchWrapper86_copies816 a h).2.2.2.1
  have c26116 := (publicBatchWrapper86_copies816 a h).2.2.2.2.1
  have c26117 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.1
  have e_413_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_4
  simp only [← c26115, ← c26116, ← c26117] at e_413_4
  have hr := e_413_4
  linear_combination hr

theorem publicBatchWrapper86_f7908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 23) = a (.wire 41 35) * a (.virt 8147) := by
  have c26118 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.1
  have c26119 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.1
  have c26120 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.1
  have e_413_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_5
  simp only [← c26118, ← c26119, ← c26120] at e_413_5
  have hr := e_413_5
  linear_combination hr

theorem publicBatchWrapper86_f7909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 27) = a (.wire 41 35) * a (.virt 8148) := by
  have c26121 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.1
  have c26122 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26123 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_6
  simp only [← c26121, ← c26122, ← c26123] at e_413_6
  have hr := e_413_6
  linear_combination hr

theorem publicBatchWrapper86_f7910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 31) = a (.wire 41 35) * a (.virt 8149) := by
  have c26124 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26125 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26126 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_7
  simp only [← c26124, ← c26125, ← c26126] at e_413_7
  have hr := e_413_7
  linear_combination hr

theorem publicBatchWrapper86_f7911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 35) = a (.wire 41 35) * a (.virt 8151) := by
  have c26127 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26128 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26129 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_8
  simp only [← c26127, ← c26128, ← c26129] at e_413_8
  have hr := e_413_8
  linear_combination hr

theorem publicBatchWrapper86_f7912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 39) = a (.wire 41 35) * a (.virt 8152) := by
  have c26130 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26131 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26132 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_9
  simp only [← c26130, ← c26131, ← c26132] at e_413_9
  have hr := e_413_9
  linear_combination hr

theorem publicBatchWrapper86_f7913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 43) = a (.wire 41 35) * a (.virt 8153) := by
  have c26133 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26134 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26135 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_10
  simp only [← c26133, ← c26134, ← c26135] at e_413_10
  have hr := e_413_10
  linear_combination hr

theorem publicBatchWrapper86_f7914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 47) = a (.wire 41 35) * a (.virt 8154) := by
  have c26136 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26137 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26138 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_11
  simp only [← c26136, ← c26137, ← c26138] at e_413_11
  have hr := e_413_11
  linear_combination hr

theorem publicBatchWrapper86_f7915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 51) = a (.wire 41 35) * a (.virt 8156) := by
  have c26139 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26140 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26141 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_12
  simp only [← c26139, ← c26140, ← c26141] at e_413_12
  have hr := e_413_12
  linear_combination hr

theorem publicBatchWrapper86_f7916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 55) = a (.wire 41 35) * a (.virt 8157) := by
  have c26142 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26143 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26144 := (publicBatchWrapper86_copies817 a h).1
  have e_413_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_13
  simp only [← c26142, ← c26143, ← c26144] at e_413_13
  have hr := e_413_13
  linear_combination hr

theorem publicBatchWrapper86_f7917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 59) = a (.wire 41 35) * a (.virt 8158) := by
  have c26145 := (publicBatchWrapper86_copies817 a h).2.1
  have c26146 := (publicBatchWrapper86_copies817 a h).2.2.1
  have c26147 := (publicBatchWrapper86_copies817 a h).2.2.2.1
  have e_413_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_14
  simp only [← c26145, ← c26146, ← c26147] at e_413_14
  have hr := e_413_14
  linear_combination hr

theorem publicBatchWrapper86_f7918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 63) = a (.wire 41 35) * a (.virt 8159) := by
  have c26148 := (publicBatchWrapper86_copies817 a h).2.2.2.2.1
  have c26149 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.1
  have c26150 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.1
  have e_413_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_15
  simp only [← c26148, ← c26149, ← c26150] at e_413_15
  have hr := e_413_15
  linear_combination hr

theorem publicBatchWrapper86_f7919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 67) = a (.wire 41 35) * a (.virt 8161) := by
  have c26151 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.1
  have c26152 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.1
  have c26153 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.1
  have e_413_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_16
  simp only [← c26151, ← c26152, ← c26153] at e_413_16
  have hr := e_413_16
  linear_combination hr

theorem publicBatchWrapper86_f7920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 71) = a (.wire 41 35) * a (.virt 8162) := by
  have c26154 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26155 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26156 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_17
  simp only [← c26154, ← c26155, ← c26156] at e_413_17
  have hr := e_413_17
  linear_combination hr

theorem publicBatchWrapper86_f7921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 75) = a (.wire 41 35) * a (.virt 8163) := by
  have c26157 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26158 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26159 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_18
  simp only [← c26157, ← c26158, ← c26159] at e_413_18
  have hr := e_413_18
  linear_combination hr

theorem publicBatchWrapper86_f7922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 79) = a (.wire 41 35) * a (.virt 8164) := by
  have c26160 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26161 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26162 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_19
  simp only [← c26160, ← c26161, ← c26162] at e_413_19
  have hr := e_413_19
  linear_combination hr

theorem publicBatchWrapper86_f7923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 3) = a (.wire 41 35) * a (.virt 8166) := by
  have c26163 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26164 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26165 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_0
  simp only [← c26163, ← c26164, ← c26165] at e_414_0
  have hr := e_414_0
  linear_combination hr

theorem publicBatchWrapper86_f7924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 7) = a (.wire 41 35) * a (.virt 8167) := by
  have c26166 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26167 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26168 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_1
  simp only [← c26166, ← c26167, ← c26168] at e_414_1
  have hr := e_414_1
  linear_combination hr

theorem publicBatchWrapper86_f7925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 11) = a (.wire 41 35) * a (.virt 8168) := by
  have c26169 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26170 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26171 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_2
  simp only [← c26169, ← c26170, ← c26171] at e_414_2
  have hr := e_414_2
  linear_combination hr

theorem publicBatchWrapper86_f7926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 15) = a (.wire 41 35) * a (.virt 8169) := by
  have c26172 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26173 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26174 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_3
  simp only [← c26172, ← c26173, ← c26174] at e_414_3
  have hr := e_414_3
  linear_combination hr

theorem publicBatchWrapper86_f7927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 19) = a (.wire 41 71) * a (.virt 8211) := by
  have c26175 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26176 := (publicBatchWrapper86_copies818 a h).1
  have c26177 := (publicBatchWrapper86_copies818 a h).2.1
  have e_414_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_4
  simp only [← c26175, ← c26176, ← c26177] at e_414_4
  have hr := e_414_4
  linear_combination hr

theorem publicBatchWrapper86_f7928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 23) = a (.wire 41 71) * a (.virt 8212) := by
  have c26178 := (publicBatchWrapper86_copies818 a h).2.2.1
  have c26179 := (publicBatchWrapper86_copies818 a h).2.2.2.1
  have c26180 := (publicBatchWrapper86_copies818 a h).2.2.2.2.1
  have e_414_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_5
  simp only [← c26178, ← c26179, ← c26180] at e_414_5
  have hr := e_414_5
  linear_combination hr

theorem publicBatchWrapper86_f7929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 27) = a (.wire 41 71) * a (.virt 8213) := by
  have c26181 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.1
  have c26182 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.1
  have c26183 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.1
  have e_414_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_6
  simp only [← c26181, ← c26182, ← c26183] at e_414_6
  have hr := e_414_6
  linear_combination hr

theorem publicBatchWrapper86_f7930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 31) = a (.wire 41 71) * a (.virt 8214) := by
  have c26184 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.1
  have c26185 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.1
  have c26186 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_414_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_7
  simp only [← c26184, ← c26185, ← c26186] at e_414_7
  have hr := e_414_7
  linear_combination hr

theorem publicBatchWrapper86_f7931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 35) = a (.wire 41 71) * a (.virt 8216) := by
  have c26187 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26188 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26189 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_8
  simp only [← c26187, ← c26188, ← c26189] at e_414_8
  have hr := e_414_8
  linear_combination hr

theorem publicBatchWrapper86_f7932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 39) = a (.wire 41 71) * a (.virt 8217) := by
  have c26190 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26191 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26192 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_9
  simp only [← c26190, ← c26191, ← c26192] at e_414_9
  have hr := e_414_9
  linear_combination hr

theorem publicBatchWrapper86_f7933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 43) = a (.wire 41 71) * a (.virt 8218) := by
  have c26193 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26194 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26195 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_10
  simp only [← c26193, ← c26194, ← c26195] at e_414_10
  have hr := e_414_10
  linear_combination hr

theorem publicBatchWrapper86_f7934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 47) = a (.wire 41 71) * a (.virt 8219) := by
  have c26196 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26197 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26198 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_11
  simp only [← c26196, ← c26197, ← c26198] at e_414_11
  have hr := e_414_11
  linear_combination hr

theorem publicBatchWrapper86_f7935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 51) = a (.wire 41 71) * a (.virt 8221) := by
  have c26199 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26200 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26201 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_12
  simp only [← c26199, ← c26200, ← c26201] at e_414_12
  have hr := e_414_12
  linear_combination hr

theorem publicBatchWrapper86_f7936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 55) = a (.wire 41 71) * a (.virt 8222) := by
  have c26202 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26203 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26204 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_13
  simp only [← c26202, ← c26203, ← c26204] at e_414_13
  have hr := e_414_13
  linear_combination hr

theorem publicBatchWrapper86_f7937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 59) = a (.wire 41 71) * a (.virt 8223) := by
  have c26205 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26206 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26207 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_414_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_14
  simp only [← c26205, ← c26206, ← c26207] at e_414_14
  have hr := e_414_14
  linear_combination hr

theorem publicBatchWrapper86_f7938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 63) = a (.wire 41 71) * a (.virt 8224) := by
  have c26208 := (publicBatchWrapper86_copies819 a h).1
  have c26209 := (publicBatchWrapper86_copies819 a h).2.1
  have c26210 := (publicBatchWrapper86_copies819 a h).2.2.1
  have e_414_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_15
  simp only [← c26208, ← c26209, ← c26210] at e_414_15
  have hr := e_414_15
  linear_combination hr

theorem publicBatchWrapper86_f7939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 67) = a (.wire 41 71) * a (.virt 8226) := by
  have c26211 := (publicBatchWrapper86_copies819 a h).2.2.2.1
  have c26212 := (publicBatchWrapper86_copies819 a h).2.2.2.2.1
  have c26213 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.1
  have e_414_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_16
  simp only [← c26211, ← c26212, ← c26213] at e_414_16
  have hr := e_414_16
  linear_combination hr

theorem publicBatchWrapper86_f7940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 71) = a (.wire 41 71) * a (.virt 8227) := by
  have c26214 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.1
  have c26215 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.1
  have c26216 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.1
  have e_414_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_17
  simp only [← c26214, ← c26215, ← c26216] at e_414_17
  have hr := e_414_17
  linear_combination hr

theorem publicBatchWrapper86_f7941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 75) = a (.wire 41 71) * a (.virt 8228) := by
  have c26217 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.1
  have c26218 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26219 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_18
  simp only [← c26217, ← c26218, ← c26219] at e_414_18
  have hr := e_414_18
  linear_combination hr

theorem publicBatchWrapper86_f7942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 79) = a (.wire 41 71) * a (.virt 8229) := by
  have c26220 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26221 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26222 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_19
  simp only [← c26220, ← c26221, ← c26222] at e_414_19
  have hr := e_414_19
  linear_combination hr

theorem publicBatchWrapper86_f7943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 3) = a (.wire 41 71) * a (.virt 8231) := by
  have c26223 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26224 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26225 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_0
  simp only [← c26223, ← c26224, ← c26225] at e_415_0
  have hr := e_415_0
  linear_combination hr

theorem publicBatchWrapper86_f7944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 7) = a (.wire 41 71) * a (.virt 8232) := by
  have c26226 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26227 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26228 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_1
  simp only [← c26226, ← c26227, ← c26228] at e_415_1
  have hr := e_415_1
  linear_combination hr

theorem publicBatchWrapper86_f7945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 11) = a (.wire 41 71) * a (.virt 8233) := by
  have c26229 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26230 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26231 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_2
  simp only [← c26229, ← c26230, ← c26231] at e_415_2
  have hr := e_415_2
  linear_combination hr

theorem publicBatchWrapper86_f7946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 15) = a (.wire 41 71) * a (.virt 8234) := by
  have c26232 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26233 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26234 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_3
  simp only [← c26232, ← c26233, ← c26234] at e_415_3
  have hr := e_415_3
  linear_combination hr

theorem publicBatchWrapper86_f7947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 19) = a (.wire 41 71) * a (.virt 8236) := by
  have c26235 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26236 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26237 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_4
  simp only [← c26235, ← c26236, ← c26237] at e_415_4
  have hr := e_415_4
  linear_combination hr

theorem publicBatchWrapper86_f7948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 23) = a (.wire 41 71) * a (.virt 8237) := by
  have c26238 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26239 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26240 := (publicBatchWrapper86_copies820 a h).1
  have e_415_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_5
  simp only [← c26238, ← c26239, ← c26240] at e_415_5
  have hr := e_415_5
  linear_combination hr

theorem publicBatchWrapper86_f7949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 27) = a (.wire 41 71) * a (.virt 8238) := by
  have c26241 := (publicBatchWrapper86_copies820 a h).2.1
  have c26242 := (publicBatchWrapper86_copies820 a h).2.2.1
  have c26243 := (publicBatchWrapper86_copies820 a h).2.2.2.1
  have e_415_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_6
  simp only [← c26241, ← c26242, ← c26243] at e_415_6
  have hr := e_415_6
  linear_combination hr

theorem publicBatchWrapper86_f7950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 31) = a (.wire 41 71) * a (.virt 8239) := by
  have c26244 := (publicBatchWrapper86_copies820 a h).2.2.2.2.1
  have c26245 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.1
  have c26246 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.1
  have e_415_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_7
  simp only [← c26244, ← c26245, ← c26246] at e_415_7
  have hr := e_415_7
  linear_combination hr

theorem publicBatchWrapper86_f7951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 35) = a (.wire 41 71) * a (.virt 8241) := by
  have c26247 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.1
  have c26248 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.1
  have c26249 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.1
  have e_415_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_8
  simp only [← c26247, ← c26248, ← c26249] at e_415_8
  have hr := e_415_8
  linear_combination hr

theorem publicBatchWrapper86_f7952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 39) = a (.wire 41 71) * a (.virt 8242) := by
  have c26250 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26251 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26252 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_9
  simp only [← c26250, ← c26251, ← c26252] at e_415_9
  have hr := e_415_9
  linear_combination hr

theorem publicBatchWrapper86_f7953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 43) = a (.wire 41 71) * a (.virt 8243) := by
  have c26253 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26254 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26255 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_10
  simp only [← c26253, ← c26254, ← c26255] at e_415_10
  have hr := e_415_10
  linear_combination hr

theorem publicBatchWrapper86_f7954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 47) = a (.wire 41 71) * a (.virt 8244) := by
  have c26256 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26257 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26258 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_11
  simp only [← c26256, ← c26257, ← c26258] at e_415_11
  have hr := e_415_11
  linear_combination hr

theorem publicBatchWrapper86_f7955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 51) = a (.wire 41 71) * a (.virt 8246) := by
  have c26259 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26260 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26261 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_12
  simp only [← c26259, ← c26260, ← c26261] at e_415_12
  have hr := e_415_12
  linear_combination hr

theorem publicBatchWrapper86_f7956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 55) = a (.wire 41 71) * a (.virt 8247) := by
  have c26262 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26263 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26264 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_13
  simp only [← c26262, ← c26263, ← c26264] at e_415_13
  have hr := e_415_13
  linear_combination hr

theorem publicBatchWrapper86_f7957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 59) = a (.wire 41 71) * a (.virt 8248) := by
  have c26265 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26266 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26267 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_14
  simp only [← c26265, ← c26266, ← c26267] at e_415_14
  have hr := e_415_14
  linear_combination hr

theorem publicBatchWrapper86_f7958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 63) = a (.wire 41 71) * a (.virt 8249) := by
  have c26268 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26269 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26270 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_15
  simp only [← c26268, ← c26269, ← c26270] at e_415_15
  have hr := e_415_15
  linear_combination hr

theorem publicBatchWrapper86_f7959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 67) = a (.wire 41 71) * a (.virt 8251) := by
  have c26271 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26272 := (publicBatchWrapper86_copies821 a h).1
  have c26273 := (publicBatchWrapper86_copies821 a h).2.1
  have e_415_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_16
  simp only [← c26271, ← c26272, ← c26273] at e_415_16
  have hr := e_415_16
  linear_combination hr

theorem publicBatchWrapper86_f7960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 71) = a (.wire 41 71) * a (.virt 8252) := by
  have c26274 := (publicBatchWrapper86_copies821 a h).2.2.1
  have c26275 := (publicBatchWrapper86_copies821 a h).2.2.2.1
  have c26276 := (publicBatchWrapper86_copies821 a h).2.2.2.2.1
  have e_415_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_17
  simp only [← c26274, ← c26275, ← c26276] at e_415_17
  have hr := e_415_17
  linear_combination hr

theorem publicBatchWrapper86_f7961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 75) = a (.wire 41 71) * a (.virt 8253) := by
  have c26277 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.1
  have c26278 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.1
  have c26279 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.1
  have e_415_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_18
  simp only [← c26277, ← c26278, ← c26279] at e_415_18
  have hr := e_415_18
  linear_combination hr

theorem publicBatchWrapper86_f7962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 79) = a (.wire 41 71) * a (.virt 8254) := by
  have c26280 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.1
  have c26281 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.1
  have c26282 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_415_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_19
  simp only [← c26280, ← c26281, ← c26282] at e_415_19
  have hr := e_415_19
  linear_combination hr

theorem publicBatchWrapper86_f7963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 3) = a (.wire 41 71) * a (.virt 8256) := by
  have c26283 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26284 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26285 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_0
  simp only [← c26283, ← c26284, ← c26285] at e_416_0
  have hr := e_416_0
  linear_combination hr

theorem publicBatchWrapper86_f7964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 7) = a (.wire 41 71) * a (.virt 8257) := by
  have c26286 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26287 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26288 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_1
  simp only [← c26286, ← c26287, ← c26288] at e_416_1
  have hr := e_416_1
  linear_combination hr

theorem publicBatchWrapper86_f7965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 11) = a (.wire 41 71) * a (.virt 8258) := by
  have c26289 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26290 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26291 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_2
  simp only [← c26289, ← c26290, ← c26291] at e_416_2
  have hr := e_416_2
  linear_combination hr

theorem publicBatchWrapper86_f7966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 15) = a (.wire 41 71) * a (.virt 8259) := by
  have c26292 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26293 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26294 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_3
  simp only [← c26292, ← c26293, ← c26294] at e_416_3
  have hr := e_416_3
  linear_combination hr

theorem publicBatchWrapper86_f7967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 19) = a (.wire 41 71) * a (.virt 8261) := by
  have c26295 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26296 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26297 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_4
  simp only [← c26295, ← c26296, ← c26297] at e_416_4
  have hr := e_416_4
  linear_combination hr

theorem publicBatchWrapper86_f7968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 23) = a (.wire 41 71) * a (.virt 8262) := by
  have c26298 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26299 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26300 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_5
  simp only [← c26298, ← c26299, ← c26300] at e_416_5
  have hr := e_416_5
  linear_combination hr

theorem publicBatchWrapper86_f7969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 27) = a (.wire 41 71) * a (.virt 8263) := by
  have c26301 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26302 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26303 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_416_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_6
  simp only [← c26301, ← c26302, ← c26303] at e_416_6
  have hr := e_416_6
  linear_combination hr

theorem publicBatchWrapper86_f7970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 31) = a (.wire 41 71) * a (.virt 8264) := by
  have c26304 := (publicBatchWrapper86_copies822 a h).1
  have c26305 := (publicBatchWrapper86_copies822 a h).2.1
  have c26306 := (publicBatchWrapper86_copies822 a h).2.2.1
  have e_416_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_7
  simp only [← c26304, ← c26305, ← c26306] at e_416_7
  have hr := e_416_7
  linear_combination hr

theorem publicBatchWrapper86_f7971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 35) = a (.wire 41 71) * a (.virt 8266) := by
  have c26307 := (publicBatchWrapper86_copies822 a h).2.2.2.1
  have c26308 := (publicBatchWrapper86_copies822 a h).2.2.2.2.1
  have c26309 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.1
  have e_416_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_8
  simp only [← c26307, ← c26308, ← c26309] at e_416_8
  have hr := e_416_8
  linear_combination hr

theorem publicBatchWrapper86_f7972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 39) = a (.wire 41 71) * a (.virt 8267) := by
  have c26310 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.1
  have c26311 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.1
  have c26312 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.1
  have e_416_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_9
  simp only [← c26310, ← c26311, ← c26312] at e_416_9
  have hr := e_416_9
  linear_combination hr

theorem publicBatchWrapper86_f7973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 43) = a (.wire 41 71) * a (.virt 8268) := by
  have c26313 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.1
  have c26314 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26315 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_10
  simp only [← c26313, ← c26314, ← c26315] at e_416_10
  have hr := e_416_10
  linear_combination hr

theorem publicBatchWrapper86_f7974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 47) = a (.wire 41 71) * a (.virt 8269) := by
  have c26316 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26317 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26318 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_11
  simp only [← c26316, ← c26317, ← c26318] at e_416_11
  have hr := e_416_11
  linear_combination hr

theorem publicBatchWrapper86_f7975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 51) = a (.wire 41 71) * a (.virt 8271) := by
  have c26319 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26320 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26321 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_12
  simp only [← c26319, ← c26320, ← c26321] at e_416_12
  have hr := e_416_12
  linear_combination hr

theorem publicBatchWrapper86_f7976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 55) = a (.wire 41 71) * a (.virt 8272) := by
  have c26322 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26323 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26324 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_13
  simp only [← c26322, ← c26323, ← c26324] at e_416_13
  have hr := e_416_13
  linear_combination hr

theorem publicBatchWrapper86_f7977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 59) = a (.wire 41 71) * a (.virt 8273) := by
  have c26325 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26326 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26327 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_14
  simp only [← c26325, ← c26326, ← c26327] at e_416_14
  have hr := e_416_14
  linear_combination hr

theorem publicBatchWrapper86_f7978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 63) = a (.wire 41 71) * a (.virt 8274) := by
  have c26328 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26329 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26330 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_15
  simp only [← c26328, ← c26329, ← c26330] at e_416_15
  have hr := e_416_15
  linear_combination hr

theorem publicBatchWrapper86_f7979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 67) = a (.wire 41 71) * a (.virt 8276) := by
  have c26331 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26332 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26333 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_16
  simp only [← c26331, ← c26332, ← c26333] at e_416_16
  have hr := e_416_16
  linear_combination hr

theorem publicBatchWrapper86_f7980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 71) = a (.wire 41 71) * a (.virt 8277) := by
  have c26334 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26335 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26336 := (publicBatchWrapper86_copies823 a h).1
  have e_416_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_17
  simp only [← c26334, ← c26335, ← c26336] at e_416_17
  have hr := e_416_17
  linear_combination hr

theorem publicBatchWrapper86_f7981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 75) = a (.wire 41 71) * a (.virt 8278) := by
  have c26337 := (publicBatchWrapper86_copies823 a h).2.1
  have c26338 := (publicBatchWrapper86_copies823 a h).2.2.1
  have c26339 := (publicBatchWrapper86_copies823 a h).2.2.2.1
  have e_416_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_18
  simp only [← c26337, ← c26338, ← c26339] at e_416_18
  have hr := e_416_18
  linear_combination hr

theorem publicBatchWrapper86_f7982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 79) = a (.wire 41 71) * a (.virt 8279) := by
  have c26340 := (publicBatchWrapper86_copies823 a h).2.2.2.2.1
  have c26341 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.1
  have c26342 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.1
  have e_416_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_19
  simp only [← c26340, ← c26341, ← c26342] at e_416_19
  have hr := e_416_19
  linear_combination hr

theorem publicBatchWrapper86_f7983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 3) = a (.wire 41 71) * a (.virt 8281) := by
  have c26343 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.1
  have c26344 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.1
  have c26345 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.1
  have e_417_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_0
  simp only [← c26343, ← c26344, ← c26345] at e_417_0
  have hr := e_417_0
  linear_combination hr

theorem publicBatchWrapper86_f7984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 7) = a (.wire 41 71) * a (.virt 8282) := by
  have c26346 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26347 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26348 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_1
  simp only [← c26346, ← c26347, ← c26348] at e_417_1
  have hr := e_417_1
  linear_combination hr

theorem publicBatchWrapper86_f7985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 11) = a (.wire 41 71) * a (.virt 8283) := by
  have c26349 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26350 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26351 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_2
  simp only [← c26349, ← c26350, ← c26351] at e_417_2
  have hr := e_417_2
  linear_combination hr

theorem publicBatchWrapper86_f7986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 15) = a (.wire 41 71) * a (.virt 8284) := by
  have c26352 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26353 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26354 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_3
  simp only [← c26352, ← c26353, ← c26354] at e_417_3
  have hr := e_417_3
  linear_combination hr

theorem publicBatchWrapper86_f7987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 19) = a (.wire 41 71) * a (.virt 8286) := by
  have c26355 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26356 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26357 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_4
  simp only [← c26355, ← c26356, ← c26357] at e_417_4
  have hr := e_417_4
  linear_combination hr

theorem publicBatchWrapper86_f7988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 23) = a (.wire 41 71) * a (.virt 8287) := by
  have c26358 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26359 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26360 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_5
  simp only [← c26358, ← c26359, ← c26360] at e_417_5
  have hr := e_417_5
  linear_combination hr

theorem publicBatchWrapper86_f7989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 27) = a (.wire 41 71) * a (.virt 8288) := by
  have c26361 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26362 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26363 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_6
  simp only [← c26361, ← c26362, ← c26363] at e_417_6
  have hr := e_417_6
  linear_combination hr

theorem publicBatchWrapper86_f7990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 31) = a (.wire 41 71) * a (.virt 8289) := by
  have c26364 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26365 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26366 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_7
  simp only [← c26364, ← c26365, ← c26366] at e_417_7
  have hr := e_417_7
  linear_combination hr

theorem publicBatchWrapper86_f7991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 35) = a (.wire 41 71) * a (.virt 8291) := by
  have c26367 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26368 := (publicBatchWrapper86_copies824 a h).1
  have c26369 := (publicBatchWrapper86_copies824 a h).2.1
  have e_417_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_8
  simp only [← c26367, ← c26368, ← c26369] at e_417_8
  have hr := e_417_8
  linear_combination hr

theorem publicBatchWrapper86_f7992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 39) = a (.wire 41 71) * a (.virt 8292) := by
  have c26370 := (publicBatchWrapper86_copies824 a h).2.2.1
  have c26371 := (publicBatchWrapper86_copies824 a h).2.2.2.1
  have c26372 := (publicBatchWrapper86_copies824 a h).2.2.2.2.1
  have e_417_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_9
  simp only [← c26370, ← c26371, ← c26372] at e_417_9
  have hr := e_417_9
  linear_combination hr

theorem publicBatchWrapper86_f7993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 43) = a (.wire 41 71) * a (.virt 8293) := by
  have c26373 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.1
  have c26374 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.1
  have c26375 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.1
  have e_417_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_10
  simp only [← c26373, ← c26374, ← c26375] at e_417_10
  have hr := e_417_10
  linear_combination hr

theorem publicBatchWrapper86_f7994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 47) = a (.wire 41 71) * a (.virt 8294) := by
  have c26376 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.1
  have c26377 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.1
  have c26378 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_417_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_11
  simp only [← c26376, ← c26377, ← c26378] at e_417_11
  have hr := e_417_11
  linear_combination hr

theorem publicBatchWrapper86_f7995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 51) = a (.wire 41 71) * a (.virt 8296) := by
  have c26379 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26380 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26381 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_12
  simp only [← c26379, ← c26380, ← c26381] at e_417_12
  have hr := e_417_12
  linear_combination hr

theorem publicBatchWrapper86_f7996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 55) = a (.wire 41 71) * a (.virt 8297) := by
  have c26382 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26383 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26384 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_13
  simp only [← c26382, ← c26383, ← c26384] at e_417_13
  have hr := e_417_13
  linear_combination hr

theorem publicBatchWrapper86_f7997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 59) = a (.wire 41 71) * a (.virt 8298) := by
  have c26385 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26386 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26387 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_14
  simp only [← c26385, ← c26386, ← c26387] at e_417_14
  have hr := e_417_14
  linear_combination hr

theorem publicBatchWrapper86_f7998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 63) = a (.wire 41 71) * a (.virt 8299) := by
  have c26388 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26389 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26390 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_15
  simp only [← c26388, ← c26389, ← c26390] at e_417_15
  have hr := e_417_15
  linear_combination hr

theorem publicBatchWrapper86_f7999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 67) = a (.wire 41 71) * a (.virt 8301) := by
  have c26391 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26392 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26393 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_16
  simp only [← c26391, ← c26392, ← c26393] at e_417_16
  have hr := e_417_16
  linear_combination hr

theorem publicBatchWrapper86_f8000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 71) = a (.wire 41 71) * a (.virt 8302) := by
  have c26394 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26395 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26396 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_17
  simp only [← c26394, ← c26395, ← c26396] at e_417_17
  have hr := e_417_17
  linear_combination hr

theorem publicBatchWrapper86_f8001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 75) = a (.wire 41 71) * a (.virt 8303) := by
  have c26397 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26398 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26399 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_417_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_18
  simp only [← c26397, ← c26398, ← c26399] at e_417_18
  have hr := e_417_18
  linear_combination hr

theorem publicBatchWrapper86_f8002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 79) = a (.wire 41 71) * a (.virt 8304) := by
  have c26400 := (publicBatchWrapper86_copies825 a h).1
  have c26401 := (publicBatchWrapper86_copies825 a h).2.1
  have c26402 := (publicBatchWrapper86_copies825 a h).2.2.1
  have e_417_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_19
  simp only [← c26400, ← c26401, ← c26402] at e_417_19
  have hr := e_417_19
  linear_combination hr

theorem publicBatchWrapper86_f8003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 3) = a (.wire 41 71) * a (.virt 8306) := by
  have c26403 := (publicBatchWrapper86_copies825 a h).2.2.2.1
  have c26404 := (publicBatchWrapper86_copies825 a h).2.2.2.2.1
  have c26405 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.1
  have e_418_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_0
  simp only [← c26403, ← c26404, ← c26405] at e_418_0
  have hr := e_418_0
  linear_combination hr

theorem publicBatchWrapper86_f8004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 7) = a (.wire 41 71) * a (.virt 8307) := by
  have c26406 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.1
  have c26407 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.1
  have c26408 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.1
  have e_418_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_1
  simp only [← c26406, ← c26407, ← c26408] at e_418_1
  have hr := e_418_1
  linear_combination hr

theorem publicBatchWrapper86_f8005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 11) = a (.wire 41 71) * a (.virt 8308) := by
  have c26409 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.1
  have c26410 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26411 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_2
  simp only [← c26409, ← c26410, ← c26411] at e_418_2
  have hr := e_418_2
  linear_combination hr

theorem publicBatchWrapper86_f8006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 15) = a (.wire 41 71) * a (.virt 8309) := by
  have c26412 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26413 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26414 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_3
  simp only [← c26412, ← c26413, ← c26414] at e_418_3
  have hr := e_418_3
  linear_combination hr

theorem publicBatchWrapper86_f8007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 19) = a (.wire 41 71) * a (.virt 8311) := by
  have c26415 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26416 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26417 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_4
  simp only [← c26415, ← c26416, ← c26417] at e_418_4
  have hr := e_418_4
  linear_combination hr

theorem publicBatchWrapper86_f8008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 23) = a (.wire 41 71) * a (.virt 8312) := by
  have c26418 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26419 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26420 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_5
  simp only [← c26418, ← c26419, ← c26420] at e_418_5
  have hr := e_418_5
  linear_combination hr

theorem publicBatchWrapper86_f8009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 27) = a (.wire 41 71) * a (.virt 8313) := by
  have c26421 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26422 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26423 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_6
  simp only [← c26421, ← c26422, ← c26423] at e_418_6
  have hr := e_418_6
  linear_combination hr

theorem publicBatchWrapper86_f8010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 31) = a (.wire 41 71) * a (.virt 8314) := by
  have c26424 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26425 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26426 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_7
  simp only [← c26424, ← c26425, ← c26426] at e_418_7
  have hr := e_418_7
  linear_combination hr

theorem publicBatchWrapper86_f8011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 35) = a (.wire 41 71) * a (.virt 8316) := by
  have c26427 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26428 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26429 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_8
  simp only [← c26427, ← c26428, ← c26429] at e_418_8
  have hr := e_418_8
  linear_combination hr

theorem publicBatchWrapper86_f8012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 39) = a (.wire 41 71) * a (.virt 8317) := by
  have c26430 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26431 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26432 := (publicBatchWrapper86_copies826 a h).1
  have e_418_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_9
  simp only [← c26430, ← c26431, ← c26432] at e_418_9
  have hr := e_418_9
  linear_combination hr

theorem publicBatchWrapper86_f8013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 43) = a (.wire 41 71) * a (.virt 8318) := by
  have c26433 := (publicBatchWrapper86_copies826 a h).2.1
  have c26434 := (publicBatchWrapper86_copies826 a h).2.2.1
  have c26435 := (publicBatchWrapper86_copies826 a h).2.2.2.1
  have e_418_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_10
  simp only [← c26433, ← c26434, ← c26435] at e_418_10
  have hr := e_418_10
  linear_combination hr

theorem publicBatchWrapper86_f8014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 47) = a (.wire 41 71) * a (.virt 8319) := by
  have c26436 := (publicBatchWrapper86_copies826 a h).2.2.2.2.1
  have c26437 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.1
  have c26438 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.1
  have e_418_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_11
  simp only [← c26436, ← c26437, ← c26438] at e_418_11
  have hr := e_418_11
  linear_combination hr

theorem publicBatchWrapper86_f8015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 51) = a (.wire 41 71) * a (.virt 8321) := by
  have c26439 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.1
  have c26440 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.1
  have c26441 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.1
  have e_418_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_12
  simp only [← c26439, ← c26440, ← c26441] at e_418_12
  have hr := e_418_12
  linear_combination hr

theorem publicBatchWrapper86_f8016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 55) = a (.wire 41 71) * a (.virt 8322) := by
  have c26442 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26443 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26444 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_13
  simp only [← c26442, ← c26443, ← c26444] at e_418_13
  have hr := e_418_13
  linear_combination hr

theorem publicBatchWrapper86_f8017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 59) = a (.wire 41 71) * a (.virt 8323) := by
  have c26445 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26446 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26447 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_14
  simp only [← c26445, ← c26446, ← c26447] at e_418_14
  have hr := e_418_14
  linear_combination hr

theorem publicBatchWrapper86_f8018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 63) = a (.wire 41 71) * a (.virt 8324) := by
  have c26448 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26449 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26450 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_15
  simp only [← c26448, ← c26449, ← c26450] at e_418_15
  have hr := e_418_15
  linear_combination hr

theorem publicBatchWrapper86_f8019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 67) = a (.wire 41 71) * a (.virt 8326) := by
  have c26451 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26452 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26453 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_16
  simp only [← c26451, ← c26452, ← c26453] at e_418_16
  have hr := e_418_16
  linear_combination hr

theorem publicBatchWrapper86_f8020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 71) = a (.wire 41 71) * a (.virt 8327) := by
  have c26454 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26455 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26456 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_17
  simp only [← c26454, ← c26455, ← c26456] at e_418_17
  have hr := e_418_17
  linear_combination hr

theorem publicBatchWrapper86_f8021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 75) = a (.wire 41 71) * a (.virt 8328) := by
  have c26457 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26458 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26459 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_18
  simp only [← c26457, ← c26458, ← c26459] at e_418_18
  have hr := e_418_18
  linear_combination hr

theorem publicBatchWrapper86_f8022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 79) = a (.wire 41 71) * a (.virt 8329) := by
  have c26460 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26461 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26462 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_19
  simp only [← c26460, ← c26461, ← c26462] at e_418_19
  have hr := e_418_19
  linear_combination hr

theorem publicBatchWrapper86_f8023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 3) = a (.wire 41 71) * a (.virt 8331) := by
  have c26463 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26464 := (publicBatchWrapper86_copies827 a h).1
  have c26465 := (publicBatchWrapper86_copies827 a h).2.1
  have e_419_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_0
  simp only [← c26463, ← c26464, ← c26465] at e_419_0
  have hr := e_419_0
  linear_combination hr

theorem publicBatchWrapper86_f8024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 7) = a (.wire 41 71) * a (.virt 8332) := by
  have c26466 := (publicBatchWrapper86_copies827 a h).2.2.1
  have c26467 := (publicBatchWrapper86_copies827 a h).2.2.2.1
  have c26468 := (publicBatchWrapper86_copies827 a h).2.2.2.2.1
  have e_419_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_1
  simp only [← c26466, ← c26467, ← c26468] at e_419_1
  have hr := e_419_1
  linear_combination hr

theorem publicBatchWrapper86_f8025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 11) = a (.wire 41 71) * a (.virt 8333) := by
  have c26469 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.1
  have c26470 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.1
  have c26471 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.1
  have e_419_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_2
  simp only [← c26469, ← c26470, ← c26471] at e_419_2
  have hr := e_419_2
  linear_combination hr

theorem publicBatchWrapper86_f8026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 15) = a (.wire 41 71) * a (.virt 8334) := by
  have c26472 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.1
  have c26473 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.1
  have c26474 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_419_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_3
  simp only [← c26472, ← c26473, ← c26474] at e_419_3
  have hr := e_419_3
  linear_combination hr

theorem publicBatchWrapper86_f8027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 19) = a (.wire 41 71) * a (.virt 8336) := by
  have c26475 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26476 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26477 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_4
  simp only [← c26475, ← c26476, ← c26477] at e_419_4
  have hr := e_419_4
  linear_combination hr

theorem publicBatchWrapper86_f8028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 23) = a (.wire 41 71) * a (.virt 8337) := by
  have c26478 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26479 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26480 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_5
  simp only [← c26478, ← c26479, ← c26480] at e_419_5
  have hr := e_419_5
  linear_combination hr

theorem publicBatchWrapper86_f8029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 27) = a (.wire 41 71) * a (.virt 8338) := by
  have c26481 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26482 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26483 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_6
  simp only [← c26481, ← c26482, ← c26483] at e_419_6
  have hr := e_419_6
  linear_combination hr

theorem publicBatchWrapper86_f8030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 31) = a (.wire 41 71) * a (.virt 8339) := by
  have c26484 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26485 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26486 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_7
  simp only [← c26484, ← c26485, ← c26486] at e_419_7
  have hr := e_419_7
  linear_combination hr

theorem publicBatchWrapper86_f8031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 35) = a (.wire 41 71) * a (.virt 8341) := by
  have c26487 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26488 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26489 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_8
  simp only [← c26487, ← c26488, ← c26489] at e_419_8
  have hr := e_419_8
  linear_combination hr

theorem publicBatchWrapper86_f8032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 39) = a (.wire 41 71) * a (.virt 8342) := by
  have c26490 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26491 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26492 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_9
  simp only [← c26490, ← c26491, ← c26492] at e_419_9
  have hr := e_419_9
  linear_combination hr

theorem publicBatchWrapper86_f8033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 43) = a (.wire 41 71) * a (.virt 8343) := by
  have c26493 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26494 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26495 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_419_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_10
  simp only [← c26493, ← c26494, ← c26495] at e_419_10
  have hr := e_419_10
  linear_combination hr

theorem publicBatchWrapper86_f8034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 47) = a (.wire 41 71) * a (.virt 8344) := by
  have c26496 := (publicBatchWrapper86_copies828 a h).1
  have c26497 := (publicBatchWrapper86_copies828 a h).2.1
  have c26498 := (publicBatchWrapper86_copies828 a h).2.2.1
  have e_419_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_11
  simp only [← c26496, ← c26497, ← c26498] at e_419_11
  have hr := e_419_11
  linear_combination hr

theorem publicBatchWrapper86_f8035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 51) = a (.wire 41 71) * a (.virt 8346) := by
  have c26499 := (publicBatchWrapper86_copies828 a h).2.2.2.1
  have c26500 := (publicBatchWrapper86_copies828 a h).2.2.2.2.1
  have c26501 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.1
  have e_419_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_12
  simp only [← c26499, ← c26500, ← c26501] at e_419_12
  have hr := e_419_12
  linear_combination hr

theorem publicBatchWrapper86_f8036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 55) = a (.wire 41 71) * a (.virt 8347) := by
  have c26502 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.1
  have c26503 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.1
  have c26504 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.1
  have e_419_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_13
  simp only [← c26502, ← c26503, ← c26504] at e_419_13
  have hr := e_419_13
  linear_combination hr

theorem publicBatchWrapper86_f8037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 59) = a (.wire 41 71) * a (.virt 8348) := by
  have c26505 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.1
  have c26506 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26507 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_14
  simp only [← c26505, ← c26506, ← c26507] at e_419_14
  have hr := e_419_14
  linear_combination hr

theorem publicBatchWrapper86_f8038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 63) = a (.wire 41 71) * a (.virt 8349) := by
  have c26508 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26509 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26510 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_15
  simp only [← c26508, ← c26509, ← c26510] at e_419_15
  have hr := e_419_15
  linear_combination hr

theorem publicBatchWrapper86_f8039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 67) = a (.wire 41 71) * a (.virt 8351) := by
  have c26511 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26512 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26513 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_16
  simp only [← c26511, ← c26512, ← c26513] at e_419_16
  have hr := e_419_16
  linear_combination hr

theorem publicBatchWrapper86_f8040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 71) = a (.wire 41 71) * a (.virt 8352) := by
  have c26514 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26515 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26516 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_17
  simp only [← c26514, ← c26515, ← c26516] at e_419_17
  have hr := e_419_17
  linear_combination hr

theorem publicBatchWrapper86_f8041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 75) = a (.wire 41 71) * a (.virt 8353) := by
  have c26517 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26518 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26519 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_18
  simp only [← c26517, ← c26518, ← c26519] at e_419_18
  have hr := e_419_18
  linear_combination hr

theorem publicBatchWrapper86_f8042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 79) = a (.wire 41 71) * a (.virt 8354) := by
  have c26520 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26521 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26522 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_19
  simp only [← c26520, ← c26521, ← c26522] at e_419_19
  have hr := e_419_19
  linear_combination hr

theorem publicBatchWrapper86_f8043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 3) = a (.wire 41 71) * a (.virt 8356) := by
  have c26523 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26524 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26525 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_0
  simp only [← c26523, ← c26524, ← c26525] at e_420_0
  have hr := e_420_0
  linear_combination hr

theorem publicBatchWrapper86_f8044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 7) = a (.wire 41 71) * a (.virt 8357) := by
  have c26526 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26527 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26528 := (publicBatchWrapper86_copies829 a h).1
  have e_420_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_1
  simp only [← c26526, ← c26527, ← c26528] at e_420_1
  have hr := e_420_1
  linear_combination hr

theorem publicBatchWrapper86_f8045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 11) = a (.wire 41 71) * a (.virt 8358) := by
  have c26529 := (publicBatchWrapper86_copies829 a h).2.1
  have c26530 := (publicBatchWrapper86_copies829 a h).2.2.1
  have c26531 := (publicBatchWrapper86_copies829 a h).2.2.2.1
  have e_420_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_2
  simp only [← c26529, ← c26530, ← c26531] at e_420_2
  have hr := e_420_2
  linear_combination hr

theorem publicBatchWrapper86_f8046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 15) = a (.wire 41 71) * a (.virt 8359) := by
  have c26532 := (publicBatchWrapper86_copies829 a h).2.2.2.2.1
  have c26533 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.1
  have c26534 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.1
  have e_420_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_3
  simp only [← c26532, ← c26533, ← c26534] at e_420_3
  have hr := e_420_3
  linear_combination hr

theorem publicBatchWrapper86_f8047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 19) = a (.wire 41 71) * a (.virt 8361) := by
  have c26535 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.1
  have c26536 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.1
  have c26537 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.1
  have e_420_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_4
  simp only [← c26535, ← c26536, ← c26537] at e_420_4
  have hr := e_420_4
  linear_combination hr

theorem publicBatchWrapper86_f8048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 23) = a (.wire 41 71) * a (.virt 8362) := by
  have c26538 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26539 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26540 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_5
  simp only [← c26538, ← c26539, ← c26540] at e_420_5
  have hr := e_420_5
  linear_combination hr

theorem publicBatchWrapper86_f8049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 27) = a (.wire 41 71) * a (.virt 8363) := by
  have c26541 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26542 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26543 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_6
  simp only [← c26541, ← c26542, ← c26543] at e_420_6
  have hr := e_420_6
  linear_combination hr

theorem publicBatchWrapper86_f8050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 31) = a (.wire 41 71) * a (.virt 8364) := by
  have c26544 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26545 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26546 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_7
  simp only [← c26544, ← c26545, ← c26546] at e_420_7
  have hr := e_420_7
  linear_combination hr

theorem publicBatchWrapper86_f8051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 35) = a (.wire 41 71) * a (.virt 8366) := by
  have c26547 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26548 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26549 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_8
  simp only [← c26547, ← c26548, ← c26549] at e_420_8
  have hr := e_420_8
  linear_combination hr

theorem publicBatchWrapper86_f8052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 39) = a (.wire 41 71) * a (.virt 8367) := by
  have c26550 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26551 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26552 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_9
  simp only [← c26550, ← c26551, ← c26552] at e_420_9
  have hr := e_420_9
  linear_combination hr

theorem publicBatchWrapper86_f8053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 43) = a (.wire 41 71) * a (.virt 8368) := by
  have c26553 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26554 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26555 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_10
  simp only [← c26553, ← c26554, ← c26555] at e_420_10
  have hr := e_420_10
  linear_combination hr

theorem publicBatchWrapper86_f8054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 47) = a (.wire 41 71) * a (.virt 8369) := by
  have c26556 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26557 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26558 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_11
  simp only [← c26556, ← c26557, ← c26558] at e_420_11
  have hr := e_420_11
  linear_combination hr

theorem publicBatchWrapper86_f8055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 51) = a (.wire 43 27) * a (.virt 8411) := by
  have c26559 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26560 := (publicBatchWrapper86_copies830 a h).1
  have c26561 := (publicBatchWrapper86_copies830 a h).2.1
  have e_420_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_12
  simp only [← c26559, ← c26560, ← c26561] at e_420_12
  have hr := e_420_12
  linear_combination hr

theorem publicBatchWrapper86_f8056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 55) = a (.wire 43 27) * a (.virt 8412) := by
  have c26562 := (publicBatchWrapper86_copies830 a h).2.2.1
  have c26563 := (publicBatchWrapper86_copies830 a h).2.2.2.1
  have c26564 := (publicBatchWrapper86_copies830 a h).2.2.2.2.1
  have e_420_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_13
  simp only [← c26562, ← c26563, ← c26564] at e_420_13
  have hr := e_420_13
  linear_combination hr

theorem publicBatchWrapper86_f8057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 59) = a (.wire 43 27) * a (.virt 8413) := by
  have c26565 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.1
  have c26566 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.1
  have c26567 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.1
  have e_420_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_14
  simp only [← c26565, ← c26566, ← c26567] at e_420_14
  have hr := e_420_14
  linear_combination hr

theorem publicBatchWrapper86_f8058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 63) = a (.wire 43 27) * a (.virt 8414) := by
  have c26568 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.1
  have c26569 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.1
  have c26570 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_420_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_15
  simp only [← c26568, ← c26569, ← c26570] at e_420_15
  have hr := e_420_15
  linear_combination hr

theorem publicBatchWrapper86_f8059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 67) = a (.wire 43 27) * a (.virt 8416) := by
  have c26571 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26572 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26573 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_16
  simp only [← c26571, ← c26572, ← c26573] at e_420_16
  have hr := e_420_16
  linear_combination hr

theorem publicBatchWrapper86_f8060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 71) = a (.wire 43 27) * a (.virt 8417) := by
  have c26574 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26575 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26576 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_17
  simp only [← c26574, ← c26575, ← c26576] at e_420_17
  have hr := e_420_17
  linear_combination hr

theorem publicBatchWrapper86_f8061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 75) = a (.wire 43 27) * a (.virt 8418) := by
  have c26577 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26578 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26579 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_18
  simp only [← c26577, ← c26578, ← c26579] at e_420_18
  have hr := e_420_18
  linear_combination hr

theorem publicBatchWrapper86_f8062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 79) = a (.wire 43 27) * a (.virt 8419) := by
  have c26580 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26581 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26582 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_19
  simp only [← c26580, ← c26581, ← c26582] at e_420_19
  have hr := e_420_19
  linear_combination hr

theorem publicBatchWrapper86_f8063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 3) = a (.wire 43 27) * a (.virt 8421) := by
  have c26583 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26584 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26585 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_0
  simp only [← c26583, ← c26584, ← c26585] at e_421_0
  have hr := e_421_0
  linear_combination hr

theorem publicBatchWrapper86_f8064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 7) = a (.wire 43 27) * a (.virt 8422) := by
  have c26586 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26587 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26588 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_1
  simp only [← c26586, ← c26587, ← c26588] at e_421_1
  have hr := e_421_1
  linear_combination hr

theorem publicBatchWrapper86_f8065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 11) = a (.wire 43 27) * a (.virt 8423) := by
  have c26589 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26590 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26591 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_421_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_2
  simp only [← c26589, ← c26590, ← c26591] at e_421_2
  have hr := e_421_2
  linear_combination hr

theorem publicBatchWrapper86_f8066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 15) = a (.wire 43 27) * a (.virt 8424) := by
  have c26592 := (publicBatchWrapper86_copies831 a h).1
  have c26593 := (publicBatchWrapper86_copies831 a h).2.1
  have c26594 := (publicBatchWrapper86_copies831 a h).2.2.1
  have e_421_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_3
  simp only [← c26592, ← c26593, ← c26594] at e_421_3
  have hr := e_421_3
  linear_combination hr

theorem publicBatchWrapper86_f8067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 19) = a (.wire 43 27) * a (.virt 8426) := by
  have c26595 := (publicBatchWrapper86_copies831 a h).2.2.2.1
  have c26596 := (publicBatchWrapper86_copies831 a h).2.2.2.2.1
  have c26597 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.1
  have e_421_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_4
  simp only [← c26595, ← c26596, ← c26597] at e_421_4
  have hr := e_421_4
  linear_combination hr

theorem publicBatchWrapper86_f8068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 23) = a (.wire 43 27) * a (.virt 8427) := by
  have c26598 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.1
  have c26599 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.1
  have c26600 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.1
  have e_421_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_5
  simp only [← c26598, ← c26599, ← c26600] at e_421_5
  have hr := e_421_5
  linear_combination hr

theorem publicBatchWrapper86_f8069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 27) = a (.wire 43 27) * a (.virt 8428) := by
  have c26601 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.1
  have c26602 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26603 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_6
  simp only [← c26601, ← c26602, ← c26603] at e_421_6
  have hr := e_421_6
  linear_combination hr

theorem publicBatchWrapper86_f8070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 31) = a (.wire 43 27) * a (.virt 8429) := by
  have c26604 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26605 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26606 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_7
  simp only [← c26604, ← c26605, ← c26606] at e_421_7
  have hr := e_421_7
  linear_combination hr

theorem publicBatchWrapper86_f8071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 35) = a (.wire 43 27) * a (.virt 8431) := by
  have c26607 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26608 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26609 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_8
  simp only [← c26607, ← c26608, ← c26609] at e_421_8
  have hr := e_421_8
  linear_combination hr

theorem publicBatchWrapper86_f8072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 39) = a (.wire 43 27) * a (.virt 8432) := by
  have c26610 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26611 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26612 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_9
  simp only [← c26610, ← c26611, ← c26612] at e_421_9
  have hr := e_421_9
  linear_combination hr

theorem publicBatchWrapper86_f8073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 43) = a (.wire 43 27) * a (.virt 8433) := by
  have c26613 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26614 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26615 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_10
  simp only [← c26613, ← c26614, ← c26615] at e_421_10
  have hr := e_421_10
  linear_combination hr

theorem publicBatchWrapper86_f8074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 47) = a (.wire 43 27) * a (.virt 8434) := by
  have c26616 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26617 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26618 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_11
  simp only [← c26616, ← c26617, ← c26618] at e_421_11
  have hr := e_421_11
  linear_combination hr

theorem publicBatchWrapper86_f8075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 51) = a (.wire 43 27) * a (.virt 8436) := by
  have c26619 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26620 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26621 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_12
  simp only [← c26619, ← c26620, ← c26621] at e_421_12
  have hr := e_421_12
  linear_combination hr

theorem publicBatchWrapper86_f8076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 55) = a (.wire 43 27) * a (.virt 8437) := by
  have c26622 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26623 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26624 := (publicBatchWrapper86_copies832 a h).1
  have e_421_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_13
  simp only [← c26622, ← c26623, ← c26624] at e_421_13
  have hr := e_421_13
  linear_combination hr

theorem publicBatchWrapper86_f8077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 59) = a (.wire 43 27) * a (.virt 8438) := by
  have c26625 := (publicBatchWrapper86_copies832 a h).2.1
  have c26626 := (publicBatchWrapper86_copies832 a h).2.2.1
  have c26627 := (publicBatchWrapper86_copies832 a h).2.2.2.1
  have e_421_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_14
  simp only [← c26625, ← c26626, ← c26627] at e_421_14
  have hr := e_421_14
  linear_combination hr

theorem publicBatchWrapper86_f8078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 63) = a (.wire 43 27) * a (.virt 8439) := by
  have c26628 := (publicBatchWrapper86_copies832 a h).2.2.2.2.1
  have c26629 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.1
  have c26630 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.1
  have e_421_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_15
  simp only [← c26628, ← c26629, ← c26630] at e_421_15
  have hr := e_421_15
  linear_combination hr

theorem publicBatchWrapper86_f8079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 67) = a (.wire 43 27) * a (.virt 8441) := by
  have c26631 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.1
  have c26632 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.1
  have c26633 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.1
  have e_421_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_16
  simp only [← c26631, ← c26632, ← c26633] at e_421_16
  have hr := e_421_16
  linear_combination hr

theorem publicBatchWrapper86_f8080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 71) = a (.wire 43 27) * a (.virt 8442) := by
  have c26634 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26635 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26636 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_17
  simp only [← c26634, ← c26635, ← c26636] at e_421_17
  have hr := e_421_17
  linear_combination hr

theorem publicBatchWrapper86_f8081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 75) = a (.wire 43 27) * a (.virt 8443) := by
  have c26637 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26638 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26639 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_18
  simp only [← c26637, ← c26638, ← c26639] at e_421_18
  have hr := e_421_18
  linear_combination hr

theorem publicBatchWrapper86_f8082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 79) = a (.wire 43 27) * a (.virt 8444) := by
  have c26640 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26641 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26642 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_19
  simp only [← c26640, ← c26641, ← c26642] at e_421_19
  have hr := e_421_19
  linear_combination hr

theorem publicBatchWrapper86_f8083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 3) = a (.wire 43 27) * a (.virt 8446) := by
  have c26643 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26644 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26645 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_0
  simp only [← c26643, ← c26644, ← c26645] at e_422_0
  have hr := e_422_0
  linear_combination hr

theorem publicBatchWrapper86_f8084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 7) = a (.wire 43 27) * a (.virt 8447) := by
  have c26646 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26647 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26648 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_1
  simp only [← c26646, ← c26647, ← c26648] at e_422_1
  have hr := e_422_1
  linear_combination hr

theorem publicBatchWrapper86_f8085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 11) = a (.wire 43 27) * a (.virt 8448) := by
  have c26649 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26650 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26651 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_2
  simp only [← c26649, ← c26650, ← c26651] at e_422_2
  have hr := e_422_2
  linear_combination hr

theorem publicBatchWrapper86_f8086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 15) = a (.wire 43 27) * a (.virt 8449) := by
  have c26652 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26653 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26654 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_3
  simp only [← c26652, ← c26653, ← c26654] at e_422_3
  have hr := e_422_3
  linear_combination hr

theorem publicBatchWrapper86_f8087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 19) = a (.wire 43 27) * a (.virt 8451) := by
  have c26655 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26656 := (publicBatchWrapper86_copies833 a h).1
  have c26657 := (publicBatchWrapper86_copies833 a h).2.1
  have e_422_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_4
  simp only [← c26655, ← c26656, ← c26657] at e_422_4
  have hr := e_422_4
  linear_combination hr

theorem publicBatchWrapper86_f8088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 23) = a (.wire 43 27) * a (.virt 8452) := by
  have c26658 := (publicBatchWrapper86_copies833 a h).2.2.1
  have c26659 := (publicBatchWrapper86_copies833 a h).2.2.2.1
  have c26660 := (publicBatchWrapper86_copies833 a h).2.2.2.2.1
  have e_422_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_5
  simp only [← c26658, ← c26659, ← c26660] at e_422_5
  have hr := e_422_5
  linear_combination hr

theorem publicBatchWrapper86_f8089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 27) = a (.wire 43 27) * a (.virt 8453) := by
  have c26661 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.1
  have c26662 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.1
  have c26663 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.1
  have e_422_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_6
  simp only [← c26661, ← c26662, ← c26663] at e_422_6
  have hr := e_422_6
  linear_combination hr

theorem publicBatchWrapper86_f8090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 31) = a (.wire 43 27) * a (.virt 8454) := by
  have c26664 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.1
  have c26665 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.1
  have c26666 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_422_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_7
  simp only [← c26664, ← c26665, ← c26666] at e_422_7
  have hr := e_422_7
  linear_combination hr

theorem publicBatchWrapper86_f8091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 35) = a (.wire 43 27) * a (.virt 8456) := by
  have c26667 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26668 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26669 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_8
  simp only [← c26667, ← c26668, ← c26669] at e_422_8
  have hr := e_422_8
  linear_combination hr

theorem publicBatchWrapper86_f8092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 39) = a (.wire 43 27) * a (.virt 8457) := by
  have c26670 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26671 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26672 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_9
  simp only [← c26670, ← c26671, ← c26672] at e_422_9
  have hr := e_422_9
  linear_combination hr

theorem publicBatchWrapper86_f8093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 43) = a (.wire 43 27) * a (.virt 8458) := by
  have c26673 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26674 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26675 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_10
  simp only [← c26673, ← c26674, ← c26675] at e_422_10
  have hr := e_422_10
  linear_combination hr

theorem publicBatchWrapper86_f8094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 47) = a (.wire 43 27) * a (.virt 8459) := by
  have c26676 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26677 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26678 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_11
  simp only [← c26676, ← c26677, ← c26678] at e_422_11
  have hr := e_422_11
  linear_combination hr

theorem publicBatchWrapper86_f8095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 51) = a (.wire 43 27) * a (.virt 8461) := by
  have c26679 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26680 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26681 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_12
  simp only [← c26679, ← c26680, ← c26681] at e_422_12
  have hr := e_422_12
  linear_combination hr

theorem publicBatchWrapper86_f8096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 55) = a (.wire 43 27) * a (.virt 8462) := by
  have c26682 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26683 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26684 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_13
  simp only [← c26682, ← c26683, ← c26684] at e_422_13
  have hr := e_422_13
  linear_combination hr

theorem publicBatchWrapper86_f8097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 59) = a (.wire 43 27) * a (.virt 8463) := by
  have c26685 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26686 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26687 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_422_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_14
  simp only [← c26685, ← c26686, ← c26687] at e_422_14
  have hr := e_422_14
  linear_combination hr

theorem publicBatchWrapper86_f8098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 63) = a (.wire 43 27) * a (.virt 8464) := by
  have c26688 := (publicBatchWrapper86_copies834 a h).1
  have c26689 := (publicBatchWrapper86_copies834 a h).2.1
  have c26690 := (publicBatchWrapper86_copies834 a h).2.2.1
  have e_422_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_15
  simp only [← c26688, ← c26689, ← c26690] at e_422_15
  have hr := e_422_15
  linear_combination hr

theorem publicBatchWrapper86_f8099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 67) = a (.wire 43 27) * a (.virt 8466) := by
  have c26691 := (publicBatchWrapper86_copies834 a h).2.2.2.1
  have c26692 := (publicBatchWrapper86_copies834 a h).2.2.2.2.1
  have c26693 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.1
  have e_422_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_16
  simp only [← c26691, ← c26692, ← c26693] at e_422_16
  have hr := e_422_16
  linear_combination hr

theorem publicBatchWrapper86_f8100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 71) = a (.wire 43 27) * a (.virt 8467) := by
  have c26694 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.1
  have c26695 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.1
  have c26696 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.1
  have e_422_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_17
  simp only [← c26694, ← c26695, ← c26696] at e_422_17
  have hr := e_422_17
  linear_combination hr

theorem publicBatchWrapper86_f8101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 75) = a (.wire 43 27) * a (.virt 8468) := by
  have c26697 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.1
  have c26698 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26699 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_18
  simp only [← c26697, ← c26698, ← c26699] at e_422_18
  have hr := e_422_18
  linear_combination hr

theorem publicBatchWrapper86_f8102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 79) = a (.wire 43 27) * a (.virt 8469) := by
  have c26700 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26701 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26702 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_19
  simp only [← c26700, ← c26701, ← c26702] at e_422_19
  have hr := e_422_19
  linear_combination hr

theorem publicBatchWrapper86_f8103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 3) = a (.wire 43 27) * a (.virt 8471) := by
  have c26703 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26704 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26705 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_0
  simp only [← c26703, ← c26704, ← c26705] at e_423_0
  have hr := e_423_0
  linear_combination hr

theorem publicBatchWrapper86_f8104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 7) = a (.wire 43 27) * a (.virt 8472) := by
  have c26706 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26707 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26708 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_1
  simp only [← c26706, ← c26707, ← c26708] at e_423_1
  have hr := e_423_1
  linear_combination hr

theorem publicBatchWrapper86_f8105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 11) = a (.wire 43 27) * a (.virt 8473) := by
  have c26709 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26710 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26711 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_2
  simp only [← c26709, ← c26710, ← c26711] at e_423_2
  have hr := e_423_2
  linear_combination hr

theorem publicBatchWrapper86_f8106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 15) = a (.wire 43 27) * a (.virt 8474) := by
  have c26712 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26713 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26714 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_3
  simp only [← c26712, ← c26713, ← c26714] at e_423_3
  have hr := e_423_3
  linear_combination hr

theorem publicBatchWrapper86_f8107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 19) = a (.wire 43 27) * a (.virt 8476) := by
  have c26715 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26716 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26717 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_4
  simp only [← c26715, ← c26716, ← c26717] at e_423_4
  have hr := e_423_4
  linear_combination hr

theorem publicBatchWrapper86_f8108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 23) = a (.wire 43 27) * a (.virt 8477) := by
  have c26718 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26719 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26720 := (publicBatchWrapper86_copies835 a h).1
  have e_423_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_5
  simp only [← c26718, ← c26719, ← c26720] at e_423_5
  have hr := e_423_5
  linear_combination hr

theorem publicBatchWrapper86_f8109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 27) = a (.wire 43 27) * a (.virt 8478) := by
  have c26721 := (publicBatchWrapper86_copies835 a h).2.1
  have c26722 := (publicBatchWrapper86_copies835 a h).2.2.1
  have c26723 := (publicBatchWrapper86_copies835 a h).2.2.2.1
  have e_423_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_6
  simp only [← c26721, ← c26722, ← c26723] at e_423_6
  have hr := e_423_6
  linear_combination hr

theorem publicBatchWrapper86_f8110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 31) = a (.wire 43 27) * a (.virt 8479) := by
  have c26724 := (publicBatchWrapper86_copies835 a h).2.2.2.2.1
  have c26725 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.1
  have c26726 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.1
  have e_423_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_7
  simp only [← c26724, ← c26725, ← c26726] at e_423_7
  have hr := e_423_7
  linear_combination hr

theorem publicBatchWrapper86_f8111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 35) = a (.wire 43 27) * a (.virt 8481) := by
  have c26727 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.1
  have c26728 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.1
  have c26729 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.1
  have e_423_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_8
  simp only [← c26727, ← c26728, ← c26729] at e_423_8
  have hr := e_423_8
  linear_combination hr

theorem publicBatchWrapper86_f8112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 39) = a (.wire 43 27) * a (.virt 8482) := by
  have c26730 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26731 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26732 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_9
  simp only [← c26730, ← c26731, ← c26732] at e_423_9
  have hr := e_423_9
  linear_combination hr

theorem publicBatchWrapper86_f8113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 43) = a (.wire 43 27) * a (.virt 8483) := by
  have c26733 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26734 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26735 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_10
  simp only [← c26733, ← c26734, ← c26735] at e_423_10
  have hr := e_423_10
  linear_combination hr

theorem publicBatchWrapper86_f8114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 47) = a (.wire 43 27) * a (.virt 8484) := by
  have c26736 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26737 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26738 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_11
  simp only [← c26736, ← c26737, ← c26738] at e_423_11
  have hr := e_423_11
  linear_combination hr

theorem publicBatchWrapper86_f8115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 51) = a (.wire 43 27) * a (.virt 8486) := by
  have c26739 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26740 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26741 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_12
  simp only [← c26739, ← c26740, ← c26741] at e_423_12
  have hr := e_423_12
  linear_combination hr

theorem publicBatchWrapper86_f8116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 55) = a (.wire 43 27) * a (.virt 8487) := by
  have c26742 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26743 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26744 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_13
  simp only [← c26742, ← c26743, ← c26744] at e_423_13
  have hr := e_423_13
  linear_combination hr

theorem publicBatchWrapper86_f8117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 59) = a (.wire 43 27) * a (.virt 8488) := by
  have c26745 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26746 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26747 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_14
  simp only [← c26745, ← c26746, ← c26747] at e_423_14
  have hr := e_423_14
  linear_combination hr

theorem publicBatchWrapper86_f8118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 63) = a (.wire 43 27) * a (.virt 8489) := by
  have c26748 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26749 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26750 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_15
  simp only [← c26748, ← c26749, ← c26750] at e_423_15
  have hr := e_423_15
  linear_combination hr

theorem publicBatchWrapper86_f8119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 67) = a (.wire 43 27) * a (.virt 8491) := by
  have c26751 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26752 := (publicBatchWrapper86_copies836 a h).1
  have c26753 := (publicBatchWrapper86_copies836 a h).2.1
  have e_423_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_16
  simp only [← c26751, ← c26752, ← c26753] at e_423_16
  have hr := e_423_16
  linear_combination hr

theorem publicBatchWrapper86_f8120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 71) = a (.wire 43 27) * a (.virt 8492) := by
  have c26754 := (publicBatchWrapper86_copies836 a h).2.2.1
  have c26755 := (publicBatchWrapper86_copies836 a h).2.2.2.1
  have c26756 := (publicBatchWrapper86_copies836 a h).2.2.2.2.1
  have e_423_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_17
  simp only [← c26754, ← c26755, ← c26756] at e_423_17
  have hr := e_423_17
  linear_combination hr

theorem publicBatchWrapper86_f8121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 75) = a (.wire 43 27) * a (.virt 8493) := by
  have c26757 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.1
  have c26758 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.1
  have c26759 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.1
  have e_423_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_18
  simp only [← c26757, ← c26758, ← c26759] at e_423_18
  have hr := e_423_18
  linear_combination hr

theorem publicBatchWrapper86_f8122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 79) = a (.wire 43 27) * a (.virt 8494) := by
  have c26760 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.1
  have c26761 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.1
  have c26762 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_423_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_19
  simp only [← c26760, ← c26761, ← c26762] at e_423_19
  have hr := e_423_19
  linear_combination hr

theorem publicBatchWrapper86_f8123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 3) = a (.wire 43 27) * a (.virt 8496) := by
  have c26763 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26764 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26765 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_0
  simp only [← c26763, ← c26764, ← c26765] at e_424_0
  have hr := e_424_0
  linear_combination hr

theorem publicBatchWrapper86_f8124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 7) = a (.wire 43 27) * a (.virt 8497) := by
  have c26766 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26767 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26768 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_1
  simp only [← c26766, ← c26767, ← c26768] at e_424_1
  have hr := e_424_1
  linear_combination hr

theorem publicBatchWrapper86_f8125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 11) = a (.wire 43 27) * a (.virt 8498) := by
  have c26769 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26770 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26771 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_2
  simp only [← c26769, ← c26770, ← c26771] at e_424_2
  have hr := e_424_2
  linear_combination hr

theorem publicBatchWrapper86_f8126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 15) = a (.wire 43 27) * a (.virt 8499) := by
  have c26772 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26773 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26774 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_3
  simp only [← c26772, ← c26773, ← c26774] at e_424_3
  have hr := e_424_3
  linear_combination hr

theorem publicBatchWrapper86_f8127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 19) = a (.wire 43 27) * a (.virt 8501) := by
  have c26775 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26776 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26777 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_4
  simp only [← c26775, ← c26776, ← c26777] at e_424_4
  have hr := e_424_4
  linear_combination hr

theorem publicBatchWrapper86_f8128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 23) = a (.wire 43 27) * a (.virt 8502) := by
  have c26778 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26779 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26780 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_5
  simp only [← c26778, ← c26779, ← c26780] at e_424_5
  have hr := e_424_5
  linear_combination hr

theorem publicBatchWrapper86_f8129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 27) = a (.wire 43 27) * a (.virt 8503) := by
  have c26781 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26782 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26783 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_424_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_6
  simp only [← c26781, ← c26782, ← c26783] at e_424_6
  have hr := e_424_6
  linear_combination hr

theorem publicBatchWrapper86_f8130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 31) = a (.wire 43 27) * a (.virt 8504) := by
  have c26784 := (publicBatchWrapper86_copies837 a h).1
  have c26785 := (publicBatchWrapper86_copies837 a h).2.1
  have c26786 := (publicBatchWrapper86_copies837 a h).2.2.1
  have e_424_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_7
  simp only [← c26784, ← c26785, ← c26786] at e_424_7
  have hr := e_424_7
  linear_combination hr

theorem publicBatchWrapper86_f8131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 35) = a (.wire 43 27) * a (.virt 8506) := by
  have c26787 := (publicBatchWrapper86_copies837 a h).2.2.2.1
  have c26788 := (publicBatchWrapper86_copies837 a h).2.2.2.2.1
  have c26789 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.1
  have e_424_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_8
  simp only [← c26787, ← c26788, ← c26789] at e_424_8
  have hr := e_424_8
  linear_combination hr

theorem publicBatchWrapper86_f8132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 39) = a (.wire 43 27) * a (.virt 8507) := by
  have c26790 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.1
  have c26791 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.1
  have c26792 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.1
  have e_424_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_9
  simp only [← c26790, ← c26791, ← c26792] at e_424_9
  have hr := e_424_9
  linear_combination hr

theorem publicBatchWrapper86_f8133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 43) = a (.wire 43 27) * a (.virt 8508) := by
  have c26793 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.1
  have c26794 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26795 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_10
  simp only [← c26793, ← c26794, ← c26795] at e_424_10
  have hr := e_424_10
  linear_combination hr

theorem publicBatchWrapper86_f8134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 47) = a (.wire 43 27) * a (.virt 8509) := by
  have c26796 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26797 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26798 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_11
  simp only [← c26796, ← c26797, ← c26798] at e_424_11
  have hr := e_424_11
  linear_combination hr

theorem publicBatchWrapper86_f8135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 51) = a (.wire 43 27) * a (.virt 8511) := by
  have c26799 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26800 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26801 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_12
  simp only [← c26799, ← c26800, ← c26801] at e_424_12
  have hr := e_424_12
  linear_combination hr

theorem publicBatchWrapper86_f8136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 55) = a (.wire 43 27) * a (.virt 8512) := by
  have c26802 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26803 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26804 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_13
  simp only [← c26802, ← c26803, ← c26804] at e_424_13
  have hr := e_424_13
  linear_combination hr

theorem publicBatchWrapper86_f8137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 59) = a (.wire 43 27) * a (.virt 8513) := by
  have c26805 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26806 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26807 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_14
  simp only [← c26805, ← c26806, ← c26807] at e_424_14
  have hr := e_424_14
  linear_combination hr

theorem publicBatchWrapper86_f8138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 63) = a (.wire 43 27) * a (.virt 8514) := by
  have c26808 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26809 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26810 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_15
  simp only [← c26808, ← c26809, ← c26810] at e_424_15
  have hr := e_424_15
  linear_combination hr

theorem publicBatchWrapper86_f8139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 67) = a (.wire 43 27) * a (.virt 8516) := by
  have c26811 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26812 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26813 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_16
  simp only [← c26811, ← c26812, ← c26813] at e_424_16
  have hr := e_424_16
  linear_combination hr

theorem publicBatchWrapper86_f8140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 71) = a (.wire 43 27) * a (.virt 8517) := by
  have c26814 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26815 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26816 := (publicBatchWrapper86_copies838 a h).1
  have e_424_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_17
  simp only [← c26814, ← c26815, ← c26816] at e_424_17
  have hr := e_424_17
  linear_combination hr

theorem publicBatchWrapper86_f8141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 75) = a (.wire 43 27) * a (.virt 8518) := by
  have c26817 := (publicBatchWrapper86_copies838 a h).2.1
  have c26818 := (publicBatchWrapper86_copies838 a h).2.2.1
  have c26819 := (publicBatchWrapper86_copies838 a h).2.2.2.1
  have e_424_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_18
  simp only [← c26817, ← c26818, ← c26819] at e_424_18
  have hr := e_424_18
  linear_combination hr

theorem publicBatchWrapper86_f8142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 79) = a (.wire 43 27) * a (.virt 8519) := by
  have c26820 := (publicBatchWrapper86_copies838 a h).2.2.2.2.1
  have c26821 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.1
  have c26822 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.1
  have e_424_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_19
  simp only [← c26820, ← c26821, ← c26822] at e_424_19
  have hr := e_424_19
  linear_combination hr

theorem publicBatchWrapper86_f8143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 3) = a (.wire 43 27) * a (.virt 8521) := by
  have c26823 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.1
  have c26824 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.1
  have c26825 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.1
  have e_425_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_0
  simp only [← c26823, ← c26824, ← c26825] at e_425_0
  have hr := e_425_0
  linear_combination hr

theorem publicBatchWrapper86_f8144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 7) = a (.wire 43 27) * a (.virt 8522) := by
  have c26826 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26827 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26828 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_1
  simp only [← c26826, ← c26827, ← c26828] at e_425_1
  have hr := e_425_1
  linear_combination hr

theorem publicBatchWrapper86_f8145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 11) = a (.wire 43 27) * a (.virt 8523) := by
  have c26829 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26830 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26831 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_2
  simp only [← c26829, ← c26830, ← c26831] at e_425_2
  have hr := e_425_2
  linear_combination hr

theorem publicBatchWrapper86_f8146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 15) = a (.wire 43 27) * a (.virt 8524) := by
  have c26832 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26833 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26834 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_3
  simp only [← c26832, ← c26833, ← c26834] at e_425_3
  have hr := e_425_3
  linear_combination hr

theorem publicBatchWrapper86_f8147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 19) = a (.wire 43 27) * a (.virt 8526) := by
  have c26835 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26836 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26837 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_4
  simp only [← c26835, ← c26836, ← c26837] at e_425_4
  have hr := e_425_4
  linear_combination hr

theorem publicBatchWrapper86_f8148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 23) = a (.wire 43 27) * a (.virt 8527) := by
  have c26838 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26839 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26840 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_5
  simp only [← c26838, ← c26839, ← c26840] at e_425_5
  have hr := e_425_5
  linear_combination hr

theorem publicBatchWrapper86_f8149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 27) = a (.wire 43 27) * a (.virt 8528) := by
  have c26841 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26842 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26843 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_6
  simp only [← c26841, ← c26842, ← c26843] at e_425_6
  have hr := e_425_6
  linear_combination hr

theorem publicBatchWrapper86_f8150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 31) = a (.wire 43 27) * a (.virt 8529) := by
  have c26844 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26845 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26846 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_7
  simp only [← c26844, ← c26845, ← c26846] at e_425_7
  have hr := e_425_7
  linear_combination hr

theorem publicBatchWrapper86_f8151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 35) = a (.wire 43 27) * a (.virt 8531) := by
  have c26847 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26848 := (publicBatchWrapper86_copies839 a h).1
  have c26849 := (publicBatchWrapper86_copies839 a h).2.1
  have e_425_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_8
  simp only [← c26847, ← c26848, ← c26849] at e_425_8
  have hr := e_425_8
  linear_combination hr

theorem publicBatchWrapper86_f8152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 39) = a (.wire 43 27) * a (.virt 8532) := by
  have c26850 := (publicBatchWrapper86_copies839 a h).2.2.1
  have c26851 := (publicBatchWrapper86_copies839 a h).2.2.2.1
  have c26852 := (publicBatchWrapper86_copies839 a h).2.2.2.2.1
  have e_425_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_9
  simp only [← c26850, ← c26851, ← c26852] at e_425_9
  have hr := e_425_9
  linear_combination hr

theorem publicBatchWrapper86_f8153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 43) = a (.wire 43 27) * a (.virt 8533) := by
  have c26853 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.1
  have c26854 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.1
  have c26855 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.1
  have e_425_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_10
  simp only [← c26853, ← c26854, ← c26855] at e_425_10
  have hr := e_425_10
  linear_combination hr

theorem publicBatchWrapper86_f8154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 47) = a (.wire 43 27) * a (.virt 8534) := by
  have c26856 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.1
  have c26857 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.1
  have c26858 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_425_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_11
  simp only [← c26856, ← c26857, ← c26858] at e_425_11
  have hr := e_425_11
  linear_combination hr

theorem publicBatchWrapper86_f8155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 51) = a (.wire 43 27) * a (.virt 8536) := by
  have c26859 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26860 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26861 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_12
  simp only [← c26859, ← c26860, ← c26861] at e_425_12
  have hr := e_425_12
  linear_combination hr

theorem publicBatchWrapper86_f8156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 55) = a (.wire 43 27) * a (.virt 8537) := by
  have c26862 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26863 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26864 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_13
  simp only [← c26862, ← c26863, ← c26864] at e_425_13
  have hr := e_425_13
  linear_combination hr

theorem publicBatchWrapper86_f8157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 59) = a (.wire 43 27) * a (.virt 8538) := by
  have c26865 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26866 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26867 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_14
  simp only [← c26865, ← c26866, ← c26867] at e_425_14
  have hr := e_425_14
  linear_combination hr

theorem publicBatchWrapper86_f8158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 63) = a (.wire 43 27) * a (.virt 8539) := by
  have c26868 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26869 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26870 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_15
  simp only [← c26868, ← c26869, ← c26870] at e_425_15
  have hr := e_425_15
  linear_combination hr

theorem publicBatchWrapper86_f8159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 67) = a (.wire 43 27) * a (.virt 8541) := by
  have c26871 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26872 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26873 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_16
  simp only [← c26871, ← c26872, ← c26873] at e_425_16
  have hr := e_425_16
  linear_combination hr

theorem publicBatchWrapper86_f8160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 71) = a (.wire 43 27) * a (.virt 8542) := by
  have c26874 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26875 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26876 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_17
  simp only [← c26874, ← c26875, ← c26876] at e_425_17
  have hr := e_425_17
  linear_combination hr

theorem publicBatchWrapper86_f8161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 75) = a (.wire 43 27) * a (.virt 8543) := by
  have c26877 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26878 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26879 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_425_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_18
  simp only [← c26877, ← c26878, ← c26879] at e_425_18
  have hr := e_425_18
  linear_combination hr

theorem publicBatchWrapper86_f8162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 79) = a (.wire 43 27) * a (.virt 8544) := by
  have c26880 := (publicBatchWrapper86_copies840 a h).1
  have c26881 := (publicBatchWrapper86_copies840 a h).2.1
  have c26882 := (publicBatchWrapper86_copies840 a h).2.2.1
  have e_425_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_19
  simp only [← c26880, ← c26881, ← c26882] at e_425_19
  have hr := e_425_19
  linear_combination hr

theorem publicBatchWrapper86_f8163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 3) = a (.wire 43 27) * a (.virt 8546) := by
  have c26883 := (publicBatchWrapper86_copies840 a h).2.2.2.1
  have c26884 := (publicBatchWrapper86_copies840 a h).2.2.2.2.1
  have c26885 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.1
  have e_426_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_0
  simp only [← c26883, ← c26884, ← c26885] at e_426_0
  have hr := e_426_0
  linear_combination hr

theorem publicBatchWrapper86_f8164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 7) = a (.wire 43 27) * a (.virt 8547) := by
  have c26886 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.1
  have c26887 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.1
  have c26888 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.1
  have e_426_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_1
  simp only [← c26886, ← c26887, ← c26888] at e_426_1
  have hr := e_426_1
  linear_combination hr

theorem publicBatchWrapper86_f8165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 11) = a (.wire 43 27) * a (.virt 8548) := by
  have c26889 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.1
  have c26890 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26891 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_2
  simp only [← c26889, ← c26890, ← c26891] at e_426_2
  have hr := e_426_2
  linear_combination hr

theorem publicBatchWrapper86_f8166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 15) = a (.wire 43 27) * a (.virt 8549) := by
  have c26892 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26893 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26894 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_3
  simp only [← c26892, ← c26893, ← c26894] at e_426_3
  have hr := e_426_3
  linear_combination hr

theorem publicBatchWrapper86_f8167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 19) = a (.wire 43 27) * a (.virt 8551) := by
  have c26895 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26896 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26897 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_4
  simp only [← c26895, ← c26896, ← c26897] at e_426_4
  have hr := e_426_4
  linear_combination hr

theorem publicBatchWrapper86_f8168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 23) = a (.wire 43 27) * a (.virt 8552) := by
  have c26898 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26899 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26900 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_5
  simp only [← c26898, ← c26899, ← c26900] at e_426_5
  have hr := e_426_5
  linear_combination hr

theorem publicBatchWrapper86_f8169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 27) = a (.wire 43 27) * a (.virt 8553) := by
  have c26901 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26902 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26903 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_6
  simp only [← c26901, ← c26902, ← c26903] at e_426_6
  have hr := e_426_6
  linear_combination hr

theorem publicBatchWrapper86_f8170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 31) = a (.wire 43 27) * a (.virt 8554) := by
  have c26904 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26905 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26906 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_7
  simp only [← c26904, ← c26905, ← c26906] at e_426_7
  have hr := e_426_7
  linear_combination hr

theorem publicBatchWrapper86_f8171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 35) = a (.wire 43 27) * a (.virt 8556) := by
  have c26907 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26908 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26909 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_8
  simp only [← c26907, ← c26908, ← c26909] at e_426_8
  have hr := e_426_8
  linear_combination hr

theorem publicBatchWrapper86_f8172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 39) = a (.wire 43 27) * a (.virt 8557) := by
  have c26910 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26911 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26912 := (publicBatchWrapper86_copies841 a h).1
  have e_426_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_9
  simp only [← c26910, ← c26911, ← c26912] at e_426_9
  have hr := e_426_9
  linear_combination hr

theorem publicBatchWrapper86_f8173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 43) = a (.wire 43 27) * a (.virt 8558) := by
  have c26913 := (publicBatchWrapper86_copies841 a h).2.1
  have c26914 := (publicBatchWrapper86_copies841 a h).2.2.1
  have c26915 := (publicBatchWrapper86_copies841 a h).2.2.2.1
  have e_426_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_10
  simp only [← c26913, ← c26914, ← c26915] at e_426_10
  have hr := e_426_10
  linear_combination hr

theorem publicBatchWrapper86_f8174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 47) = a (.wire 43 27) * a (.virt 8559) := by
  have c26916 := (publicBatchWrapper86_copies841 a h).2.2.2.2.1
  have c26917 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.1
  have c26918 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.1
  have e_426_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_11
  simp only [← c26916, ← c26917, ← c26918] at e_426_11
  have hr := e_426_11
  linear_combination hr

theorem publicBatchWrapper86_f8175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 51) = a (.wire 43 27) * a (.virt 8561) := by
  have c26919 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.1
  have c26920 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.1
  have c26921 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.1
  have e_426_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_12
  simp only [← c26919, ← c26920, ← c26921] at e_426_12
  have hr := e_426_12
  linear_combination hr

theorem publicBatchWrapper86_f8176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 55) = a (.wire 43 27) * a (.virt 8562) := by
  have c26922 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26923 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26924 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_13
  simp only [← c26922, ← c26923, ← c26924] at e_426_13
  have hr := e_426_13
  linear_combination hr

theorem publicBatchWrapper86_f8177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 59) = a (.wire 43 27) * a (.virt 8563) := by
  have c26925 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26926 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26927 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_14
  simp only [← c26925, ← c26926, ← c26927] at e_426_14
  have hr := e_426_14
  linear_combination hr

theorem publicBatchWrapper86_f8178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 63) = a (.wire 43 27) * a (.virt 8564) := by
  have c26928 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26929 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26930 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_15
  simp only [← c26928, ← c26929, ← c26930] at e_426_15
  have hr := e_426_15
  linear_combination hr

theorem publicBatchWrapper86_f8179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 67) = a (.wire 43 27) * a (.virt 8566) := by
  have c26931 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26932 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26933 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_16
  simp only [← c26931, ← c26932, ← c26933] at e_426_16
  have hr := e_426_16
  linear_combination hr

theorem publicBatchWrapper86_f8180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 71) = a (.wire 43 27) * a (.virt 8567) := by
  have c26934 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26935 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26936 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_17
  simp only [← c26934, ← c26935, ← c26936] at e_426_17
  have hr := e_426_17
  linear_combination hr

theorem publicBatchWrapper86_f8181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 75) = a (.wire 43 27) * a (.virt 8568) := by
  have c26937 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26938 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26939 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_18
  simp only [← c26937, ← c26938, ← c26939] at e_426_18
  have hr := e_426_18
  linear_combination hr

theorem publicBatchWrapper86_f8182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 79) = a (.wire 43 27) * a (.virt 8569) := by
  have c26940 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26941 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26942 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_19
  simp only [← c26940, ← c26941, ← c26942] at e_426_19
  have hr := e_426_19
  linear_combination hr

theorem publicBatchWrapper86_f8183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 3) = a (.wire 43 63) * a (.virt 8611) := by
  have c26943 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26944 := (publicBatchWrapper86_copies842 a h).1
  have c26945 := (publicBatchWrapper86_copies842 a h).2.1
  have e_427_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_0
  simp only [← c26943, ← c26944, ← c26945] at e_427_0
  have hr := e_427_0
  linear_combination hr

theorem publicBatchWrapper86_f8184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 7) = a (.wire 43 63) * a (.virt 8612) := by
  have c26946 := (publicBatchWrapper86_copies842 a h).2.2.1
  have c26947 := (publicBatchWrapper86_copies842 a h).2.2.2.1
  have c26948 := (publicBatchWrapper86_copies842 a h).2.2.2.2.1
  have e_427_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_1
  simp only [← c26946, ← c26947, ← c26948] at e_427_1
  have hr := e_427_1
  linear_combination hr

theorem publicBatchWrapper86_f8185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 11) = a (.wire 43 63) * a (.virt 8613) := by
  have c26949 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.1
  have c26950 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.1
  have c26951 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.1
  have e_427_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_2
  simp only [← c26949, ← c26950, ← c26951] at e_427_2
  have hr := e_427_2
  linear_combination hr

theorem publicBatchWrapper86_f8186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 15) = a (.wire 43 63) * a (.virt 8614) := by
  have c26952 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.1
  have c26953 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.1
  have c26954 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_427_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_3
  simp only [← c26952, ← c26953, ← c26954] at e_427_3
  have hr := e_427_3
  linear_combination hr

theorem publicBatchWrapper86_f8187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 19) = a (.wire 43 63) * a (.virt 8616) := by
  have c26955 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26956 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26957 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_4
  simp only [← c26955, ← c26956, ← c26957] at e_427_4
  have hr := e_427_4
  linear_combination hr

theorem publicBatchWrapper86_f8188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 23) = a (.wire 43 63) * a (.virt 8617) := by
  have c26958 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26959 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26960 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_5
  simp only [← c26958, ← c26959, ← c26960] at e_427_5
  have hr := e_427_5
  linear_combination hr

theorem publicBatchWrapper86_f8189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 27) = a (.wire 43 63) * a (.virt 8618) := by
  have c26961 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26962 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26963 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_6
  simp only [← c26961, ← c26962, ← c26963] at e_427_6
  have hr := e_427_6
  linear_combination hr

theorem publicBatchWrapper86_f8190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 31) = a (.wire 43 63) * a (.virt 8619) := by
  have c26964 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26965 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26966 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_7
  simp only [← c26964, ← c26965, ← c26966] at e_427_7
  have hr := e_427_7
  linear_combination hr

theorem publicBatchWrapper86_f8191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 35) = a (.wire 43 63) * a (.virt 8621) := by
  have c26967 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26968 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26969 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_8
  simp only [← c26967, ← c26968, ← c26969] at e_427_8
  have hr := e_427_8
  linear_combination hr

theorem publicBatchWrapper86_f8192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 39) = a (.wire 43 63) * a (.virt 8622) := by
  have c26970 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26971 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26972 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_9
  simp only [← c26970, ← c26971, ← c26972] at e_427_9
  have hr := e_427_9
  linear_combination hr

theorem publicBatchWrapper86_f8193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 43) = a (.wire 43 63) * a (.virt 8623) := by
  have c26973 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26974 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26975 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_427_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_10
  simp only [← c26973, ← c26974, ← c26975] at e_427_10
  have hr := e_427_10
  linear_combination hr

theorem publicBatchWrapper86_f8194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 47) = a (.wire 43 63) * a (.virt 8624) := by
  have c26976 := (publicBatchWrapper86_copies843 a h).1
  have c26977 := (publicBatchWrapper86_copies843 a h).2.1
  have c26978 := (publicBatchWrapper86_copies843 a h).2.2.1
  have e_427_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_11
  simp only [← c26976, ← c26977, ← c26978] at e_427_11
  have hr := e_427_11
  linear_combination hr

theorem publicBatchWrapper86_f8195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 51) = a (.wire 43 63) * a (.virt 8626) := by
  have c26979 := (publicBatchWrapper86_copies843 a h).2.2.2.1
  have c26980 := (publicBatchWrapper86_copies843 a h).2.2.2.2.1
  have c26981 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.1
  have e_427_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_12
  simp only [← c26979, ← c26980, ← c26981] at e_427_12
  have hr := e_427_12
  linear_combination hr

theorem publicBatchWrapper86_f8196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 55) = a (.wire 43 63) * a (.virt 8627) := by
  have c26982 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.1
  have c26983 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.1
  have c26984 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.1
  have e_427_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_13
  simp only [← c26982, ← c26983, ← c26984] at e_427_13
  have hr := e_427_13
  linear_combination hr

theorem publicBatchWrapper86_f8197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 59) = a (.wire 43 63) * a (.virt 8628) := by
  have c26985 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.1
  have c26986 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26987 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_14
  simp only [← c26985, ← c26986, ← c26987] at e_427_14
  have hr := e_427_14
  linear_combination hr

theorem publicBatchWrapper86_f8198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 63) = a (.wire 43 63) * a (.virt 8629) := by
  have c26988 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26989 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26990 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_15
  simp only [← c26988, ← c26989, ← c26990] at e_427_15
  have hr := e_427_15
  linear_combination hr

theorem publicBatchWrapper86_f8199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 67) = a (.wire 43 63) * a (.virt 8631) := by
  have c26991 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26992 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26993 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_16
  simp only [← c26991, ← c26992, ← c26993] at e_427_16
  have hr := e_427_16
  linear_combination hr

theorem publicBatchWrapper86_f8200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 71) = a (.wire 43 63) * a (.virt 8632) := by
  have c26994 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26995 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26996 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_17
  simp only [← c26994, ← c26995, ← c26996] at e_427_17
  have hr := e_427_17
  linear_combination hr

theorem publicBatchWrapper86_f8201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 75) = a (.wire 43 63) * a (.virt 8633) := by
  have c26997 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26998 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26999 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_18
  simp only [← c26997, ← c26998, ← c26999] at e_427_18
  have hr := e_427_18
  linear_combination hr

theorem publicBatchWrapper86_f8202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 79) = a (.wire 43 63) * a (.virt 8634) := by
  have c27000 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27001 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27002 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_19
  simp only [← c27000, ← c27001, ← c27002] at e_427_19
  have hr := e_427_19
  linear_combination hr

theorem publicBatchWrapper86_f8203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 3) = a (.wire 43 63) * a (.virt 8636) := by
  have c27003 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27004 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27005 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_0
  simp only [← c27003, ← c27004, ← c27005] at e_428_0
  have hr := e_428_0
  linear_combination hr

theorem publicBatchWrapper86_f8204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 7) = a (.wire 43 63) * a (.virt 8637) := by
  have c27006 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27007 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27008 := (publicBatchWrapper86_copies844 a h).1
  have e_428_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_1
  simp only [← c27006, ← c27007, ← c27008] at e_428_1
  have hr := e_428_1
  linear_combination hr

theorem publicBatchWrapper86_f8205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 11) = a (.wire 43 63) * a (.virt 8638) := by
  have c27009 := (publicBatchWrapper86_copies844 a h).2.1
  have c27010 := (publicBatchWrapper86_copies844 a h).2.2.1
  have c27011 := (publicBatchWrapper86_copies844 a h).2.2.2.1
  have e_428_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_2
  simp only [← c27009, ← c27010, ← c27011] at e_428_2
  have hr := e_428_2
  linear_combination hr

theorem publicBatchWrapper86_f8206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 15) = a (.wire 43 63) * a (.virt 8639) := by
  have c27012 := (publicBatchWrapper86_copies844 a h).2.2.2.2.1
  have c27013 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.1
  have c27014 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.1
  have e_428_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_3
  simp only [← c27012, ← c27013, ← c27014] at e_428_3
  have hr := e_428_3
  linear_combination hr

theorem publicBatchWrapper86_f8207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 19) = a (.wire 43 63) * a (.virt 8641) := by
  have c27015 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.1
  have c27016 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.1
  have c27017 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.1
  have e_428_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_4
  simp only [← c27015, ← c27016, ← c27017] at e_428_4
  have hr := e_428_4
  linear_combination hr

theorem publicBatchWrapper86_f8208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 23) = a (.wire 43 63) * a (.virt 8642) := by
  have c27018 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27019 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27020 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_5
  simp only [← c27018, ← c27019, ← c27020] at e_428_5
  have hr := e_428_5
  linear_combination hr

theorem publicBatchWrapper86_f8209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 27) = a (.wire 43 63) * a (.virt 8643) := by
  have c27021 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27022 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27023 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_6
  simp only [← c27021, ← c27022, ← c27023] at e_428_6
  have hr := e_428_6
  linear_combination hr

theorem publicBatchWrapper86_f8210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 31) = a (.wire 43 63) * a (.virt 8644) := by
  have c27024 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27025 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27026 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_7
  simp only [← c27024, ← c27025, ← c27026] at e_428_7
  have hr := e_428_7
  linear_combination hr

theorem publicBatchWrapper86_f8211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 35) = a (.wire 43 63) * a (.virt 8646) := by
  have c27027 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27028 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27029 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_8
  simp only [← c27027, ← c27028, ← c27029] at e_428_8
  have hr := e_428_8
  linear_combination hr

theorem publicBatchWrapper86_f8212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 39) = a (.wire 43 63) * a (.virt 8647) := by
  have c27030 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27031 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27032 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_9
  simp only [← c27030, ← c27031, ← c27032] at e_428_9
  have hr := e_428_9
  linear_combination hr

theorem publicBatchWrapper86_f8213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 43) = a (.wire 43 63) * a (.virt 8648) := by
  have c27033 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27034 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27035 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_10
  simp only [← c27033, ← c27034, ← c27035] at e_428_10
  have hr := e_428_10
  linear_combination hr

theorem publicBatchWrapper86_f8214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 47) = a (.wire 43 63) * a (.virt 8649) := by
  have c27036 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27037 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27038 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_11
  simp only [← c27036, ← c27037, ← c27038] at e_428_11
  have hr := e_428_11
  linear_combination hr

theorem publicBatchWrapper86_f8215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 51) = a (.wire 43 63) * a (.virt 8651) := by
  have c27039 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27040 := (publicBatchWrapper86_copies845 a h).1
  have c27041 := (publicBatchWrapper86_copies845 a h).2.1
  have e_428_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_12
  simp only [← c27039, ← c27040, ← c27041] at e_428_12
  have hr := e_428_12
  linear_combination hr

theorem publicBatchWrapper86_f8216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 55) = a (.wire 43 63) * a (.virt 8652) := by
  have c27042 := (publicBatchWrapper86_copies845 a h).2.2.1
  have c27043 := (publicBatchWrapper86_copies845 a h).2.2.2.1
  have c27044 := (publicBatchWrapper86_copies845 a h).2.2.2.2.1
  have e_428_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_13
  simp only [← c27042, ← c27043, ← c27044] at e_428_13
  have hr := e_428_13
  linear_combination hr

theorem publicBatchWrapper86_f8217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 59) = a (.wire 43 63) * a (.virt 8653) := by
  have c27045 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.1
  have c27046 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.1
  have c27047 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.1
  have e_428_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_14
  simp only [← c27045, ← c27046, ← c27047] at e_428_14
  have hr := e_428_14
  linear_combination hr

theorem publicBatchWrapper86_f8218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 63) = a (.wire 43 63) * a (.virt 8654) := by
  have c27048 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.1
  have c27049 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.1
  have c27050 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_428_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_15
  simp only [← c27048, ← c27049, ← c27050] at e_428_15
  have hr := e_428_15
  linear_combination hr

theorem publicBatchWrapper86_f8219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 67) = a (.wire 43 63) * a (.virt 8656) := by
  have c27051 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27052 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27053 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_16
  simp only [← c27051, ← c27052, ← c27053] at e_428_16
  have hr := e_428_16
  linear_combination hr

theorem publicBatchWrapper86_f8220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 71) = a (.wire 43 63) * a (.virt 8657) := by
  have c27054 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27055 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27056 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_17
  simp only [← c27054, ← c27055, ← c27056] at e_428_17
  have hr := e_428_17
  linear_combination hr

theorem publicBatchWrapper86_f8221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 75) = a (.wire 43 63) * a (.virt 8658) := by
  have c27057 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27058 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27059 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_18
  simp only [← c27057, ← c27058, ← c27059] at e_428_18
  have hr := e_428_18
  linear_combination hr

theorem publicBatchWrapper86_f8222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 79) = a (.wire 43 63) * a (.virt 8659) := by
  have c27060 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27061 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27062 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_19
  simp only [← c27060, ← c27061, ← c27062] at e_428_19
  have hr := e_428_19
  linear_combination hr

theorem publicBatchWrapper86_f8223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 3) = a (.wire 43 63) * a (.virt 8661) := by
  have c27063 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27064 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27065 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_0
  simp only [← c27063, ← c27064, ← c27065] at e_429_0
  have hr := e_429_0
  linear_combination hr

theorem publicBatchWrapper86_f8224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 7) = a (.wire 43 63) * a (.virt 8662) := by
  have c27066 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27067 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27068 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_1
  simp only [← c27066, ← c27067, ← c27068] at e_429_1
  have hr := e_429_1
  linear_combination hr

theorem publicBatchWrapper86_f8225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 11) = a (.wire 43 63) * a (.virt 8663) := by
  have c27069 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27070 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27071 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_429_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_2
  simp only [← c27069, ← c27070, ← c27071] at e_429_2
  have hr := e_429_2
  linear_combination hr

theorem publicBatchWrapper86_f8226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 15) = a (.wire 43 63) * a (.virt 8664) := by
  have c27072 := (publicBatchWrapper86_copies846 a h).1
  have c27073 := (publicBatchWrapper86_copies846 a h).2.1
  have c27074 := (publicBatchWrapper86_copies846 a h).2.2.1
  have e_429_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_3
  simp only [← c27072, ← c27073, ← c27074] at e_429_3
  have hr := e_429_3
  linear_combination hr

theorem publicBatchWrapper86_f8227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 19) = a (.wire 43 63) * a (.virt 8666) := by
  have c27075 := (publicBatchWrapper86_copies846 a h).2.2.2.1
  have c27076 := (publicBatchWrapper86_copies846 a h).2.2.2.2.1
  have c27077 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.1
  have e_429_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_4
  simp only [← c27075, ← c27076, ← c27077] at e_429_4
  have hr := e_429_4
  linear_combination hr

theorem publicBatchWrapper86_f8228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 23) = a (.wire 43 63) * a (.virt 8667) := by
  have c27078 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.1
  have c27079 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.1
  have c27080 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.1
  have e_429_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_5
  simp only [← c27078, ← c27079, ← c27080] at e_429_5
  have hr := e_429_5
  linear_combination hr

theorem publicBatchWrapper86_f8229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 27) = a (.wire 43 63) * a (.virt 8668) := by
  have c27081 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.1
  have c27082 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27083 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_6
  simp only [← c27081, ← c27082, ← c27083] at e_429_6
  have hr := e_429_6
  linear_combination hr

theorem publicBatchWrapper86_f8230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 31) = a (.wire 43 63) * a (.virt 8669) := by
  have c27084 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27085 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27086 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_7
  simp only [← c27084, ← c27085, ← c27086] at e_429_7
  have hr := e_429_7
  linear_combination hr

theorem publicBatchWrapper86_f8231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 35) = a (.wire 43 63) * a (.virt 8671) := by
  have c27087 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27088 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27089 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_8
  simp only [← c27087, ← c27088, ← c27089] at e_429_8
  have hr := e_429_8
  linear_combination hr

theorem publicBatchWrapper86_f8232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 39) = a (.wire 43 63) * a (.virt 8672) := by
  have c27090 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27091 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27092 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_9
  simp only [← c27090, ← c27091, ← c27092] at e_429_9
  have hr := e_429_9
  linear_combination hr

theorem publicBatchWrapper86_f8233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 43) = a (.wire 43 63) * a (.virt 8673) := by
  have c27093 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27094 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27095 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_10
  simp only [← c27093, ← c27094, ← c27095] at e_429_10
  have hr := e_429_10
  linear_combination hr

theorem publicBatchWrapper86_f8234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 47) = a (.wire 43 63) * a (.virt 8674) := by
  have c27096 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27097 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27098 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_11
  simp only [← c27096, ← c27097, ← c27098] at e_429_11
  have hr := e_429_11
  linear_combination hr

theorem publicBatchWrapper86_f8235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 51) = a (.wire 43 63) * a (.virt 8676) := by
  have c27099 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27100 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27101 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_12
  simp only [← c27099, ← c27100, ← c27101] at e_429_12
  have hr := e_429_12
  linear_combination hr

theorem publicBatchWrapper86_f8236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 55) = a (.wire 43 63) * a (.virt 8677) := by
  have c27102 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27103 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27104 := (publicBatchWrapper86_copies847 a h).1
  have e_429_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_13
  simp only [← c27102, ← c27103, ← c27104] at e_429_13
  have hr := e_429_13
  linear_combination hr

theorem publicBatchWrapper86_f8237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 59) = a (.wire 43 63) * a (.virt 8678) := by
  have c27105 := (publicBatchWrapper86_copies847 a h).2.1
  have c27106 := (publicBatchWrapper86_copies847 a h).2.2.1
  have c27107 := (publicBatchWrapper86_copies847 a h).2.2.2.1
  have e_429_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_14
  simp only [← c27105, ← c27106, ← c27107] at e_429_14
  have hr := e_429_14
  linear_combination hr

theorem publicBatchWrapper86_f8238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 63) = a (.wire 43 63) * a (.virt 8679) := by
  have c27108 := (publicBatchWrapper86_copies847 a h).2.2.2.2.1
  have c27109 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.1
  have c27110 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.1
  have e_429_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_15
  simp only [← c27108, ← c27109, ← c27110] at e_429_15
  have hr := e_429_15
  linear_combination hr

theorem publicBatchWrapper86_f8239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 67) = a (.wire 43 63) * a (.virt 8681) := by
  have c27111 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.1
  have c27112 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.1
  have c27113 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.1
  have e_429_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_16
  simp only [← c27111, ← c27112, ← c27113] at e_429_16
  have hr := e_429_16
  linear_combination hr

theorem publicBatchWrapper86_f8240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 71) = a (.wire 43 63) * a (.virt 8682) := by
  have c27114 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27115 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27116 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_17
  simp only [← c27114, ← c27115, ← c27116] at e_429_17
  have hr := e_429_17
  linear_combination hr

theorem publicBatchWrapper86_f8241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 75) = a (.wire 43 63) * a (.virt 8683) := by
  have c27117 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27118 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27119 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_18
  simp only [← c27117, ← c27118, ← c27119] at e_429_18
  have hr := e_429_18
  linear_combination hr

theorem publicBatchWrapper86_f8242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 429 79) = a (.wire 43 63) * a (.virt 8684) := by
  have c27120 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27121 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27122 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_429_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row429 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_429_19
  simp only [← c27120, ← c27121, ← c27122] at e_429_19
  have hr := e_429_19
  linear_combination hr

theorem publicBatchWrapper86_f8243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 3) = a (.wire 43 63) * a (.virt 8686) := by
  have c27123 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27124 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27125 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_0
  simp only [← c27123, ← c27124, ← c27125] at e_430_0
  have hr := e_430_0
  linear_combination hr

theorem publicBatchWrapper86_f8244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 7) = a (.wire 43 63) * a (.virt 8687) := by
  have c27126 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27127 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27128 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_1
  simp only [← c27126, ← c27127, ← c27128] at e_430_1
  have hr := e_430_1
  linear_combination hr

theorem publicBatchWrapper86_f8245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 11) = a (.wire 43 63) * a (.virt 8688) := by
  have c27129 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27130 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27131 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_2
  simp only [← c27129, ← c27130, ← c27131] at e_430_2
  have hr := e_430_2
  linear_combination hr

theorem publicBatchWrapper86_f8246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 15) = a (.wire 43 63) * a (.virt 8689) := by
  have c27132 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27133 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27134 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_3
  simp only [← c27132, ← c27133, ← c27134] at e_430_3
  have hr := e_430_3
  linear_combination hr

theorem publicBatchWrapper86_f8247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 19) = a (.wire 43 63) * a (.virt 8691) := by
  have c27135 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27136 := (publicBatchWrapper86_copies848 a h).1
  have c27137 := (publicBatchWrapper86_copies848 a h).2.1
  have e_430_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_4
  simp only [← c27135, ← c27136, ← c27137] at e_430_4
  have hr := e_430_4
  linear_combination hr

theorem publicBatchWrapper86_f8248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 23) = a (.wire 43 63) * a (.virt 8692) := by
  have c27138 := (publicBatchWrapper86_copies848 a h).2.2.1
  have c27139 := (publicBatchWrapper86_copies848 a h).2.2.2.1
  have c27140 := (publicBatchWrapper86_copies848 a h).2.2.2.2.1
  have e_430_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_5
  simp only [← c27138, ← c27139, ← c27140] at e_430_5
  have hr := e_430_5
  linear_combination hr

theorem publicBatchWrapper86_f8249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 27) = a (.wire 43 63) * a (.virt 8693) := by
  have c27141 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.1
  have c27142 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.1
  have c27143 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.1
  have e_430_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_6
  simp only [← c27141, ← c27142, ← c27143] at e_430_6
  have hr := e_430_6
  linear_combination hr

theorem publicBatchWrapper86_f8250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 31) = a (.wire 43 63) * a (.virt 8694) := by
  have c27144 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.1
  have c27145 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.1
  have c27146 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_430_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_7
  simp only [← c27144, ← c27145, ← c27146] at e_430_7
  have hr := e_430_7
  linear_combination hr

theorem publicBatchWrapper86_f8251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 35) = a (.wire 43 63) * a (.virt 8696) := by
  have c27147 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27148 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27149 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_8
  simp only [← c27147, ← c27148, ← c27149] at e_430_8
  have hr := e_430_8
  linear_combination hr

theorem publicBatchWrapper86_f8252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 39) = a (.wire 43 63) * a (.virt 8697) := by
  have c27150 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27151 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27152 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_9
  simp only [← c27150, ← c27151, ← c27152] at e_430_9
  have hr := e_430_9
  linear_combination hr

theorem publicBatchWrapper86_f8253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 43) = a (.wire 43 63) * a (.virt 8698) := by
  have c27153 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27154 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27155 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_10
  simp only [← c27153, ← c27154, ← c27155] at e_430_10
  have hr := e_430_10
  linear_combination hr

theorem publicBatchWrapper86_f8254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 47) = a (.wire 43 63) * a (.virt 8699) := by
  have c27156 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27157 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27158 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_11
  simp only [← c27156, ← c27157, ← c27158] at e_430_11
  have hr := e_430_11
  linear_combination hr

theorem publicBatchWrapper86_f8255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 51) = a (.wire 43 63) * a (.virt 8701) := by
  have c27159 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27160 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27161 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_12
  simp only [← c27159, ← c27160, ← c27161] at e_430_12
  have hr := e_430_12
  linear_combination hr

theorem publicBatchWrapper86_f8256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 55) = a (.wire 43 63) * a (.virt 8702) := by
  have c27162 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27163 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27164 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_13
  simp only [← c27162, ← c27163, ← c27164] at e_430_13
  have hr := e_430_13
  linear_combination hr

theorem publicBatchWrapper86_f8257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 59) = a (.wire 43 63) * a (.virt 8703) := by
  have c27165 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27166 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27167 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_430_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_14
  simp only [← c27165, ← c27166, ← c27167] at e_430_14
  have hr := e_430_14
  linear_combination hr

theorem publicBatchWrapper86_f8258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 63) = a (.wire 43 63) * a (.virt 8704) := by
  have c27168 := (publicBatchWrapper86_copies849 a h).1
  have c27169 := (publicBatchWrapper86_copies849 a h).2.1
  have c27170 := (publicBatchWrapper86_copies849 a h).2.2.1
  have e_430_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_15
  simp only [← c27168, ← c27169, ← c27170] at e_430_15
  have hr := e_430_15
  linear_combination hr

theorem publicBatchWrapper86_f8259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 67) = a (.wire 43 63) * a (.virt 8706) := by
  have c27171 := (publicBatchWrapper86_copies849 a h).2.2.2.1
  have c27172 := (publicBatchWrapper86_copies849 a h).2.2.2.2.1
  have c27173 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.1
  have e_430_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_16
  simp only [← c27171, ← c27172, ← c27173] at e_430_16
  have hr := e_430_16
  linear_combination hr

theorem publicBatchWrapper86_f8260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 71) = a (.wire 43 63) * a (.virt 8707) := by
  have c27174 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.1
  have c27175 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.1
  have c27176 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.1
  have e_430_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_17
  simp only [← c27174, ← c27175, ← c27176] at e_430_17
  have hr := e_430_17
  linear_combination hr

theorem publicBatchWrapper86_f8261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 75) = a (.wire 43 63) * a (.virt 8708) := by
  have c27177 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.1
  have c27178 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27179 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_18
  simp only [← c27177, ← c27178, ← c27179] at e_430_18
  have hr := e_430_18
  linear_combination hr

theorem publicBatchWrapper86_f8262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 430 79) = a (.wire 43 63) * a (.virt 8709) := by
  have c27180 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27181 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27182 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_430_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row430 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_430_19
  simp only [← c27180, ← c27181, ← c27182] at e_430_19
  have hr := e_430_19
  linear_combination hr

theorem publicBatchWrapper86_f8263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 3) = a (.wire 43 63) * a (.virt 8711) := by
  have c27183 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27184 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27185 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_0
  simp only [← c27183, ← c27184, ← c27185] at e_431_0
  have hr := e_431_0
  linear_combination hr

theorem publicBatchWrapper86_f8264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 7) = a (.wire 43 63) * a (.virt 8712) := by
  have c27186 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27187 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27188 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_1
  simp only [← c27186, ← c27187, ← c27188] at e_431_1
  have hr := e_431_1
  linear_combination hr

theorem publicBatchWrapper86_f8265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 11) = a (.wire 43 63) * a (.virt 8713) := by
  have c27189 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27190 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27191 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_2
  simp only [← c27189, ← c27190, ← c27191] at e_431_2
  have hr := e_431_2
  linear_combination hr

theorem publicBatchWrapper86_f8266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 15) = a (.wire 43 63) * a (.virt 8714) := by
  have c27192 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27193 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27194 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_3
  simp only [← c27192, ← c27193, ← c27194] at e_431_3
  have hr := e_431_3
  linear_combination hr

theorem publicBatchWrapper86_f8267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 19) = a (.wire 43 63) * a (.virt 8716) := by
  have c27195 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27196 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27197 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_4
  simp only [← c27195, ← c27196, ← c27197] at e_431_4
  have hr := e_431_4
  linear_combination hr

theorem publicBatchWrapper86_f8268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 23) = a (.wire 43 63) * a (.virt 8717) := by
  have c27198 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27199 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27200 := (publicBatchWrapper86_copies850 a h).1
  have e_431_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_5
  simp only [← c27198, ← c27199, ← c27200] at e_431_5
  have hr := e_431_5
  linear_combination hr

theorem publicBatchWrapper86_f8269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 27) = a (.wire 43 63) * a (.virt 8718) := by
  have c27201 := (publicBatchWrapper86_copies850 a h).2.1
  have c27202 := (publicBatchWrapper86_copies850 a h).2.2.1
  have c27203 := (publicBatchWrapper86_copies850 a h).2.2.2.1
  have e_431_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_6
  simp only [← c27201, ← c27202, ← c27203] at e_431_6
  have hr := e_431_6
  linear_combination hr

theorem publicBatchWrapper86_f8270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 31) = a (.wire 43 63) * a (.virt 8719) := by
  have c27204 := (publicBatchWrapper86_copies850 a h).2.2.2.2.1
  have c27205 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.1
  have c27206 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.1
  have e_431_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_7
  simp only [← c27204, ← c27205, ← c27206] at e_431_7
  have hr := e_431_7
  linear_combination hr

theorem publicBatchWrapper86_f8271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 35) = a (.wire 43 63) * a (.virt 8721) := by
  have c27207 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.1
  have c27208 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.1
  have c27209 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.1
  have e_431_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_8
  simp only [← c27207, ← c27208, ← c27209] at e_431_8
  have hr := e_431_8
  linear_combination hr

theorem publicBatchWrapper86_f8272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 39) = a (.wire 43 63) * a (.virt 8722) := by
  have c27210 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27211 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27212 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_9
  simp only [← c27210, ← c27211, ← c27212] at e_431_9
  have hr := e_431_9
  linear_combination hr

theorem publicBatchWrapper86_f8273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 43) = a (.wire 43 63) * a (.virt 8723) := by
  have c27213 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27214 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27215 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_10
  simp only [← c27213, ← c27214, ← c27215] at e_431_10
  have hr := e_431_10
  linear_combination hr

theorem publicBatchWrapper86_f8274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 47) = a (.wire 43 63) * a (.virt 8724) := by
  have c27216 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27217 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27218 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_11
  simp only [← c27216, ← c27217, ← c27218] at e_431_11
  have hr := e_431_11
  linear_combination hr

theorem publicBatchWrapper86_f8275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 51) = a (.wire 43 63) * a (.virt 8726) := by
  have c27219 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27220 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27221 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_12
  simp only [← c27219, ← c27220, ← c27221] at e_431_12
  have hr := e_431_12
  linear_combination hr

theorem publicBatchWrapper86_f8276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 55) = a (.wire 43 63) * a (.virt 8727) := by
  have c27222 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27223 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27224 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_13
  simp only [← c27222, ← c27223, ← c27224] at e_431_13
  have hr := e_431_13
  linear_combination hr

theorem publicBatchWrapper86_f8277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 59) = a (.wire 43 63) * a (.virt 8728) := by
  have c27225 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27226 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27227 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_14
  simp only [← c27225, ← c27226, ← c27227] at e_431_14
  have hr := e_431_14
  linear_combination hr

theorem publicBatchWrapper86_f8278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 63) = a (.wire 43 63) * a (.virt 8729) := by
  have c27228 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27229 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27230 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_431_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_15
  simp only [← c27228, ← c27229, ← c27230] at e_431_15
  have hr := e_431_15
  linear_combination hr

theorem publicBatchWrapper86_f8279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 67) = a (.wire 43 63) * a (.virt 8731) := by
  have c27231 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27232 := (publicBatchWrapper86_copies851 a h).1
  have c27233 := (publicBatchWrapper86_copies851 a h).2.1
  have e_431_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_16
  simp only [← c27231, ← c27232, ← c27233] at e_431_16
  have hr := e_431_16
  linear_combination hr

theorem publicBatchWrapper86_f8280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 71) = a (.wire 43 63) * a (.virt 8732) := by
  have c27234 := (publicBatchWrapper86_copies851 a h).2.2.1
  have c27235 := (publicBatchWrapper86_copies851 a h).2.2.2.1
  have c27236 := (publicBatchWrapper86_copies851 a h).2.2.2.2.1
  have e_431_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_17
  simp only [← c27234, ← c27235, ← c27236] at e_431_17
  have hr := e_431_17
  linear_combination hr

theorem publicBatchWrapper86_f8281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 75) = a (.wire 43 63) * a (.virt 8733) := by
  have c27237 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.1
  have c27238 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.1
  have c27239 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.1
  have e_431_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_18
  simp only [← c27237, ← c27238, ← c27239] at e_431_18
  have hr := e_431_18
  linear_combination hr

theorem publicBatchWrapper86_f8282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 431 79) = a (.wire 43 63) * a (.virt 8734) := by
  have c27240 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.1
  have c27241 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.1
  have c27242 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_431_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row431 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_431_19
  simp only [← c27240, ← c27241, ← c27242] at e_431_19
  have hr := e_431_19
  linear_combination hr

theorem publicBatchWrapper86_f8283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 3) = a (.wire 43 63) * a (.virt 8736) := by
  have c27243 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27244 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27245 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_0
  simp only [← c27243, ← c27244, ← c27245] at e_432_0
  have hr := e_432_0
  linear_combination hr

theorem publicBatchWrapper86_f8284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 7) = a (.wire 43 63) * a (.virt 8737) := by
  have c27246 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27247 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27248 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_1
  simp only [← c27246, ← c27247, ← c27248] at e_432_1
  have hr := e_432_1
  linear_combination hr

theorem publicBatchWrapper86_f8285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 11) = a (.wire 43 63) * a (.virt 8738) := by
  have c27249 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27250 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27251 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_2
  simp only [← c27249, ← c27250, ← c27251] at e_432_2
  have hr := e_432_2
  linear_combination hr

theorem publicBatchWrapper86_f8286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 15) = a (.wire 43 63) * a (.virt 8739) := by
  have c27252 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27253 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27254 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_3
  simp only [← c27252, ← c27253, ← c27254] at e_432_3
  have hr := e_432_3
  linear_combination hr

theorem publicBatchWrapper86_f8287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 19) = a (.wire 43 63) * a (.virt 8741) := by
  have c27255 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27256 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27257 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_4
  simp only [← c27255, ← c27256, ← c27257] at e_432_4
  have hr := e_432_4
  linear_combination hr

theorem publicBatchWrapper86_f8288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 23) = a (.wire 43 63) * a (.virt 8742) := by
  have c27258 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27259 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27260 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_5
  simp only [← c27258, ← c27259, ← c27260] at e_432_5
  have hr := e_432_5
  linear_combination hr

theorem publicBatchWrapper86_f8289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 27) = a (.wire 43 63) * a (.virt 8743) := by
  have c27261 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27262 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27263 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_432_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_6
  simp only [← c27261, ← c27262, ← c27263] at e_432_6
  have hr := e_432_6
  linear_combination hr

theorem publicBatchWrapper86_f8290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 31) = a (.wire 43 63) * a (.virt 8744) := by
  have c27264 := (publicBatchWrapper86_copies852 a h).1
  have c27265 := (publicBatchWrapper86_copies852 a h).2.1
  have c27266 := (publicBatchWrapper86_copies852 a h).2.2.1
  have e_432_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_7
  simp only [← c27264, ← c27265, ← c27266] at e_432_7
  have hr := e_432_7
  linear_combination hr

theorem publicBatchWrapper86_f8291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 35) = a (.wire 43 63) * a (.virt 8746) := by
  have c27267 := (publicBatchWrapper86_copies852 a h).2.2.2.1
  have c27268 := (publicBatchWrapper86_copies852 a h).2.2.2.2.1
  have c27269 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.1
  have e_432_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_8
  simp only [← c27267, ← c27268, ← c27269] at e_432_8
  have hr := e_432_8
  linear_combination hr

theorem publicBatchWrapper86_f8292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 39) = a (.wire 43 63) * a (.virt 8747) := by
  have c27270 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.1
  have c27271 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.1
  have c27272 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.1
  have e_432_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_9
  simp only [← c27270, ← c27271, ← c27272] at e_432_9
  have hr := e_432_9
  linear_combination hr

theorem publicBatchWrapper86_f8293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 43) = a (.wire 43 63) * a (.virt 8748) := by
  have c27273 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.1
  have c27274 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27275 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_10
  simp only [← c27273, ← c27274, ← c27275] at e_432_10
  have hr := e_432_10
  linear_combination hr

theorem publicBatchWrapper86_f8294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 47) = a (.wire 43 63) * a (.virt 8749) := by
  have c27276 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27277 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27278 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_11
  simp only [← c27276, ← c27277, ← c27278] at e_432_11
  have hr := e_432_11
  linear_combination hr

theorem publicBatchWrapper86_f8295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 51) = a (.wire 43 63) * a (.virt 8751) := by
  have c27279 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27280 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27281 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_12
  simp only [← c27279, ← c27280, ← c27281] at e_432_12
  have hr := e_432_12
  linear_combination hr

theorem publicBatchWrapper86_f8296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 55) = a (.wire 43 63) * a (.virt 8752) := by
  have c27282 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27283 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27284 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_13
  simp only [← c27282, ← c27283, ← c27284] at e_432_13
  have hr := e_432_13
  linear_combination hr

theorem publicBatchWrapper86_f8297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 59) = a (.wire 43 63) * a (.virt 8753) := by
  have c27285 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27286 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27287 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_14
  simp only [← c27285, ← c27286, ← c27287] at e_432_14
  have hr := e_432_14
  linear_combination hr

theorem publicBatchWrapper86_f8298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 63) = a (.wire 43 63) * a (.virt 8754) := by
  have c27288 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27289 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27290 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_15
  simp only [← c27288, ← c27289, ← c27290] at e_432_15
  have hr := e_432_15
  linear_combination hr

theorem publicBatchWrapper86_f8299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 67) = a (.wire 43 63) * a (.virt 8756) := by
  have c27291 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27292 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27293 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_432_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_16
  simp only [← c27291, ← c27292, ← c27293] at e_432_16
  have hr := e_432_16
  linear_combination hr

theorem publicBatchWrapper86_f8300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 71) = a (.wire 43 63) * a (.virt 8757) := by
  have c27294 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27295 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27296 := (publicBatchWrapper86_copies853 a h).1
  have e_432_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_17
  simp only [← c27294, ← c27295, ← c27296] at e_432_17
  have hr := e_432_17
  linear_combination hr

theorem publicBatchWrapper86_f8301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 75) = a (.wire 43 63) * a (.virt 8758) := by
  have c27297 := (publicBatchWrapper86_copies853 a h).2.1
  have c27298 := (publicBatchWrapper86_copies853 a h).2.2.1
  have c27299 := (publicBatchWrapper86_copies853 a h).2.2.2.1
  have e_432_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_18
  simp only [← c27297, ← c27298, ← c27299] at e_432_18
  have hr := e_432_18
  linear_combination hr

theorem publicBatchWrapper86_f8302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 432 79) = a (.wire 43 63) * a (.virt 8759) := by
  have c27300 := (publicBatchWrapper86_copies853 a h).2.2.2.2.1
  have c27301 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.1
  have c27302 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.1
  have e_432_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row432 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_432_19
  simp only [← c27300, ← c27301, ← c27302] at e_432_19
  have hr := e_432_19
  linear_combination hr

theorem publicBatchWrapper86_f8303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 3) = a (.wire 43 63) * a (.virt 8761) := by
  have c27303 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.1
  have c27304 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.1
  have c27305 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.1
  have e_433_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_0
  simp only [← c27303, ← c27304, ← c27305] at e_433_0
  have hr := e_433_0
  linear_combination hr

theorem publicBatchWrapper86_f8304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 7) = a (.wire 43 63) * a (.virt 8762) := by
  have c27306 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27307 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27308 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_1
  simp only [← c27306, ← c27307, ← c27308] at e_433_1
  have hr := e_433_1
  linear_combination hr

theorem publicBatchWrapper86_f8305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 11) = a (.wire 43 63) * a (.virt 8763) := by
  have c27309 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27310 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27311 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_2
  simp only [← c27309, ← c27310, ← c27311] at e_433_2
  have hr := e_433_2
  linear_combination hr

theorem publicBatchWrapper86_f8306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 15) = a (.wire 43 63) * a (.virt 8764) := by
  have c27312 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27313 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27314 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_3
  simp only [← c27312, ← c27313, ← c27314] at e_433_3
  have hr := e_433_3
  linear_combination hr

theorem publicBatchWrapper86_f8307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 19) = a (.wire 43 63) * a (.virt 8766) := by
  have c27315 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27316 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27317 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_4
  simp only [← c27315, ← c27316, ← c27317] at e_433_4
  have hr := e_433_4
  linear_combination hr

theorem publicBatchWrapper86_f8308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 23) = a (.wire 43 63) * a (.virt 8767) := by
  have c27318 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27319 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27320 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_5
  simp only [← c27318, ← c27319, ← c27320] at e_433_5
  have hr := e_433_5
  linear_combination hr

theorem publicBatchWrapper86_f8309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 27) = a (.wire 43 63) * a (.virt 8768) := by
  have c27321 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27322 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27323 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_6
  simp only [← c27321, ← c27322, ← c27323] at e_433_6
  have hr := e_433_6
  linear_combination hr

theorem publicBatchWrapper86_f8310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 31) = a (.wire 43 63) * a (.virt 8769) := by
  have c27324 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27325 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27326 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_7
  simp only [← c27324, ← c27325, ← c27326] at e_433_7
  have hr := e_433_7
  linear_combination hr

theorem publicBatchWrapper86_f8311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 35) = a (.wire 46 19) * a (.virt 8811) := by
  have c27327 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27328 := (publicBatchWrapper86_copies854 a h).1
  have c27329 := (publicBatchWrapper86_copies854 a h).2.1
  have e_433_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_8
  simp only [← c27327, ← c27328, ← c27329] at e_433_8
  have hr := e_433_8
  linear_combination hr

theorem publicBatchWrapper86_f8312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 39) = a (.wire 46 19) * a (.virt 8812) := by
  have c27330 := (publicBatchWrapper86_copies854 a h).2.2.1
  have c27331 := (publicBatchWrapper86_copies854 a h).2.2.2.1
  have c27332 := (publicBatchWrapper86_copies854 a h).2.2.2.2.1
  have e_433_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_9
  simp only [← c27330, ← c27331, ← c27332] at e_433_9
  have hr := e_433_9
  linear_combination hr

theorem publicBatchWrapper86_f8313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 43) = a (.wire 46 19) * a (.virt 8813) := by
  have c27333 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.1
  have c27334 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.1
  have c27335 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.1
  have e_433_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_10
  simp only [← c27333, ← c27334, ← c27335] at e_433_10
  have hr := e_433_10
  linear_combination hr

theorem publicBatchWrapper86_f8314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 47) = a (.wire 46 19) * a (.virt 8814) := by
  have c27336 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.1
  have c27337 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.1
  have c27338 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_433_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_11
  simp only [← c27336, ← c27337, ← c27338] at e_433_11
  have hr := e_433_11
  linear_combination hr

theorem publicBatchWrapper86_f8315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 51) = a (.wire 46 19) * a (.virt 8816) := by
  have c27339 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27340 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27341 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_12
  simp only [← c27339, ← c27340, ← c27341] at e_433_12
  have hr := e_433_12
  linear_combination hr

theorem publicBatchWrapper86_f8316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 55) = a (.wire 46 19) * a (.virt 8817) := by
  have c27342 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27343 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27344 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_13
  simp only [← c27342, ← c27343, ← c27344] at e_433_13
  have hr := e_433_13
  linear_combination hr

theorem publicBatchWrapper86_f8317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 59) = a (.wire 46 19) * a (.virt 8818) := by
  have c27345 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27346 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27347 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_14
  simp only [← c27345, ← c27346, ← c27347] at e_433_14
  have hr := e_433_14
  linear_combination hr

theorem publicBatchWrapper86_f8318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 63) = a (.wire 46 19) * a (.virt 8819) := by
  have c27348 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27349 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27350 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_15
  simp only [← c27348, ← c27349, ← c27350] at e_433_15
  have hr := e_433_15
  linear_combination hr

theorem publicBatchWrapper86_f8319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 67) = a (.wire 46 19) * a (.virt 8821) := by
  have c27351 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27352 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27353 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_16
  simp only [← c27351, ← c27352, ← c27353] at e_433_16
  have hr := e_433_16
  linear_combination hr

theorem publicBatchWrapper86_f8320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 71) = a (.wire 46 19) * a (.virt 8822) := by
  have c27354 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27355 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27356 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_433_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_17
  simp only [← c27354, ← c27355, ← c27356] at e_433_17
  have hr := e_433_17
  linear_combination hr

theorem publicBatchWrapper86_f8321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 75) = a (.wire 46 19) * a (.virt 8823) := by
  have c27357 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27358 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27359 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_433_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_18
  simp only [← c27357, ← c27358, ← c27359] at e_433_18
  have hr := e_433_18
  linear_combination hr

theorem publicBatchWrapper86_f8322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 433 79) = a (.wire 46 19) * a (.virt 8824) := by
  have c27360 := (publicBatchWrapper86_copies855 a h).1
  have c27361 := (publicBatchWrapper86_copies855 a h).2.1
  have c27362 := (publicBatchWrapper86_copies855 a h).2.2.1
  have e_433_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row433 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_433_19
  simp only [← c27360, ← c27361, ← c27362] at e_433_19
  have hr := e_433_19
  linear_combination hr

theorem publicBatchWrapper86_f8323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 3) = a (.wire 46 19) * a (.virt 8826) := by
  have c27363 := (publicBatchWrapper86_copies855 a h).2.2.2.1
  have c27364 := (publicBatchWrapper86_copies855 a h).2.2.2.2.1
  have c27365 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.1
  have e_434_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_0
  simp only [← c27363, ← c27364, ← c27365] at e_434_0
  have hr := e_434_0
  linear_combination hr

theorem publicBatchWrapper86_f8324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 7) = a (.wire 46 19) * a (.virt 8827) := by
  have c27366 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.1
  have c27367 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.1
  have c27368 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.1
  have e_434_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_1
  simp only [← c27366, ← c27367, ← c27368] at e_434_1
  have hr := e_434_1
  linear_combination hr

theorem publicBatchWrapper86_f8325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 11) = a (.wire 46 19) * a (.virt 8828) := by
  have c27369 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.1
  have c27370 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27371 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_2
  simp only [← c27369, ← c27370, ← c27371] at e_434_2
  have hr := e_434_2
  linear_combination hr

theorem publicBatchWrapper86_f8326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 15) = a (.wire 46 19) * a (.virt 8829) := by
  have c27372 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27373 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27374 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_3
  simp only [← c27372, ← c27373, ← c27374] at e_434_3
  have hr := e_434_3
  linear_combination hr

theorem publicBatchWrapper86_f8327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 19) = a (.wire 46 19) * a (.virt 8831) := by
  have c27375 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27376 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27377 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_4
  simp only [← c27375, ← c27376, ← c27377] at e_434_4
  have hr := e_434_4
  linear_combination hr

theorem publicBatchWrapper86_f8328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 23) = a (.wire 46 19) * a (.virt 8832) := by
  have c27378 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27379 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27380 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_5
  simp only [← c27378, ← c27379, ← c27380] at e_434_5
  have hr := e_434_5
  linear_combination hr

theorem publicBatchWrapper86_f8329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 27) = a (.wire 46 19) * a (.virt 8833) := by
  have c27381 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27382 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27383 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_6
  simp only [← c27381, ← c27382, ← c27383] at e_434_6
  have hr := e_434_6
  linear_combination hr

theorem publicBatchWrapper86_f8330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 31) = a (.wire 46 19) * a (.virt 8834) := by
  have c27384 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27385 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27386 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_7
  simp only [← c27384, ← c27385, ← c27386] at e_434_7
  have hr := e_434_7
  linear_combination hr

theorem publicBatchWrapper86_f8331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 35) = a (.wire 46 19) * a (.virt 8836) := by
  have c27387 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27388 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27389 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_8
  simp only [← c27387, ← c27388, ← c27389] at e_434_8
  have hr := e_434_8
  linear_combination hr

theorem publicBatchWrapper86_f8332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 39) = a (.wire 46 19) * a (.virt 8837) := by
  have c27390 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27391 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27392 := (publicBatchWrapper86_copies856 a h).1
  have e_434_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_9
  simp only [← c27390, ← c27391, ← c27392] at e_434_9
  have hr := e_434_9
  linear_combination hr

theorem publicBatchWrapper86_f8333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 43) = a (.wire 46 19) * a (.virt 8838) := by
  have c27393 := (publicBatchWrapper86_copies856 a h).2.1
  have c27394 := (publicBatchWrapper86_copies856 a h).2.2.1
  have c27395 := (publicBatchWrapper86_copies856 a h).2.2.2.1
  have e_434_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_10
  simp only [← c27393, ← c27394, ← c27395] at e_434_10
  have hr := e_434_10
  linear_combination hr

theorem publicBatchWrapper86_f8334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 47) = a (.wire 46 19) * a (.virt 8839) := by
  have c27396 := (publicBatchWrapper86_copies856 a h).2.2.2.2.1
  have c27397 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.1
  have c27398 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.1
  have e_434_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_11
  simp only [← c27396, ← c27397, ← c27398] at e_434_11
  have hr := e_434_11
  linear_combination hr

theorem publicBatchWrapper86_f8335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 51) = a (.wire 46 19) * a (.virt 8841) := by
  have c27399 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.1
  have c27400 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.1
  have c27401 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.1
  have e_434_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_12
  simp only [← c27399, ← c27400, ← c27401] at e_434_12
  have hr := e_434_12
  linear_combination hr

theorem publicBatchWrapper86_f8336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 55) = a (.wire 46 19) * a (.virt 8842) := by
  have c27402 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27403 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27404 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_13
  simp only [← c27402, ← c27403, ← c27404] at e_434_13
  have hr := e_434_13
  linear_combination hr

theorem publicBatchWrapper86_f8337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 59) = a (.wire 46 19) * a (.virt 8843) := by
  have c27405 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27406 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27407 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_14
  simp only [← c27405, ← c27406, ← c27407] at e_434_14
  have hr := e_434_14
  linear_combination hr

theorem publicBatchWrapper86_f8338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 63) = a (.wire 46 19) * a (.virt 8844) := by
  have c27408 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27409 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27410 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_15
  simp only [← c27408, ← c27409, ← c27410] at e_434_15
  have hr := e_434_15
  linear_combination hr

theorem publicBatchWrapper86_f8339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 67) = a (.wire 46 19) * a (.virt 8846) := by
  have c27411 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27412 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27413 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_16
  simp only [← c27411, ← c27412, ← c27413] at e_434_16
  have hr := e_434_16
  linear_combination hr

theorem publicBatchWrapper86_f8340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 71) = a (.wire 46 19) * a (.virt 8847) := by
  have c27414 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27415 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27416 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_17
  simp only [← c27414, ← c27415, ← c27416] at e_434_17
  have hr := e_434_17
  linear_combination hr

theorem publicBatchWrapper86_f8341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 75) = a (.wire 46 19) * a (.virt 8848) := by
  have c27417 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27418 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27419 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_18
  simp only [← c27417, ← c27418, ← c27419] at e_434_18
  have hr := e_434_18
  linear_combination hr

theorem publicBatchWrapper86_f8342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 434 79) = a (.wire 46 19) * a (.virt 8849) := by
  have c27420 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27421 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27422 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_434_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row434 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_434_19
  simp only [← c27420, ← c27421, ← c27422] at e_434_19
  have hr := e_434_19
  linear_combination hr

theorem publicBatchWrapper86_f8343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 3) = a (.wire 46 19) * a (.virt 8851) := by
  have c27423 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27424 := (publicBatchWrapper86_copies857 a h).1
  have c27425 := (publicBatchWrapper86_copies857 a h).2.1
  have e_435_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_0
  simp only [← c27423, ← c27424, ← c27425] at e_435_0
  have hr := e_435_0
  linear_combination hr

theorem publicBatchWrapper86_f8344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 7) = a (.wire 46 19) * a (.virt 8852) := by
  have c27426 := (publicBatchWrapper86_copies857 a h).2.2.1
  have c27427 := (publicBatchWrapper86_copies857 a h).2.2.2.1
  have c27428 := (publicBatchWrapper86_copies857 a h).2.2.2.2.1
  have e_435_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_1
  simp only [← c27426, ← c27427, ← c27428] at e_435_1
  have hr := e_435_1
  linear_combination hr

theorem publicBatchWrapper86_f8345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 11) = a (.wire 46 19) * a (.virt 8853) := by
  have c27429 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.1
  have c27430 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.1
  have c27431 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.1
  have e_435_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_2
  simp only [← c27429, ← c27430, ← c27431] at e_435_2
  have hr := e_435_2
  linear_combination hr

theorem publicBatchWrapper86_f8346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 15) = a (.wire 46 19) * a (.virt 8854) := by
  have c27432 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.1
  have c27433 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.1
  have c27434 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_435_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_3
  simp only [← c27432, ← c27433, ← c27434] at e_435_3
  have hr := e_435_3
  linear_combination hr

theorem publicBatchWrapper86_f8347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 19) = a (.wire 46 19) * a (.virt 8856) := by
  have c27435 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27436 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27437 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_4
  simp only [← c27435, ← c27436, ← c27437] at e_435_4
  have hr := e_435_4
  linear_combination hr

theorem publicBatchWrapper86_f8348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 23) = a (.wire 46 19) * a (.virt 8857) := by
  have c27438 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27439 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27440 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_5
  simp only [← c27438, ← c27439, ← c27440] at e_435_5
  have hr := e_435_5
  linear_combination hr

theorem publicBatchWrapper86_f8349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 27) = a (.wire 46 19) * a (.virt 8858) := by
  have c27441 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27442 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27443 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_6
  simp only [← c27441, ← c27442, ← c27443] at e_435_6
  have hr := e_435_6
  linear_combination hr

theorem publicBatchWrapper86_f8350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 31) = a (.wire 46 19) * a (.virt 8859) := by
  have c27444 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27445 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27446 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_7
  simp only [← c27444, ← c27445, ← c27446] at e_435_7
  have hr := e_435_7
  linear_combination hr

theorem publicBatchWrapper86_f8351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 35) = a (.wire 46 19) * a (.virt 8861) := by
  have c27447 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27448 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27449 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_8
  simp only [← c27447, ← c27448, ← c27449] at e_435_8
  have hr := e_435_8
  linear_combination hr

theorem publicBatchWrapper86_f8352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 39) = a (.wire 46 19) * a (.virt 8862) := by
  have c27450 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27451 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27452 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_9
  simp only [← c27450, ← c27451, ← c27452] at e_435_9
  have hr := e_435_9
  linear_combination hr

theorem publicBatchWrapper86_f8353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 43) = a (.wire 46 19) * a (.virt 8863) := by
  have c27453 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27454 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27455 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_435_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_10
  simp only [← c27453, ← c27454, ← c27455] at e_435_10
  have hr := e_435_10
  linear_combination hr

theorem publicBatchWrapper86_f8354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 47) = a (.wire 46 19) * a (.virt 8864) := by
  have c27456 := (publicBatchWrapper86_copies858 a h).1
  have c27457 := (publicBatchWrapper86_copies858 a h).2.1
  have c27458 := (publicBatchWrapper86_copies858 a h).2.2.1
  have e_435_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_11
  simp only [← c27456, ← c27457, ← c27458] at e_435_11
  have hr := e_435_11
  linear_combination hr

theorem publicBatchWrapper86_f8355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 51) = a (.wire 46 19) * a (.virt 8866) := by
  have c27459 := (publicBatchWrapper86_copies858 a h).2.2.2.1
  have c27460 := (publicBatchWrapper86_copies858 a h).2.2.2.2.1
  have c27461 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.1
  have e_435_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_12
  simp only [← c27459, ← c27460, ← c27461] at e_435_12
  have hr := e_435_12
  linear_combination hr

theorem publicBatchWrapper86_f8356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 55) = a (.wire 46 19) * a (.virt 8867) := by
  have c27462 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.1
  have c27463 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.1
  have c27464 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.1
  have e_435_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_13
  simp only [← c27462, ← c27463, ← c27464] at e_435_13
  have hr := e_435_13
  linear_combination hr

theorem publicBatchWrapper86_f8357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 59) = a (.wire 46 19) * a (.virt 8868) := by
  have c27465 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.1
  have c27466 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27467 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_14
  simp only [← c27465, ← c27466, ← c27467] at e_435_14
  have hr := e_435_14
  linear_combination hr

theorem publicBatchWrapper86_f8358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 63) = a (.wire 46 19) * a (.virt 8869) := by
  have c27468 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27469 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27470 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_15
  simp only [← c27468, ← c27469, ← c27470] at e_435_15
  have hr := e_435_15
  linear_combination hr

theorem publicBatchWrapper86_f8359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 67) = a (.wire 46 19) * a (.virt 8871) := by
  have c27471 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27472 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27473 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_16
  simp only [← c27471, ← c27472, ← c27473] at e_435_16
  have hr := e_435_16
  linear_combination hr

theorem publicBatchWrapper86_f8360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 71) = a (.wire 46 19) * a (.virt 8872) := by
  have c27474 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27475 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27476 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_17
  simp only [← c27474, ← c27475, ← c27476] at e_435_17
  have hr := e_435_17
  linear_combination hr

theorem publicBatchWrapper86_f8361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 75) = a (.wire 46 19) * a (.virt 8873) := by
  have c27477 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27478 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27479 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_18
  simp only [← c27477, ← c27478, ← c27479] at e_435_18
  have hr := e_435_18
  linear_combination hr

theorem publicBatchWrapper86_f8362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 435 79) = a (.wire 46 19) * a (.virt 8874) := by
  have c27480 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27481 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27482 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_435_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row435 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_435_19
  simp only [← c27480, ← c27481, ← c27482] at e_435_19
  have hr := e_435_19
  linear_combination hr

theorem publicBatchWrapper86_f8363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 3) = a (.wire 46 19) * a (.virt 8876) := by
  have c27483 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27484 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27485 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_0
  simp only [← c27483, ← c27484, ← c27485] at e_436_0
  have hr := e_436_0
  linear_combination hr

theorem publicBatchWrapper86_f8364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 7) = a (.wire 46 19) * a (.virt 8877) := by
  have c27486 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27487 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27488 := (publicBatchWrapper86_copies859 a h).1
  have e_436_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_1
  simp only [← c27486, ← c27487, ← c27488] at e_436_1
  have hr := e_436_1
  linear_combination hr

theorem publicBatchWrapper86_f8365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 11) = a (.wire 46 19) * a (.virt 8878) := by
  have c27489 := (publicBatchWrapper86_copies859 a h).2.1
  have c27490 := (publicBatchWrapper86_copies859 a h).2.2.1
  have c27491 := (publicBatchWrapper86_copies859 a h).2.2.2.1
  have e_436_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_2
  simp only [← c27489, ← c27490, ← c27491] at e_436_2
  have hr := e_436_2
  linear_combination hr

theorem publicBatchWrapper86_f8366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 15) = a (.wire 46 19) * a (.virt 8879) := by
  have c27492 := (publicBatchWrapper86_copies859 a h).2.2.2.2.1
  have c27493 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.1
  have c27494 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.1
  have e_436_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_3
  simp only [← c27492, ← c27493, ← c27494] at e_436_3
  have hr := e_436_3
  linear_combination hr

theorem publicBatchWrapper86_f8367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 19) = a (.wire 46 19) * a (.virt 8881) := by
  have c27495 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.1
  have c27496 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.1
  have c27497 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.1
  have e_436_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_4
  simp only [← c27495, ← c27496, ← c27497] at e_436_4
  have hr := e_436_4
  linear_combination hr

theorem publicBatchWrapper86_f8368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 23) = a (.wire 46 19) * a (.virt 8882) := by
  have c27498 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27499 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27500 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_5
  simp only [← c27498, ← c27499, ← c27500] at e_436_5
  have hr := e_436_5
  linear_combination hr

theorem publicBatchWrapper86_f8369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 27) = a (.wire 46 19) * a (.virt 8883) := by
  have c27501 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27502 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27503 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_6
  simp only [← c27501, ← c27502, ← c27503] at e_436_6
  have hr := e_436_6
  linear_combination hr

theorem publicBatchWrapper86_f8370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 31) = a (.wire 46 19) * a (.virt 8884) := by
  have c27504 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27505 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27506 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_7
  simp only [← c27504, ← c27505, ← c27506] at e_436_7
  have hr := e_436_7
  linear_combination hr

theorem publicBatchWrapper86_f8371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 35) = a (.wire 46 19) * a (.virt 8886) := by
  have c27507 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27508 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27509 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_8
  simp only [← c27507, ← c27508, ← c27509] at e_436_8
  have hr := e_436_8
  linear_combination hr

theorem publicBatchWrapper86_f8372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 39) = a (.wire 46 19) * a (.virt 8887) := by
  have c27510 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27511 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27512 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_9
  simp only [← c27510, ← c27511, ← c27512] at e_436_9
  have hr := e_436_9
  linear_combination hr

theorem publicBatchWrapper86_f8373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 43) = a (.wire 46 19) * a (.virt 8888) := by
  have c27513 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27514 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27515 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_10
  simp only [← c27513, ← c27514, ← c27515] at e_436_10
  have hr := e_436_10
  linear_combination hr

theorem publicBatchWrapper86_f8374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 47) = a (.wire 46 19) * a (.virt 8889) := by
  have c27516 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27517 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27518 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_11
  simp only [← c27516, ← c27517, ← c27518] at e_436_11
  have hr := e_436_11
  linear_combination hr

theorem publicBatchWrapper86_f8375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 51) = a (.wire 46 19) * a (.virt 8891) := by
  have c27519 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27520 := (publicBatchWrapper86_copies860 a h).1
  have c27521 := (publicBatchWrapper86_copies860 a h).2.1
  have e_436_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_12
  simp only [← c27519, ← c27520, ← c27521] at e_436_12
  have hr := e_436_12
  linear_combination hr

theorem publicBatchWrapper86_f8376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 55) = a (.wire 46 19) * a (.virt 8892) := by
  have c27522 := (publicBatchWrapper86_copies860 a h).2.2.1
  have c27523 := (publicBatchWrapper86_copies860 a h).2.2.2.1
  have c27524 := (publicBatchWrapper86_copies860 a h).2.2.2.2.1
  have e_436_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_13
  simp only [← c27522, ← c27523, ← c27524] at e_436_13
  have hr := e_436_13
  linear_combination hr

theorem publicBatchWrapper86_f8377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 59) = a (.wire 46 19) * a (.virt 8893) := by
  have c27525 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.1
  have c27526 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.1
  have c27527 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.1
  have e_436_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_14
  simp only [← c27525, ← c27526, ← c27527] at e_436_14
  have hr := e_436_14
  linear_combination hr

theorem publicBatchWrapper86_f8378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 63) = a (.wire 46 19) * a (.virt 8894) := by
  have c27528 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.1
  have c27529 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.1
  have c27530 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_436_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_15
  simp only [← c27528, ← c27529, ← c27530] at e_436_15
  have hr := e_436_15
  linear_combination hr

theorem publicBatchWrapper86_f8379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 67) = a (.wire 46 19) * a (.virt 8896) := by
  have c27531 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27532 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27533 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_16
  simp only [← c27531, ← c27532, ← c27533] at e_436_16
  have hr := e_436_16
  linear_combination hr

theorem publicBatchWrapper86_f8380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 71) = a (.wire 46 19) * a (.virt 8897) := by
  have c27534 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27535 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27536 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_17
  simp only [← c27534, ← c27535, ← c27536] at e_436_17
  have hr := e_436_17
  linear_combination hr

theorem publicBatchWrapper86_f8381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 75) = a (.wire 46 19) * a (.virt 8898) := by
  have c27537 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27538 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27539 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_18
  simp only [← c27537, ← c27538, ← c27539] at e_436_18
  have hr := e_436_18
  linear_combination hr

theorem publicBatchWrapper86_f8382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 436 79) = a (.wire 46 19) * a (.virt 8899) := by
  have c27540 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27541 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27542 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_436_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row436 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_436_19
  simp only [← c27540, ← c27541, ← c27542] at e_436_19
  have hr := e_436_19
  linear_combination hr

theorem publicBatchWrapper86_f8383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 3) = a (.wire 46 19) * a (.virt 8901) := by
  have c27543 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27544 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27545 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_0
  simp only [← c27543, ← c27544, ← c27545] at e_437_0
  have hr := e_437_0
  linear_combination hr

theorem publicBatchWrapper86_f8384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 7) = a (.wire 46 19) * a (.virt 8902) := by
  have c27546 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27547 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27548 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_1
  simp only [← c27546, ← c27547, ← c27548] at e_437_1
  have hr := e_437_1
  linear_combination hr

theorem publicBatchWrapper86_f8385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 11) = a (.wire 46 19) * a (.virt 8903) := by
  have c27549 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27550 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27551 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_437_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_2
  simp only [← c27549, ← c27550, ← c27551] at e_437_2
  have hr := e_437_2
  linear_combination hr

theorem publicBatchWrapper86_f8386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 15) = a (.wire 46 19) * a (.virt 8904) := by
  have c27552 := (publicBatchWrapper86_copies861 a h).1
  have c27553 := (publicBatchWrapper86_copies861 a h).2.1
  have c27554 := (publicBatchWrapper86_copies861 a h).2.2.1
  have e_437_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_3
  simp only [← c27552, ← c27553, ← c27554] at e_437_3
  have hr := e_437_3
  linear_combination hr

theorem publicBatchWrapper86_f8387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 19) = a (.wire 46 19) * a (.virt 8906) := by
  have c27555 := (publicBatchWrapper86_copies861 a h).2.2.2.1
  have c27556 := (publicBatchWrapper86_copies861 a h).2.2.2.2.1
  have c27557 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.1
  have e_437_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_4
  simp only [← c27555, ← c27556, ← c27557] at e_437_4
  have hr := e_437_4
  linear_combination hr

theorem publicBatchWrapper86_f8388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 23) = a (.wire 46 19) * a (.virt 8907) := by
  have c27558 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.1
  have c27559 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.1
  have c27560 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.1
  have e_437_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_5
  simp only [← c27558, ← c27559, ← c27560] at e_437_5
  have hr := e_437_5
  linear_combination hr

theorem publicBatchWrapper86_f8389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 27) = a (.wire 46 19) * a (.virt 8908) := by
  have c27561 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.1
  have c27562 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27563 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_6
  simp only [← c27561, ← c27562, ← c27563] at e_437_6
  have hr := e_437_6
  linear_combination hr

theorem publicBatchWrapper86_f8390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 31) = a (.wire 46 19) * a (.virt 8909) := by
  have c27564 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27565 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27566 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_7
  simp only [← c27564, ← c27565, ← c27566] at e_437_7
  have hr := e_437_7
  linear_combination hr

theorem publicBatchWrapper86_f8391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 35) = a (.wire 46 19) * a (.virt 8911) := by
  have c27567 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27568 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27569 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_8
  simp only [← c27567, ← c27568, ← c27569] at e_437_8
  have hr := e_437_8
  linear_combination hr

theorem publicBatchWrapper86_f8392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 39) = a (.wire 46 19) * a (.virt 8912) := by
  have c27570 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27571 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27572 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_9
  simp only [← c27570, ← c27571, ← c27572] at e_437_9
  have hr := e_437_9
  linear_combination hr

theorem publicBatchWrapper86_f8393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 43) = a (.wire 46 19) * a (.virt 8913) := by
  have c27573 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27574 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27575 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_10
  simp only [← c27573, ← c27574, ← c27575] at e_437_10
  have hr := e_437_10
  linear_combination hr

theorem publicBatchWrapper86_f8394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 47) = a (.wire 46 19) * a (.virt 8914) := by
  have c27576 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27577 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27578 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_11
  simp only [← c27576, ← c27577, ← c27578] at e_437_11
  have hr := e_437_11
  linear_combination hr

theorem publicBatchWrapper86_f8395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 51) = a (.wire 46 19) * a (.virt 8916) := by
  have c27579 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27580 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27581 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_12
  simp only [← c27579, ← c27580, ← c27581] at e_437_12
  have hr := e_437_12
  linear_combination hr

theorem publicBatchWrapper86_f8396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 55) = a (.wire 46 19) * a (.virt 8917) := by
  have c27582 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27583 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27584 := (publicBatchWrapper86_copies862 a h).1
  have e_437_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_13
  simp only [← c27582, ← c27583, ← c27584] at e_437_13
  have hr := e_437_13
  linear_combination hr

theorem publicBatchWrapper86_f8397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 59) = a (.wire 46 19) * a (.virt 8918) := by
  have c27585 := (publicBatchWrapper86_copies862 a h).2.1
  have c27586 := (publicBatchWrapper86_copies862 a h).2.2.1
  have c27587 := (publicBatchWrapper86_copies862 a h).2.2.2.1
  have e_437_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_14
  simp only [← c27585, ← c27586, ← c27587] at e_437_14
  have hr := e_437_14
  linear_combination hr

theorem publicBatchWrapper86_f8398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 63) = a (.wire 46 19) * a (.virt 8919) := by
  have c27588 := (publicBatchWrapper86_copies862 a h).2.2.2.2.1
  have c27589 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.1
  have c27590 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.1
  have e_437_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_15
  simp only [← c27588, ← c27589, ← c27590] at e_437_15
  have hr := e_437_15
  linear_combination hr

theorem publicBatchWrapper86_f8399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 67) = a (.wire 46 19) * a (.virt 8921) := by
  have c27591 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.1
  have c27592 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.1
  have c27593 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.1
  have e_437_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_16
  simp only [← c27591, ← c27592, ← c27593] at e_437_16
  have hr := e_437_16
  linear_combination hr

theorem publicBatchWrapper86_f8400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 71) = a (.wire 46 19) * a (.virt 8922) := by
  have c27594 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27595 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27596 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_17
  simp only [← c27594, ← c27595, ← c27596] at e_437_17
  have hr := e_437_17
  linear_combination hr

theorem publicBatchWrapper86_f8401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 75) = a (.wire 46 19) * a (.virt 8923) := by
  have c27597 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27598 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27599 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_18
  simp only [← c27597, ← c27598, ← c27599] at e_437_18
  have hr := e_437_18
  linear_combination hr

theorem publicBatchWrapper86_f8402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 437 79) = a (.wire 46 19) * a (.virt 8924) := by
  have c27600 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27601 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27602 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_437_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row437 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_437_19
  simp only [← c27600, ← c27601, ← c27602] at e_437_19
  have hr := e_437_19
  linear_combination hr

theorem publicBatchWrapper86_f8403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 3) = a (.wire 46 19) * a (.virt 8926) := by
  have c27603 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27604 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27605 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_0
  simp only [← c27603, ← c27604, ← c27605] at e_438_0
  have hr := e_438_0
  linear_combination hr

theorem publicBatchWrapper86_f8404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 7) = a (.wire 46 19) * a (.virt 8927) := by
  have c27606 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27607 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27608 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_1
  simp only [← c27606, ← c27607, ← c27608] at e_438_1
  have hr := e_438_1
  linear_combination hr

theorem publicBatchWrapper86_f8405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 11) = a (.wire 46 19) * a (.virt 8928) := by
  have c27609 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27610 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27611 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_2
  simp only [← c27609, ← c27610, ← c27611] at e_438_2
  have hr := e_438_2
  linear_combination hr

theorem publicBatchWrapper86_f8406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 15) = a (.wire 46 19) * a (.virt 8929) := by
  have c27612 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27613 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27614 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_3
  simp only [← c27612, ← c27613, ← c27614] at e_438_3
  have hr := e_438_3
  linear_combination hr

theorem publicBatchWrapper86_f8407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 19) = a (.wire 46 19) * a (.virt 8931) := by
  have c27615 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27616 := (publicBatchWrapper86_copies863 a h).1
  have c27617 := (publicBatchWrapper86_copies863 a h).2.1
  have e_438_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_4
  simp only [← c27615, ← c27616, ← c27617] at e_438_4
  have hr := e_438_4
  linear_combination hr

theorem publicBatchWrapper86_f8408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 23) = a (.wire 46 19) * a (.virt 8932) := by
  have c27618 := (publicBatchWrapper86_copies863 a h).2.2.1
  have c27619 := (publicBatchWrapper86_copies863 a h).2.2.2.1
  have c27620 := (publicBatchWrapper86_copies863 a h).2.2.2.2.1
  have e_438_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_5
  simp only [← c27618, ← c27619, ← c27620] at e_438_5
  have hr := e_438_5
  linear_combination hr

theorem publicBatchWrapper86_f8409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 27) = a (.wire 46 19) * a (.virt 8933) := by
  have c27621 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.1
  have c27622 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.1
  have c27623 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.1
  have e_438_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_6
  simp only [← c27621, ← c27622, ← c27623] at e_438_6
  have hr := e_438_6
  linear_combination hr

theorem publicBatchWrapper86_f8410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 31) = a (.wire 46 19) * a (.virt 8934) := by
  have c27624 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.1
  have c27625 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.1
  have c27626 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_438_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_7
  simp only [← c27624, ← c27625, ← c27626] at e_438_7
  have hr := e_438_7
  linear_combination hr

theorem publicBatchWrapper86_f8411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 35) = a (.wire 46 19) * a (.virt 8936) := by
  have c27627 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27628 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27629 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_8
  simp only [← c27627, ← c27628, ← c27629] at e_438_8
  have hr := e_438_8
  linear_combination hr

theorem publicBatchWrapper86_f8412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 39) = a (.wire 46 19) * a (.virt 8937) := by
  have c27630 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27631 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27632 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_9
  simp only [← c27630, ← c27631, ← c27632] at e_438_9
  have hr := e_438_9
  linear_combination hr

theorem publicBatchWrapper86_f8413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 43) = a (.wire 46 19) * a (.virt 8938) := by
  have c27633 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27634 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27635 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_10
  simp only [← c27633, ← c27634, ← c27635] at e_438_10
  have hr := e_438_10
  linear_combination hr

theorem publicBatchWrapper86_f8414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 47) = a (.wire 46 19) * a (.virt 8939) := by
  have c27636 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27637 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27638 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_11
  simp only [← c27636, ← c27637, ← c27638] at e_438_11
  have hr := e_438_11
  linear_combination hr

theorem publicBatchWrapper86_f8415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 51) = a (.wire 46 19) * a (.virt 8941) := by
  have c27639 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27640 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27641 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_12
  simp only [← c27639, ← c27640, ← c27641] at e_438_12
  have hr := e_438_12
  linear_combination hr

theorem publicBatchWrapper86_f8416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 55) = a (.wire 46 19) * a (.virt 8942) := by
  have c27642 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27643 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27644 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_13
  simp only [← c27642, ← c27643, ← c27644] at e_438_13
  have hr := e_438_13
  linear_combination hr

theorem publicBatchWrapper86_f8417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 59) = a (.wire 46 19) * a (.virt 8943) := by
  have c27645 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27646 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27647 := (publicBatchWrapper86_copies863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_438_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_14
  simp only [← c27645, ← c27646, ← c27647] at e_438_14
  have hr := e_438_14
  linear_combination hr

theorem publicBatchWrapper86_f8418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 63) = a (.wire 46 19) * a (.virt 8944) := by
  have c27648 := (publicBatchWrapper86_copies864 a h).1
  have c27649 := (publicBatchWrapper86_copies864 a h).2.1
  have c27650 := (publicBatchWrapper86_copies864 a h).2.2.1
  have e_438_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_15
  simp only [← c27648, ← c27649, ← c27650] at e_438_15
  have hr := e_438_15
  linear_combination hr

theorem publicBatchWrapper86_f8419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 67) = a (.wire 46 19) * a (.virt 8946) := by
  have c27651 := (publicBatchWrapper86_copies864 a h).2.2.2.1
  have c27652 := (publicBatchWrapper86_copies864 a h).2.2.2.2.1
  have c27653 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.1
  have e_438_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_16
  simp only [← c27651, ← c27652, ← c27653] at e_438_16
  have hr := e_438_16
  linear_combination hr

theorem publicBatchWrapper86_f8420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 71) = a (.wire 46 19) * a (.virt 8947) := by
  have c27654 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.1
  have c27655 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.1
  have c27656 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.1
  have e_438_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_17
  simp only [← c27654, ← c27655, ← c27656] at e_438_17
  have hr := e_438_17
  linear_combination hr

theorem publicBatchWrapper86_f8421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 75) = a (.wire 46 19) * a (.virt 8948) := by
  have c27657 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.1
  have c27658 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27659 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_18
  simp only [← c27657, ← c27658, ← c27659] at e_438_18
  have hr := e_438_18
  linear_combination hr

theorem publicBatchWrapper86_f8422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 438 79) = a (.wire 46 19) * a (.virt 8949) := by
  have c27660 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27661 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27662 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_438_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row438 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_438_19
  simp only [← c27660, ← c27661, ← c27662] at e_438_19
  have hr := e_438_19
  linear_combination hr

theorem publicBatchWrapper86_f8423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 3) = a (.wire 46 19) * a (.virt 8951) := by
  have c27663 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27664 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27665 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_0
  simp only [← c27663, ← c27664, ← c27665] at e_439_0
  have hr := e_439_0
  linear_combination hr

theorem publicBatchWrapper86_f8424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 7) = a (.wire 46 19) * a (.virt 8952) := by
  have c27666 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27667 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27668 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_1
  simp only [← c27666, ← c27667, ← c27668] at e_439_1
  have hr := e_439_1
  linear_combination hr

theorem publicBatchWrapper86_f8425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 11) = a (.wire 46 19) * a (.virt 8953) := by
  have c27669 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27670 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27671 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_2
  simp only [← c27669, ← c27670, ← c27671] at e_439_2
  have hr := e_439_2
  linear_combination hr

theorem publicBatchWrapper86_f8426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 15) = a (.wire 46 19) * a (.virt 8954) := by
  have c27672 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27673 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27674 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_3
  simp only [← c27672, ← c27673, ← c27674] at e_439_3
  have hr := e_439_3
  linear_combination hr

theorem publicBatchWrapper86_f8427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 19) = a (.wire 46 19) * a (.virt 8956) := by
  have c27675 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27676 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27677 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_4
  simp only [← c27675, ← c27676, ← c27677] at e_439_4
  have hr := e_439_4
  linear_combination hr

theorem publicBatchWrapper86_f8428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 23) = a (.wire 46 19) * a (.virt 8957) := by
  have c27678 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27679 := (publicBatchWrapper86_copies864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27680 := (publicBatchWrapper86_copies865 a h).1
  have e_439_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_5
  simp only [← c27678, ← c27679, ← c27680] at e_439_5
  have hr := e_439_5
  linear_combination hr

theorem publicBatchWrapper86_f8429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 27) = a (.wire 46 19) * a (.virt 8958) := by
  have c27681 := (publicBatchWrapper86_copies865 a h).2.1
  have c27682 := (publicBatchWrapper86_copies865 a h).2.2.1
  have c27683 := (publicBatchWrapper86_copies865 a h).2.2.2.1
  have e_439_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_6
  simp only [← c27681, ← c27682, ← c27683] at e_439_6
  have hr := e_439_6
  linear_combination hr

theorem publicBatchWrapper86_f8430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 31) = a (.wire 46 19) * a (.virt 8959) := by
  have c27684 := (publicBatchWrapper86_copies865 a h).2.2.2.2.1
  have c27685 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.1
  have c27686 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.1
  have e_439_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_7
  simp only [← c27684, ← c27685, ← c27686] at e_439_7
  have hr := e_439_7
  linear_combination hr

theorem publicBatchWrapper86_f8431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 35) = a (.wire 46 19) * a (.virt 8961) := by
  have c27687 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.1
  have c27688 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.1
  have c27689 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.1
  have e_439_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_8
  simp only [← c27687, ← c27688, ← c27689] at e_439_8
  have hr := e_439_8
  linear_combination hr

theorem publicBatchWrapper86_f8432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 39) = a (.wire 46 19) * a (.virt 8962) := by
  have c27690 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27691 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27692 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_9
  simp only [← c27690, ← c27691, ← c27692] at e_439_9
  have hr := e_439_9
  linear_combination hr

theorem publicBatchWrapper86_f8433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 43) = a (.wire 46 19) * a (.virt 8963) := by
  have c27693 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27694 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27695 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_10
  simp only [← c27693, ← c27694, ← c27695] at e_439_10
  have hr := e_439_10
  linear_combination hr

theorem publicBatchWrapper86_f8434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 47) = a (.wire 46 19) * a (.virt 8964) := by
  have c27696 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27697 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27698 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_11
  simp only [← c27696, ← c27697, ← c27698] at e_439_11
  have hr := e_439_11
  linear_combination hr

theorem publicBatchWrapper86_f8435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 51) = a (.wire 46 19) * a (.virt 8966) := by
  have c27699 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27700 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27701 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_12
  simp only [← c27699, ← c27700, ← c27701] at e_439_12
  have hr := e_439_12
  linear_combination hr

theorem publicBatchWrapper86_f8436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 55) = a (.wire 46 19) * a (.virt 8967) := by
  have c27702 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27703 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27704 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_13
  simp only [← c27702, ← c27703, ← c27704] at e_439_13
  have hr := e_439_13
  linear_combination hr

theorem publicBatchWrapper86_f8437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 59) = a (.wire 46 19) * a (.virt 8968) := by
  have c27705 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27706 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27707 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_14
  simp only [← c27705, ← c27706, ← c27707] at e_439_14
  have hr := e_439_14
  linear_combination hr

theorem publicBatchWrapper86_f8438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 63) = a (.wire 46 19) * a (.virt 8969) := by
  have c27708 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27709 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27710 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_439_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_15
  simp only [← c27708, ← c27709, ← c27710] at e_439_15
  have hr := e_439_15
  linear_combination hr

theorem publicBatchWrapper86_f8439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 67) = a (.wire 46 55) * a (.virt 9011) := by
  have c27711 := (publicBatchWrapper86_copies865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27712 := (publicBatchWrapper86_copies866 a h).1
  have c27713 := (publicBatchWrapper86_copies866 a h).2.1
  have e_439_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_16
  simp only [← c27711, ← c27712, ← c27713] at e_439_16
  have hr := e_439_16
  linear_combination hr

theorem publicBatchWrapper86_f8440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 71) = a (.wire 46 55) * a (.virt 9012) := by
  have c27714 := (publicBatchWrapper86_copies866 a h).2.2.1
  have c27715 := (publicBatchWrapper86_copies866 a h).2.2.2.1
  have c27716 := (publicBatchWrapper86_copies866 a h).2.2.2.2.1
  have e_439_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_17
  simp only [← c27714, ← c27715, ← c27716] at e_439_17
  have hr := e_439_17
  linear_combination hr

theorem publicBatchWrapper86_f8441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 75) = a (.wire 46 55) * a (.virt 9013) := by
  have c27717 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.1
  have c27718 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.1
  have c27719 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.1
  have e_439_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_18
  simp only [← c27717, ← c27718, ← c27719] at e_439_18
  have hr := e_439_18
  linear_combination hr

theorem publicBatchWrapper86_f8442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 439 79) = a (.wire 46 55) * a (.virt 9014) := by
  have c27720 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.1
  have c27721 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.1
  have c27722 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_439_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row439 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_439_19
  simp only [← c27720, ← c27721, ← c27722] at e_439_19
  have hr := e_439_19
  linear_combination hr

theorem publicBatchWrapper86_f8443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 3) = a (.wire 46 55) * a (.virt 9016) := by
  have c27723 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27724 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27725 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_0
  simp only [← c27723, ← c27724, ← c27725] at e_440_0
  have hr := e_440_0
  linear_combination hr

theorem publicBatchWrapper86_f8444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 7) = a (.wire 46 55) * a (.virt 9017) := by
  have c27726 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27727 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27728 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_1
  simp only [← c27726, ← c27727, ← c27728] at e_440_1
  have hr := e_440_1
  linear_combination hr

theorem publicBatchWrapper86_f8445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 11) = a (.wire 46 55) * a (.virt 9018) := by
  have c27729 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27730 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27731 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_2
  simp only [← c27729, ← c27730, ← c27731] at e_440_2
  have hr := e_440_2
  linear_combination hr

theorem publicBatchWrapper86_f8446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 15) = a (.wire 46 55) * a (.virt 9019) := by
  have c27732 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27733 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27734 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_3
  simp only [← c27732, ← c27733, ← c27734] at e_440_3
  have hr := e_440_3
  linear_combination hr

theorem publicBatchWrapper86_f8447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 19) = a (.wire 46 55) * a (.virt 9021) := by
  have c27735 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27736 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27737 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_4
  simp only [← c27735, ← c27736, ← c27737] at e_440_4
  have hr := e_440_4
  linear_combination hr

theorem publicBatchWrapper86_f8448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 23) = a (.wire 46 55) * a (.virt 9022) := by
  have c27738 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27739 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27740 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_5
  simp only [← c27738, ← c27739, ← c27740] at e_440_5
  have hr := e_440_5
  linear_combination hr

theorem publicBatchWrapper86_f8449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 27) = a (.wire 46 55) * a (.virt 9023) := by
  have c27741 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27742 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27743 := (publicBatchWrapper86_copies866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_440_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_6
  simp only [← c27741, ← c27742, ← c27743] at e_440_6
  have hr := e_440_6
  linear_combination hr

theorem publicBatchWrapper86_f8450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 31) = a (.wire 46 55) * a (.virt 9024) := by
  have c27744 := (publicBatchWrapper86_copies867 a h).1
  have c27745 := (publicBatchWrapper86_copies867 a h).2.1
  have c27746 := (publicBatchWrapper86_copies867 a h).2.2.1
  have e_440_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_7
  simp only [← c27744, ← c27745, ← c27746] at e_440_7
  have hr := e_440_7
  linear_combination hr

theorem publicBatchWrapper86_f8451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 35) = a (.wire 46 55) * a (.virt 9026) := by
  have c27747 := (publicBatchWrapper86_copies867 a h).2.2.2.1
  have c27748 := (publicBatchWrapper86_copies867 a h).2.2.2.2.1
  have c27749 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.1
  have e_440_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_8
  simp only [← c27747, ← c27748, ← c27749] at e_440_8
  have hr := e_440_8
  linear_combination hr

theorem publicBatchWrapper86_f8452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 39) = a (.wire 46 55) * a (.virt 9027) := by
  have c27750 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.1
  have c27751 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.1
  have c27752 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.1
  have e_440_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_9
  simp only [← c27750, ← c27751, ← c27752] at e_440_9
  have hr := e_440_9
  linear_combination hr

theorem publicBatchWrapper86_f8453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 43) = a (.wire 46 55) * a (.virt 9028) := by
  have c27753 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.1
  have c27754 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27755 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_10
  simp only [← c27753, ← c27754, ← c27755] at e_440_10
  have hr := e_440_10
  linear_combination hr

theorem publicBatchWrapper86_f8454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 47) = a (.wire 46 55) * a (.virt 9029) := by
  have c27756 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27757 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27758 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_11
  simp only [← c27756, ← c27757, ← c27758] at e_440_11
  have hr := e_440_11
  linear_combination hr

theorem publicBatchWrapper86_f8455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 51) = a (.wire 46 55) * a (.virt 9031) := by
  have c27759 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27760 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27761 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_12
  simp only [← c27759, ← c27760, ← c27761] at e_440_12
  have hr := e_440_12
  linear_combination hr

theorem publicBatchWrapper86_f8456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 55) = a (.wire 46 55) * a (.virt 9032) := by
  have c27762 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27763 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27764 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_13
  simp only [← c27762, ← c27763, ← c27764] at e_440_13
  have hr := e_440_13
  linear_combination hr

theorem publicBatchWrapper86_f8457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 59) = a (.wire 46 55) * a (.virt 9033) := by
  have c27765 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27766 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27767 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_14
  simp only [← c27765, ← c27766, ← c27767] at e_440_14
  have hr := e_440_14
  linear_combination hr

theorem publicBatchWrapper86_f8458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 63) = a (.wire 46 55) * a (.virt 9034) := by
  have c27768 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27769 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27770 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_15
  simp only [← c27768, ← c27769, ← c27770] at e_440_15
  have hr := e_440_15
  linear_combination hr

theorem publicBatchWrapper86_f8459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 67) = a (.wire 46 55) * a (.virt 9036) := by
  have c27771 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27772 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27773 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_440_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_16
  simp only [← c27771, ← c27772, ← c27773] at e_440_16
  have hr := e_440_16
  linear_combination hr

theorem publicBatchWrapper86_f8460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 71) = a (.wire 46 55) * a (.virt 9037) := by
  have c27774 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27775 := (publicBatchWrapper86_copies867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27776 := (publicBatchWrapper86_copies868 a h).1
  have e_440_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_17
  simp only [← c27774, ← c27775, ← c27776] at e_440_17
  have hr := e_440_17
  linear_combination hr

theorem publicBatchWrapper86_f8461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 75) = a (.wire 46 55) * a (.virt 9038) := by
  have c27777 := (publicBatchWrapper86_copies868 a h).2.1
  have c27778 := (publicBatchWrapper86_copies868 a h).2.2.1
  have c27779 := (publicBatchWrapper86_copies868 a h).2.2.2.1
  have e_440_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_18
  simp only [← c27777, ← c27778, ← c27779] at e_440_18
  have hr := e_440_18
  linear_combination hr

theorem publicBatchWrapper86_f8462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 440 79) = a (.wire 46 55) * a (.virt 9039) := by
  have c27780 := (publicBatchWrapper86_copies868 a h).2.2.2.2.1
  have c27781 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.1
  have c27782 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.1
  have e_440_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row440 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_440_19
  simp only [← c27780, ← c27781, ← c27782] at e_440_19
  have hr := e_440_19
  linear_combination hr

theorem publicBatchWrapper86_f8463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 3) = a (.wire 46 55) * a (.virt 9041) := by
  have c27783 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.1
  have c27784 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.1
  have c27785 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.1
  have e_441_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_0
  simp only [← c27783, ← c27784, ← c27785] at e_441_0
  have hr := e_441_0
  linear_combination hr

theorem publicBatchWrapper86_f8464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 7) = a (.wire 46 55) * a (.virt 9042) := by
  have c27786 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27787 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27788 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_1
  simp only [← c27786, ← c27787, ← c27788] at e_441_1
  have hr := e_441_1
  linear_combination hr

theorem publicBatchWrapper86_f8465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 11) = a (.wire 46 55) * a (.virt 9043) := by
  have c27789 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27790 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27791 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_2
  simp only [← c27789, ← c27790, ← c27791] at e_441_2
  have hr := e_441_2
  linear_combination hr

theorem publicBatchWrapper86_f8466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 15) = a (.wire 46 55) * a (.virt 9044) := by
  have c27792 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27793 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27794 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_3
  simp only [← c27792, ← c27793, ← c27794] at e_441_3
  have hr := e_441_3
  linear_combination hr

theorem publicBatchWrapper86_f8467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 19) = a (.wire 46 55) * a (.virt 9046) := by
  have c27795 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27796 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27797 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_4
  simp only [← c27795, ← c27796, ← c27797] at e_441_4
  have hr := e_441_4
  linear_combination hr

theorem publicBatchWrapper86_f8468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 23) = a (.wire 46 55) * a (.virt 9047) := by
  have c27798 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27799 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27800 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_5
  simp only [← c27798, ← c27799, ← c27800] at e_441_5
  have hr := e_441_5
  linear_combination hr

theorem publicBatchWrapper86_f8469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 27) = a (.wire 46 55) * a (.virt 9048) := by
  have c27801 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27802 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27803 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_6
  simp only [← c27801, ← c27802, ← c27803] at e_441_6
  have hr := e_441_6
  linear_combination hr

theorem publicBatchWrapper86_f8470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 31) = a (.wire 46 55) * a (.virt 9049) := by
  have c27804 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27805 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27806 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_7
  simp only [← c27804, ← c27805, ← c27806] at e_441_7
  have hr := e_441_7
  linear_combination hr

theorem publicBatchWrapper86_f8471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 35) = a (.wire 46 55) * a (.virt 9051) := by
  have c27807 := (publicBatchWrapper86_copies868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27808 := (publicBatchWrapper86_copies869 a h).1
  have c27809 := (publicBatchWrapper86_copies869 a h).2.1
  have e_441_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_8
  simp only [← c27807, ← c27808, ← c27809] at e_441_8
  have hr := e_441_8
  linear_combination hr

theorem publicBatchWrapper86_f8472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 39) = a (.wire 46 55) * a (.virt 9052) := by
  have c27810 := (publicBatchWrapper86_copies869 a h).2.2.1
  have c27811 := (publicBatchWrapper86_copies869 a h).2.2.2.1
  have c27812 := (publicBatchWrapper86_copies869 a h).2.2.2.2.1
  have e_441_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_9
  simp only [← c27810, ← c27811, ← c27812] at e_441_9
  have hr := e_441_9
  linear_combination hr

theorem publicBatchWrapper86_f8473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 43) = a (.wire 46 55) * a (.virt 9053) := by
  have c27813 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.1
  have c27814 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.1
  have c27815 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.1
  have e_441_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_10
  simp only [← c27813, ← c27814, ← c27815] at e_441_10
  have hr := e_441_10
  linear_combination hr

theorem publicBatchWrapper86_f8474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 47) = a (.wire 46 55) * a (.virt 9054) := by
  have c27816 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.1
  have c27817 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.1
  have c27818 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_441_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_11
  simp only [← c27816, ← c27817, ← c27818] at e_441_11
  have hr := e_441_11
  linear_combination hr

theorem publicBatchWrapper86_f8475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 51) = a (.wire 46 55) * a (.virt 9056) := by
  have c27819 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27820 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27821 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_12
  simp only [← c27819, ← c27820, ← c27821] at e_441_12
  have hr := e_441_12
  linear_combination hr

theorem publicBatchWrapper86_f8476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 55) = a (.wire 46 55) * a (.virt 9057) := by
  have c27822 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27823 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27824 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_13
  simp only [← c27822, ← c27823, ← c27824] at e_441_13
  have hr := e_441_13
  linear_combination hr

theorem publicBatchWrapper86_f8477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 59) = a (.wire 46 55) * a (.virt 9058) := by
  have c27825 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27826 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27827 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_14
  simp only [← c27825, ← c27826, ← c27827] at e_441_14
  have hr := e_441_14
  linear_combination hr

theorem publicBatchWrapper86_f8478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 63) = a (.wire 46 55) * a (.virt 9059) := by
  have c27828 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27829 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27830 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_15
  simp only [← c27828, ← c27829, ← c27830] at e_441_15
  have hr := e_441_15
  linear_combination hr

theorem publicBatchWrapper86_f8479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 67) = a (.wire 46 55) * a (.virt 9061) := by
  have c27831 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27832 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27833 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_16
  simp only [← c27831, ← c27832, ← c27833] at e_441_16
  have hr := e_441_16
  linear_combination hr

theorem publicBatchWrapper86_f8480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 71) = a (.wire 46 55) * a (.virt 9062) := by
  have c27834 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27835 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27836 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_441_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_17
  simp only [← c27834, ← c27835, ← c27836] at e_441_17
  have hr := e_441_17
  linear_combination hr

theorem publicBatchWrapper86_f8481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 75) = a (.wire 46 55) * a (.virt 9063) := by
  have c27837 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27838 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27839 := (publicBatchWrapper86_copies869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_441_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_18
  simp only [← c27837, ← c27838, ← c27839] at e_441_18
  have hr := e_441_18
  linear_combination hr

theorem publicBatchWrapper86_f8482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 441 79) = a (.wire 46 55) * a (.virt 9064) := by
  have c27840 := (publicBatchWrapper86_copies870 a h).1
  have c27841 := (publicBatchWrapper86_copies870 a h).2.1
  have c27842 := (publicBatchWrapper86_copies870 a h).2.2.1
  have e_441_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row441 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_441_19
  simp only [← c27840, ← c27841, ← c27842] at e_441_19
  have hr := e_441_19
  linear_combination hr

theorem publicBatchWrapper86_f8483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 3) = a (.wire 46 55) * a (.virt 9066) := by
  have c27843 := (publicBatchWrapper86_copies870 a h).2.2.2.1
  have c27844 := (publicBatchWrapper86_copies870 a h).2.2.2.2.1
  have c27845 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.1
  have e_442_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_0
  simp only [← c27843, ← c27844, ← c27845] at e_442_0
  have hr := e_442_0
  linear_combination hr

theorem publicBatchWrapper86_f8484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 7) = a (.wire 46 55) * a (.virt 9067) := by
  have c27846 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.1
  have c27847 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.1
  have c27848 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.1
  have e_442_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_1
  simp only [← c27846, ← c27847, ← c27848] at e_442_1
  have hr := e_442_1
  linear_combination hr

theorem publicBatchWrapper86_f8485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 11) = a (.wire 46 55) * a (.virt 9068) := by
  have c27849 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.1
  have c27850 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27851 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_2
  simp only [← c27849, ← c27850, ← c27851] at e_442_2
  have hr := e_442_2
  linear_combination hr

theorem publicBatchWrapper86_f8486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 15) = a (.wire 46 55) * a (.virt 9069) := by
  have c27852 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27853 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27854 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_3
  simp only [← c27852, ← c27853, ← c27854] at e_442_3
  have hr := e_442_3
  linear_combination hr

theorem publicBatchWrapper86_f8487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 19) = a (.wire 46 55) * a (.virt 9071) := by
  have c27855 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27856 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27857 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_4
  simp only [← c27855, ← c27856, ← c27857] at e_442_4
  have hr := e_442_4
  linear_combination hr

theorem publicBatchWrapper86_f8488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 23) = a (.wire 46 55) * a (.virt 9072) := by
  have c27858 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27859 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27860 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_5
  simp only [← c27858, ← c27859, ← c27860] at e_442_5
  have hr := e_442_5
  linear_combination hr

theorem publicBatchWrapper86_f8489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 27) = a (.wire 46 55) * a (.virt 9073) := by
  have c27861 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27862 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27863 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_6
  simp only [← c27861, ← c27862, ← c27863] at e_442_6
  have hr := e_442_6
  linear_combination hr

theorem publicBatchWrapper86_f8490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 31) = a (.wire 46 55) * a (.virt 9074) := by
  have c27864 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27865 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27866 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_7
  simp only [← c27864, ← c27865, ← c27866] at e_442_7
  have hr := e_442_7
  linear_combination hr

theorem publicBatchWrapper86_f8491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 35) = a (.wire 46 55) * a (.virt 9076) := by
  have c27867 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27868 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27869 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_8
  simp only [← c27867, ← c27868, ← c27869] at e_442_8
  have hr := e_442_8
  linear_combination hr

theorem publicBatchWrapper86_f8492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 39) = a (.wire 46 55) * a (.virt 9077) := by
  have c27870 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27871 := (publicBatchWrapper86_copies870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27872 := (publicBatchWrapper86_copies871 a h).1
  have e_442_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_9
  simp only [← c27870, ← c27871, ← c27872] at e_442_9
  have hr := e_442_9
  linear_combination hr

theorem publicBatchWrapper86_f8493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 43) = a (.wire 46 55) * a (.virt 9078) := by
  have c27873 := (publicBatchWrapper86_copies871 a h).2.1
  have c27874 := (publicBatchWrapper86_copies871 a h).2.2.1
  have c27875 := (publicBatchWrapper86_copies871 a h).2.2.2.1
  have e_442_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_10
  simp only [← c27873, ← c27874, ← c27875] at e_442_10
  have hr := e_442_10
  linear_combination hr

theorem publicBatchWrapper86_f8494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 47) = a (.wire 46 55) * a (.virt 9079) := by
  have c27876 := (publicBatchWrapper86_copies871 a h).2.2.2.2.1
  have c27877 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.1
  have c27878 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.1
  have e_442_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_11
  simp only [← c27876, ← c27877, ← c27878] at e_442_11
  have hr := e_442_11
  linear_combination hr

theorem publicBatchWrapper86_f8495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 51) = a (.wire 46 55) * a (.virt 9081) := by
  have c27879 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.1
  have c27880 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.1
  have c27881 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.1
  have e_442_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_12
  simp only [← c27879, ← c27880, ← c27881] at e_442_12
  have hr := e_442_12
  linear_combination hr

theorem publicBatchWrapper86_f8496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 55) = a (.wire 46 55) * a (.virt 9082) := by
  have c27882 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27883 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27884 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_13
  simp only [← c27882, ← c27883, ← c27884] at e_442_13
  have hr := e_442_13
  linear_combination hr

theorem publicBatchWrapper86_f8497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 59) = a (.wire 46 55) * a (.virt 9083) := by
  have c27885 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27886 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27887 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_14
  simp only [← c27885, ← c27886, ← c27887] at e_442_14
  have hr := e_442_14
  linear_combination hr

theorem publicBatchWrapper86_f8498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 63) = a (.wire 46 55) * a (.virt 9084) := by
  have c27888 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27889 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27890 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_15
  simp only [← c27888, ← c27889, ← c27890] at e_442_15
  have hr := e_442_15
  linear_combination hr

theorem publicBatchWrapper86_f8499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 67) = a (.wire 46 55) * a (.virt 9086) := by
  have c27891 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27892 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27893 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_16
  simp only [← c27891, ← c27892, ← c27893] at e_442_16
  have hr := e_442_16
  linear_combination hr

theorem publicBatchWrapper86_f8500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 71) = a (.wire 46 55) * a (.virt 9087) := by
  have c27894 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27895 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27896 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_17
  simp only [← c27894, ← c27895, ← c27896] at e_442_17
  have hr := e_442_17
  linear_combination hr

theorem publicBatchWrapper86_f8501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 75) = a (.wire 46 55) * a (.virt 9088) := by
  have c27897 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27898 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27899 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_18
  simp only [← c27897, ← c27898, ← c27899] at e_442_18
  have hr := e_442_18
  linear_combination hr

theorem publicBatchWrapper86_f8502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 442 79) = a (.wire 46 55) * a (.virt 9089) := by
  have c27900 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27901 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27902 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_442_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row442 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_442_19
  simp only [← c27900, ← c27901, ← c27902] at e_442_19
  have hr := e_442_19
  linear_combination hr

theorem publicBatchWrapper86_f8503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 3) = a (.wire 46 55) * a (.virt 9091) := by
  have c27903 := (publicBatchWrapper86_copies871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27904 := (publicBatchWrapper86_copies872 a h).1
  have c27905 := (publicBatchWrapper86_copies872 a h).2.1
  have e_443_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_0
  simp only [← c27903, ← c27904, ← c27905] at e_443_0
  have hr := e_443_0
  linear_combination hr

theorem publicBatchWrapper86_f8504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 7) = a (.wire 46 55) * a (.virt 9092) := by
  have c27906 := (publicBatchWrapper86_copies872 a h).2.2.1
  have c27907 := (publicBatchWrapper86_copies872 a h).2.2.2.1
  have c27908 := (publicBatchWrapper86_copies872 a h).2.2.2.2.1
  have e_443_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_1
  simp only [← c27906, ← c27907, ← c27908] at e_443_1
  have hr := e_443_1
  linear_combination hr

theorem publicBatchWrapper86_f8505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 11) = a (.wire 46 55) * a (.virt 9093) := by
  have c27909 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.1
  have c27910 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.1
  have c27911 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.1
  have e_443_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_2
  simp only [← c27909, ← c27910, ← c27911] at e_443_2
  have hr := e_443_2
  linear_combination hr

theorem publicBatchWrapper86_f8506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 15) = a (.wire 46 55) * a (.virt 9094) := by
  have c27912 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.1
  have c27913 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.1
  have c27914 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_443_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_3
  simp only [← c27912, ← c27913, ← c27914] at e_443_3
  have hr := e_443_3
  linear_combination hr

theorem publicBatchWrapper86_f8507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 19) = a (.wire 46 55) * a (.virt 9096) := by
  have c27915 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27916 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27917 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_4
  simp only [← c27915, ← c27916, ← c27917] at e_443_4
  have hr := e_443_4
  linear_combination hr

theorem publicBatchWrapper86_f8508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 23) = a (.wire 46 55) * a (.virt 9097) := by
  have c27918 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27919 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27920 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_5
  simp only [← c27918, ← c27919, ← c27920] at e_443_5
  have hr := e_443_5
  linear_combination hr

theorem publicBatchWrapper86_f8509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 27) = a (.wire 46 55) * a (.virt 9098) := by
  have c27921 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27922 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27923 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_6
  simp only [← c27921, ← c27922, ← c27923] at e_443_6
  have hr := e_443_6
  linear_combination hr

theorem publicBatchWrapper86_f8510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 31) = a (.wire 46 55) * a (.virt 9099) := by
  have c27924 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27925 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27926 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_7
  simp only [← c27924, ← c27925, ← c27926] at e_443_7
  have hr := e_443_7
  linear_combination hr

theorem publicBatchWrapper86_f8511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 35) = a (.wire 46 55) * a (.virt 9101) := by
  have c27927 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27928 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27929 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_8
  simp only [← c27927, ← c27928, ← c27929] at e_443_8
  have hr := e_443_8
  linear_combination hr

theorem publicBatchWrapper86_f8512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 39) = a (.wire 46 55) * a (.virt 9102) := by
  have c27930 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27931 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27932 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_9
  simp only [← c27930, ← c27931, ← c27932] at e_443_9
  have hr := e_443_9
  linear_combination hr

theorem publicBatchWrapper86_f8513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 43) = a (.wire 46 55) * a (.virt 9103) := by
  have c27933 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27934 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27935 := (publicBatchWrapper86_copies872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_443_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_10
  simp only [← c27933, ← c27934, ← c27935] at e_443_10
  have hr := e_443_10
  linear_combination hr

theorem publicBatchWrapper86_f8514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 47) = a (.wire 46 55) * a (.virt 9104) := by
  have c27936 := (publicBatchWrapper86_copies873 a h).1
  have c27937 := (publicBatchWrapper86_copies873 a h).2.1
  have c27938 := (publicBatchWrapper86_copies873 a h).2.2.1
  have e_443_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_11
  simp only [← c27936, ← c27937, ← c27938] at e_443_11
  have hr := e_443_11
  linear_combination hr

theorem publicBatchWrapper86_f8515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 51) = a (.wire 46 55) * a (.virt 9106) := by
  have c27939 := (publicBatchWrapper86_copies873 a h).2.2.2.1
  have c27940 := (publicBatchWrapper86_copies873 a h).2.2.2.2.1
  have c27941 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.1
  have e_443_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_12
  simp only [← c27939, ← c27940, ← c27941] at e_443_12
  have hr := e_443_12
  linear_combination hr

theorem publicBatchWrapper86_f8516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 55) = a (.wire 46 55) * a (.virt 9107) := by
  have c27942 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.1
  have c27943 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.1
  have c27944 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.1
  have e_443_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_13
  simp only [← c27942, ← c27943, ← c27944] at e_443_13
  have hr := e_443_13
  linear_combination hr

theorem publicBatchWrapper86_f8517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 59) = a (.wire 46 55) * a (.virt 9108) := by
  have c27945 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.1
  have c27946 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27947 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_14
  simp only [← c27945, ← c27946, ← c27947] at e_443_14
  have hr := e_443_14
  linear_combination hr

theorem publicBatchWrapper86_f8518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 63) = a (.wire 46 55) * a (.virt 9109) := by
  have c27948 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27949 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27950 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_15
  simp only [← c27948, ← c27949, ← c27950] at e_443_15
  have hr := e_443_15
  linear_combination hr

theorem publicBatchWrapper86_f8519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 67) = a (.wire 46 55) * a (.virt 9111) := by
  have c27951 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27952 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27953 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_16
  simp only [← c27951, ← c27952, ← c27953] at e_443_16
  have hr := e_443_16
  linear_combination hr

theorem publicBatchWrapper86_f8520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 71) = a (.wire 46 55) * a (.virt 9112) := by
  have c27954 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27955 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27956 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_17
  simp only [← c27954, ← c27955, ← c27956] at e_443_17
  have hr := e_443_17
  linear_combination hr

theorem publicBatchWrapper86_f8521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 75) = a (.wire 46 55) * a (.virt 9113) := by
  have c27957 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27958 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27959 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_18
  simp only [← c27957, ← c27958, ← c27959] at e_443_18
  have hr := e_443_18
  linear_combination hr

theorem publicBatchWrapper86_f8522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 443 79) = a (.wire 46 55) * a (.virt 9114) := by
  have c27960 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27961 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27962 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_443_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row443 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_443_19
  simp only [← c27960, ← c27961, ← c27962] at e_443_19
  have hr := e_443_19
  linear_combination hr

theorem publicBatchWrapper86_f8523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 3) = a (.wire 46 55) * a (.virt 9116) := by
  have c27963 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27964 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27965 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_0
  simp only [← c27963, ← c27964, ← c27965] at e_444_0
  have hr := e_444_0
  linear_combination hr

theorem publicBatchWrapper86_f8524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 7) = a (.wire 46 55) * a (.virt 9117) := by
  have c27966 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27967 := (publicBatchWrapper86_copies873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27968 := (publicBatchWrapper86_copies874 a h).1
  have e_444_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_1
  simp only [← c27966, ← c27967, ← c27968] at e_444_1
  have hr := e_444_1
  linear_combination hr

theorem publicBatchWrapper86_f8525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 11) = a (.wire 46 55) * a (.virt 9118) := by
  have c27969 := (publicBatchWrapper86_copies874 a h).2.1
  have c27970 := (publicBatchWrapper86_copies874 a h).2.2.1
  have c27971 := (publicBatchWrapper86_copies874 a h).2.2.2.1
  have e_444_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_2
  simp only [← c27969, ← c27970, ← c27971] at e_444_2
  have hr := e_444_2
  linear_combination hr

theorem publicBatchWrapper86_f8526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 15) = a (.wire 46 55) * a (.virt 9119) := by
  have c27972 := (publicBatchWrapper86_copies874 a h).2.2.2.2.1
  have c27973 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.1
  have c27974 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.1
  have e_444_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_3
  simp only [← c27972, ← c27973, ← c27974] at e_444_3
  have hr := e_444_3
  linear_combination hr

theorem publicBatchWrapper86_f8527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 19) = a (.wire 46 55) * a (.virt 9121) := by
  have c27975 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.1
  have c27976 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.1
  have c27977 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.1
  have e_444_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_4
  simp only [← c27975, ← c27976, ← c27977] at e_444_4
  have hr := e_444_4
  linear_combination hr

theorem publicBatchWrapper86_f8528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 23) = a (.wire 46 55) * a (.virt 9122) := by
  have c27978 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27979 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27980 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_5
  simp only [← c27978, ← c27979, ← c27980] at e_444_5
  have hr := e_444_5
  linear_combination hr

theorem publicBatchWrapper86_f8529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 27) = a (.wire 46 55) * a (.virt 9123) := by
  have c27981 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27982 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27983 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_6
  simp only [← c27981, ← c27982, ← c27983] at e_444_6
  have hr := e_444_6
  linear_combination hr

theorem publicBatchWrapper86_f8530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 31) = a (.wire 46 55) * a (.virt 9124) := by
  have c27984 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27985 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27986 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_7
  simp only [← c27984, ← c27985, ← c27986] at e_444_7
  have hr := e_444_7
  linear_combination hr

theorem publicBatchWrapper86_f8531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 35) = a (.wire 46 55) * a (.virt 9126) := by
  have c27987 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27988 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27989 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_8
  simp only [← c27987, ← c27988, ← c27989] at e_444_8
  have hr := e_444_8
  linear_combination hr

theorem publicBatchWrapper86_f8532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 39) = a (.wire 46 55) * a (.virt 9127) := by
  have c27990 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27991 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27992 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_9
  simp only [← c27990, ← c27991, ← c27992] at e_444_9
  have hr := e_444_9
  linear_combination hr

theorem publicBatchWrapper86_f8533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 43) = a (.wire 46 55) * a (.virt 9128) := by
  have c27993 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27994 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27995 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_10
  simp only [← c27993, ← c27994, ← c27995] at e_444_10
  have hr := e_444_10
  linear_combination hr

theorem publicBatchWrapper86_f8534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 47) = a (.wire 46 55) * a (.virt 9129) := by
  have c27996 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27997 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27998 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_11
  simp only [← c27996, ← c27997, ← c27998] at e_444_11
  have hr := e_444_11
  linear_combination hr

theorem publicBatchWrapper86_f8535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 51) = a (.wire 46 55) * a (.virt 9131) := by
  have c27999 := (publicBatchWrapper86_copies874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28000 := (publicBatchWrapper86_copies875 a h).1
  have c28001 := (publicBatchWrapper86_copies875 a h).2.1
  have e_444_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_12
  simp only [← c27999, ← c28000, ← c28001] at e_444_12
  have hr := e_444_12
  linear_combination hr

theorem publicBatchWrapper86_f8536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 55) = a (.wire 46 55) * a (.virt 9132) := by
  have c28002 := (publicBatchWrapper86_copies875 a h).2.2.1
  have c28003 := (publicBatchWrapper86_copies875 a h).2.2.2.1
  have c28004 := (publicBatchWrapper86_copies875 a h).2.2.2.2.1
  have e_444_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_13
  simp only [← c28002, ← c28003, ← c28004] at e_444_13
  have hr := e_444_13
  linear_combination hr

theorem publicBatchWrapper86_f8537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 59) = a (.wire 46 55) * a (.virt 9133) := by
  have c28005 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.1
  have c28006 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.1
  have c28007 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.1
  have e_444_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_14
  simp only [← c28005, ← c28006, ← c28007] at e_444_14
  have hr := e_444_14
  linear_combination hr

theorem publicBatchWrapper86_f8538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 63) = a (.wire 46 55) * a (.virt 9134) := by
  have c28008 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.1
  have c28009 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.1
  have c28010 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_444_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_15
  simp only [← c28008, ← c28009, ← c28010] at e_444_15
  have hr := e_444_15
  linear_combination hr

theorem publicBatchWrapper86_f8539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 67) = a (.wire 46 55) * a (.virt 9136) := by
  have c28011 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28012 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28013 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_16
  simp only [← c28011, ← c28012, ← c28013] at e_444_16
  have hr := e_444_16
  linear_combination hr

theorem publicBatchWrapper86_f8540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 71) = a (.wire 46 55) * a (.virt 9137) := by
  have c28014 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28015 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28016 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_17
  simp only [← c28014, ← c28015, ← c28016] at e_444_17
  have hr := e_444_17
  linear_combination hr

theorem publicBatchWrapper86_f8541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 75) = a (.wire 46 55) * a (.virt 9138) := by
  have c28017 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28018 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28019 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_18
  simp only [← c28017, ← c28018, ← c28019] at e_444_18
  have hr := e_444_18
  linear_combination hr

theorem publicBatchWrapper86_f8542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 444 79) = a (.wire 46 55) * a (.virt 9139) := by
  have c28020 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28021 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28022 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_444_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row444 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_444_19
  simp only [← c28020, ← c28021, ← c28022] at e_444_19
  have hr := e_444_19
  linear_combination hr

theorem publicBatchWrapper86_f8543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 3) = a (.wire 46 55) * a (.virt 9141) := by
  have c28023 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28024 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28025 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_0
  simp only [← c28023, ← c28024, ← c28025] at e_445_0
  have hr := e_445_0
  linear_combination hr

theorem publicBatchWrapper86_f8544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 7) = a (.wire 46 55) * a (.virt 9142) := by
  have c28026 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28027 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28028 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_1
  simp only [← c28026, ← c28027, ← c28028] at e_445_1
  have hr := e_445_1
  linear_combination hr

theorem publicBatchWrapper86_f8545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 11) = a (.wire 46 55) * a (.virt 9143) := by
  have c28029 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28030 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28031 := (publicBatchWrapper86_copies875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_445_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_2
  simp only [← c28029, ← c28030, ← c28031] at e_445_2
  have hr := e_445_2
  linear_combination hr

theorem publicBatchWrapper86_f8546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 15) = a (.wire 46 55) * a (.virt 9144) := by
  have c28032 := (publicBatchWrapper86_copies876 a h).1
  have c28033 := (publicBatchWrapper86_copies876 a h).2.1
  have c28034 := (publicBatchWrapper86_copies876 a h).2.2.1
  have e_445_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_3
  simp only [← c28032, ← c28033, ← c28034] at e_445_3
  have hr := e_445_3
  linear_combination hr

theorem publicBatchWrapper86_f8547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 19) = a (.wire 46 55) * a (.virt 9146) := by
  have c28035 := (publicBatchWrapper86_copies876 a h).2.2.2.1
  have c28036 := (publicBatchWrapper86_copies876 a h).2.2.2.2.1
  have c28037 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.1
  have e_445_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_4
  simp only [← c28035, ← c28036, ← c28037] at e_445_4
  have hr := e_445_4
  linear_combination hr

theorem publicBatchWrapper86_f8548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 23) = a (.wire 46 55) * a (.virt 9147) := by
  have c28038 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.1
  have c28039 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.1
  have c28040 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.1
  have e_445_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_5
  simp only [← c28038, ← c28039, ← c28040] at e_445_5
  have hr := e_445_5
  linear_combination hr

theorem publicBatchWrapper86_f8549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 27) = a (.wire 46 55) * a (.virt 9148) := by
  have c28041 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.1
  have c28042 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28043 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_6
  simp only [← c28041, ← c28042, ← c28043] at e_445_6
  have hr := e_445_6
  linear_combination hr

theorem publicBatchWrapper86_f8550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 31) = a (.wire 46 55) * a (.virt 9149) := by
  have c28044 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28045 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28046 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_7
  simp only [← c28044, ← c28045, ← c28046] at e_445_7
  have hr := e_445_7
  linear_combination hr

theorem publicBatchWrapper86_f8551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 35) = a (.wire 46 55) * a (.virt 9151) := by
  have c28047 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28048 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28049 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_8
  simp only [← c28047, ← c28048, ← c28049] at e_445_8
  have hr := e_445_8
  linear_combination hr

theorem publicBatchWrapper86_f8552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 39) = a (.wire 46 55) * a (.virt 9152) := by
  have c28050 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28051 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28052 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_9
  simp only [← c28050, ← c28051, ← c28052] at e_445_9
  have hr := e_445_9
  linear_combination hr

theorem publicBatchWrapper86_f8553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 43) = a (.wire 46 55) * a (.virt 9153) := by
  have c28053 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28054 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28055 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_10
  simp only [← c28053, ← c28054, ← c28055] at e_445_10
  have hr := e_445_10
  linear_combination hr

theorem publicBatchWrapper86_f8554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 47) = a (.wire 46 55) * a (.virt 9154) := by
  have c28056 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28057 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28058 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_11
  simp only [← c28056, ← c28057, ← c28058] at e_445_11
  have hr := e_445_11
  linear_combination hr

theorem publicBatchWrapper86_f8555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 51) = a (.wire 46 55) * a (.virt 9156) := by
  have c28059 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28060 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28061 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_12
  simp only [← c28059, ← c28060, ← c28061] at e_445_12
  have hr := e_445_12
  linear_combination hr

theorem publicBatchWrapper86_f8556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 55) = a (.wire 46 55) * a (.virt 9157) := by
  have c28062 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28063 := (publicBatchWrapper86_copies876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28064 := (publicBatchWrapper86_copies877 a h).1
  have e_445_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_13
  simp only [← c28062, ← c28063, ← c28064] at e_445_13
  have hr := e_445_13
  linear_combination hr

theorem publicBatchWrapper86_f8557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 59) = a (.wire 46 55) * a (.virt 9158) := by
  have c28065 := (publicBatchWrapper86_copies877 a h).2.1
  have c28066 := (publicBatchWrapper86_copies877 a h).2.2.1
  have c28067 := (publicBatchWrapper86_copies877 a h).2.2.2.1
  have e_445_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_14
  simp only [← c28065, ← c28066, ← c28067] at e_445_14
  have hr := e_445_14
  linear_combination hr

theorem publicBatchWrapper86_f8558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 63) = a (.wire 46 55) * a (.virt 9159) := by
  have c28068 := (publicBatchWrapper86_copies877 a h).2.2.2.2.1
  have c28069 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.1
  have c28070 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.1
  have e_445_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_15
  simp only [← c28068, ← c28069, ← c28070] at e_445_15
  have hr := e_445_15
  linear_combination hr

theorem publicBatchWrapper86_f8559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 67) = a (.wire 46 55) * a (.virt 9161) := by
  have c28071 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.1
  have c28072 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.1
  have c28073 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.1
  have e_445_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_16
  simp only [← c28071, ← c28072, ← c28073] at e_445_16
  have hr := e_445_16
  linear_combination hr

theorem publicBatchWrapper86_f8560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 71) = a (.wire 46 55) * a (.virt 9162) := by
  have c28074 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28075 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28076 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_17
  simp only [← c28074, ← c28075, ← c28076] at e_445_17
  have hr := e_445_17
  linear_combination hr

theorem publicBatchWrapper86_f8561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 75) = a (.wire 46 55) * a (.virt 9163) := by
  have c28077 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28078 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28079 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_18
  simp only [← c28077, ← c28078, ← c28079] at e_445_18
  have hr := e_445_18
  linear_combination hr

theorem publicBatchWrapper86_f8562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 445 79) = a (.wire 46 55) * a (.virt 9164) := by
  have c28080 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28081 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28082 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_445_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row445 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_445_19
  simp only [← c28080, ← c28081, ← c28082] at e_445_19
  have hr := e_445_19
  linear_combination hr

theorem publicBatchWrapper86_f8563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 3) = a (.wire 46 55) * a (.virt 9166) := by
  have c28083 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28084 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28085 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_0
  simp only [← c28083, ← c28084, ← c28085] at e_446_0
  have hr := e_446_0
  linear_combination hr

theorem publicBatchWrapper86_f8564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 7) = a (.wire 46 55) * a (.virt 9167) := by
  have c28086 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28087 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28088 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_1
  simp only [← c28086, ← c28087, ← c28088] at e_446_1
  have hr := e_446_1
  linear_combination hr

theorem publicBatchWrapper86_f8565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 11) = a (.wire 46 55) * a (.virt 9168) := by
  have c28089 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28090 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28091 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_2
  simp only [← c28089, ← c28090, ← c28091] at e_446_2
  have hr := e_446_2
  linear_combination hr

theorem publicBatchWrapper86_f8566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 15) = a (.wire 46 55) * a (.virt 9169) := by
  have c28092 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28093 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28094 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_3
  simp only [← c28092, ← c28093, ← c28094] at e_446_3
  have hr := e_446_3
  linear_combination hr

theorem publicBatchWrapper86_f8567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 19) = a (.wire 48 11) * a (.virt 9211) := by
  have c28095 := (publicBatchWrapper86_copies877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28096 := (publicBatchWrapper86_copies878 a h).1
  have c28097 := (publicBatchWrapper86_copies878 a h).2.1
  have e_446_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_4
  simp only [← c28095, ← c28096, ← c28097] at e_446_4
  have hr := e_446_4
  linear_combination hr

theorem publicBatchWrapper86_f8568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 23) = a (.wire 48 11) * a (.virt 9212) := by
  have c28098 := (publicBatchWrapper86_copies878 a h).2.2.1
  have c28099 := (publicBatchWrapper86_copies878 a h).2.2.2.1
  have c28100 := (publicBatchWrapper86_copies878 a h).2.2.2.2.1
  have e_446_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_5
  simp only [← c28098, ← c28099, ← c28100] at e_446_5
  have hr := e_446_5
  linear_combination hr

theorem publicBatchWrapper86_f8569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 27) = a (.wire 48 11) * a (.virt 9213) := by
  have c28101 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.1
  have c28102 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.1
  have c28103 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.1
  have e_446_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_6
  simp only [← c28101, ← c28102, ← c28103] at e_446_6
  have hr := e_446_6
  linear_combination hr

theorem publicBatchWrapper86_f8570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 31) = a (.wire 48 11) * a (.virt 9214) := by
  have c28104 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.1
  have c28105 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.1
  have c28106 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_446_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_7
  simp only [← c28104, ← c28105, ← c28106] at e_446_7
  have hr := e_446_7
  linear_combination hr

theorem publicBatchWrapper86_f8571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 35) = a (.wire 48 11) * a (.virt 9216) := by
  have c28107 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28108 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28109 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_8
  simp only [← c28107, ← c28108, ← c28109] at e_446_8
  have hr := e_446_8
  linear_combination hr

theorem publicBatchWrapper86_f8572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 39) = a (.wire 48 11) * a (.virt 9217) := by
  have c28110 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28111 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28112 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_9
  simp only [← c28110, ← c28111, ← c28112] at e_446_9
  have hr := e_446_9
  linear_combination hr

theorem publicBatchWrapper86_f8573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 43) = a (.wire 48 11) * a (.virt 9218) := by
  have c28113 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28114 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28115 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_10
  simp only [← c28113, ← c28114, ← c28115] at e_446_10
  have hr := e_446_10
  linear_combination hr

theorem publicBatchWrapper86_f8574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 47) = a (.wire 48 11) * a (.virt 9219) := by
  have c28116 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28117 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28118 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_11
  simp only [← c28116, ← c28117, ← c28118] at e_446_11
  have hr := e_446_11
  linear_combination hr

theorem publicBatchWrapper86_f8575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 51) = a (.wire 48 11) * a (.virt 9221) := by
  have c28119 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28120 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28121 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_12
  simp only [← c28119, ← c28120, ← c28121] at e_446_12
  have hr := e_446_12
  linear_combination hr

theorem publicBatchWrapper86_f8576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 55) = a (.wire 48 11) * a (.virt 9222) := by
  have c28122 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28123 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28124 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_13
  simp only [← c28122, ← c28123, ← c28124] at e_446_13
  have hr := e_446_13
  linear_combination hr

theorem publicBatchWrapper86_f8577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 59) = a (.wire 48 11) * a (.virt 9223) := by
  have c28125 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28126 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28127 := (publicBatchWrapper86_copies878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_446_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_14
  simp only [← c28125, ← c28126, ← c28127] at e_446_14
  have hr := e_446_14
  linear_combination hr

theorem publicBatchWrapper86_f8578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 63) = a (.wire 48 11) * a (.virt 9224) := by
  have c28128 := (publicBatchWrapper86_copies879 a h).1
  have c28129 := (publicBatchWrapper86_copies879 a h).2.1
  have c28130 := (publicBatchWrapper86_copies879 a h).2.2.1
  have e_446_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_15
  simp only [← c28128, ← c28129, ← c28130] at e_446_15
  have hr := e_446_15
  linear_combination hr

theorem publicBatchWrapper86_f8579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 67) = a (.wire 48 11) * a (.virt 9226) := by
  have c28131 := (publicBatchWrapper86_copies879 a h).2.2.2.1
  have c28132 := (publicBatchWrapper86_copies879 a h).2.2.2.2.1
  have c28133 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.1
  have e_446_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_16
  simp only [← c28131, ← c28132, ← c28133] at e_446_16
  have hr := e_446_16
  linear_combination hr

theorem publicBatchWrapper86_f8580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 71) = a (.wire 48 11) * a (.virt 9227) := by
  have c28134 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.1
  have c28135 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.1
  have c28136 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.1
  have e_446_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_17
  simp only [← c28134, ← c28135, ← c28136] at e_446_17
  have hr := e_446_17
  linear_combination hr

theorem publicBatchWrapper86_f8581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 75) = a (.wire 48 11) * a (.virt 9228) := by
  have c28137 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.1
  have c28138 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28139 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_18
  simp only [← c28137, ← c28138, ← c28139] at e_446_18
  have hr := e_446_18
  linear_combination hr

theorem publicBatchWrapper86_f8582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 446 79) = a (.wire 48 11) * a (.virt 9229) := by
  have c28140 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28141 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28142 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_446_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row446 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_446_19
  simp only [← c28140, ← c28141, ← c28142] at e_446_19
  have hr := e_446_19
  linear_combination hr

theorem publicBatchWrapper86_f8583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 3) = a (.wire 48 11) * a (.virt 9231) := by
  have c28143 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28144 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28145 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_0
  simp only [← c28143, ← c28144, ← c28145] at e_447_0
  have hr := e_447_0
  linear_combination hr

theorem publicBatchWrapper86_f8584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 7) = a (.wire 48 11) * a (.virt 9232) := by
  have c28146 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28147 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28148 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_1
  simp only [← c28146, ← c28147, ← c28148] at e_447_1
  have hr := e_447_1
  linear_combination hr

theorem publicBatchWrapper86_f8585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 11) = a (.wire 48 11) * a (.virt 9233) := by
  have c28149 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28150 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28151 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_2
  simp only [← c28149, ← c28150, ← c28151] at e_447_2
  have hr := e_447_2
  linear_combination hr

theorem publicBatchWrapper86_f8586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 15) = a (.wire 48 11) * a (.virt 9234) := by
  have c28152 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28153 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28154 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_3
  simp only [← c28152, ← c28153, ← c28154] at e_447_3
  have hr := e_447_3
  linear_combination hr

theorem publicBatchWrapper86_f8587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 19) = a (.wire 48 11) * a (.virt 9236) := by
  have c28155 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28156 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28157 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_4
  simp only [← c28155, ← c28156, ← c28157] at e_447_4
  have hr := e_447_4
  linear_combination hr

theorem publicBatchWrapper86_f8588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 23) = a (.wire 48 11) * a (.virt 9237) := by
  have c28158 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28159 := (publicBatchWrapper86_copies879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28160 := (publicBatchWrapper86_copies880 a h).1
  have e_447_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_5
  simp only [← c28158, ← c28159, ← c28160] at e_447_5
  have hr := e_447_5
  linear_combination hr

theorem publicBatchWrapper86_f8589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 27) = a (.wire 48 11) * a (.virt 9238) := by
  have c28161 := (publicBatchWrapper86_copies880 a h).2.1
  have c28162 := (publicBatchWrapper86_copies880 a h).2.2.1
  have c28163 := (publicBatchWrapper86_copies880 a h).2.2.2.1
  have e_447_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_6
  simp only [← c28161, ← c28162, ← c28163] at e_447_6
  have hr := e_447_6
  linear_combination hr

theorem publicBatchWrapper86_f8590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 31) = a (.wire 48 11) * a (.virt 9239) := by
  have c28164 := (publicBatchWrapper86_copies880 a h).2.2.2.2.1
  have c28165 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.1
  have c28166 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.1
  have e_447_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_7
  simp only [← c28164, ← c28165, ← c28166] at e_447_7
  have hr := e_447_7
  linear_combination hr

theorem publicBatchWrapper86_f8591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 35) = a (.wire 48 11) * a (.virt 9241) := by
  have c28167 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.1
  have c28168 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.1
  have c28169 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.1
  have e_447_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_8
  simp only [← c28167, ← c28168, ← c28169] at e_447_8
  have hr := e_447_8
  linear_combination hr

theorem publicBatchWrapper86_f8592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 39) = a (.wire 48 11) * a (.virt 9242) := by
  have c28170 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28171 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28172 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_9
  simp only [← c28170, ← c28171, ← c28172] at e_447_9
  have hr := e_447_9
  linear_combination hr

theorem publicBatchWrapper86_f8593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 43) = a (.wire 48 11) * a (.virt 9243) := by
  have c28173 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28174 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28175 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_10
  simp only [← c28173, ← c28174, ← c28175] at e_447_10
  have hr := e_447_10
  linear_combination hr

theorem publicBatchWrapper86_f8594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 47) = a (.wire 48 11) * a (.virt 9244) := by
  have c28176 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28177 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28178 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_11
  simp only [← c28176, ← c28177, ← c28178] at e_447_11
  have hr := e_447_11
  linear_combination hr

theorem publicBatchWrapper86_f8595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 51) = a (.wire 48 11) * a (.virt 9246) := by
  have c28179 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28180 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28181 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_12
  simp only [← c28179, ← c28180, ← c28181] at e_447_12
  have hr := e_447_12
  linear_combination hr

theorem publicBatchWrapper86_f8596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 55) = a (.wire 48 11) * a (.virt 9247) := by
  have c28182 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28183 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28184 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_13
  simp only [← c28182, ← c28183, ← c28184] at e_447_13
  have hr := e_447_13
  linear_combination hr

theorem publicBatchWrapper86_f8597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 59) = a (.wire 48 11) * a (.virt 9248) := by
  have c28185 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28186 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28187 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_14
  simp only [← c28185, ← c28186, ← c28187] at e_447_14
  have hr := e_447_14
  linear_combination hr

theorem publicBatchWrapper86_f8598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 63) = a (.wire 48 11) * a (.virt 9249) := by
  have c28188 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28189 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28190 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_447_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_15
  simp only [← c28188, ← c28189, ← c28190] at e_447_15
  have hr := e_447_15
  linear_combination hr

theorem publicBatchWrapper86_f8599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 67) = a (.wire 48 11) * a (.virt 9251) := by
  have c28191 := (publicBatchWrapper86_copies880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28192 := (publicBatchWrapper86_copies881 a h).1
  have c28193 := (publicBatchWrapper86_copies881 a h).2.1
  have e_447_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_16
  simp only [← c28191, ← c28192, ← c28193] at e_447_16
  have hr := e_447_16
  linear_combination hr

theorem publicBatchWrapper86_f8600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 71) = a (.wire 48 11) * a (.virt 9252) := by
  have c28194 := (publicBatchWrapper86_copies881 a h).2.2.1
  have c28195 := (publicBatchWrapper86_copies881 a h).2.2.2.1
  have c28196 := (publicBatchWrapper86_copies881 a h).2.2.2.2.1
  have e_447_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_17
  simp only [← c28194, ← c28195, ← c28196] at e_447_17
  have hr := e_447_17
  linear_combination hr

theorem publicBatchWrapper86_f8601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 75) = a (.wire 48 11) * a (.virt 9253) := by
  have c28197 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.1
  have c28198 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.1
  have c28199 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.1
  have e_447_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_18
  simp only [← c28197, ← c28198, ← c28199] at e_447_18
  have hr := e_447_18
  linear_combination hr

theorem publicBatchWrapper86_f8602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 447 79) = a (.wire 48 11) * a (.virt 9254) := by
  have c28200 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.1
  have c28201 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.1
  have c28202 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_447_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row447 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_447_19
  simp only [← c28200, ← c28201, ← c28202] at e_447_19
  have hr := e_447_19
  linear_combination hr

theorem publicBatchWrapper86_f8603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 3) = a (.wire 48 11) * a (.virt 9256) := by
  have c28203 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28204 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28205 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_0
  simp only [← c28203, ← c28204, ← c28205] at e_448_0
  have hr := e_448_0
  linear_combination hr

theorem publicBatchWrapper86_f8604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 7) = a (.wire 48 11) * a (.virt 9257) := by
  have c28206 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28207 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28208 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_1
  simp only [← c28206, ← c28207, ← c28208] at e_448_1
  have hr := e_448_1
  linear_combination hr

theorem publicBatchWrapper86_f8605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 11) = a (.wire 48 11) * a (.virt 9258) := by
  have c28209 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28210 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28211 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_2
  simp only [← c28209, ← c28210, ← c28211] at e_448_2
  have hr := e_448_2
  linear_combination hr

theorem publicBatchWrapper86_f8606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 15) = a (.wire 48 11) * a (.virt 9259) := by
  have c28212 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28213 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28214 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_3
  simp only [← c28212, ← c28213, ← c28214] at e_448_3
  have hr := e_448_3
  linear_combination hr

theorem publicBatchWrapper86_f8607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 19) = a (.wire 48 11) * a (.virt 9261) := by
  have c28215 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28216 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28217 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_4
  simp only [← c28215, ← c28216, ← c28217] at e_448_4
  have hr := e_448_4
  linear_combination hr

theorem publicBatchWrapper86_f8608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 23) = a (.wire 48 11) * a (.virt 9262) := by
  have c28218 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28219 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28220 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_5
  simp only [← c28218, ← c28219, ← c28220] at e_448_5
  have hr := e_448_5
  linear_combination hr

theorem publicBatchWrapper86_f8609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 27) = a (.wire 48 11) * a (.virt 9263) := by
  have c28221 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28222 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28223 := (publicBatchWrapper86_copies881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_448_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_6
  simp only [← c28221, ← c28222, ← c28223] at e_448_6
  have hr := e_448_6
  linear_combination hr

theorem publicBatchWrapper86_f8610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 31) = a (.wire 48 11) * a (.virt 9264) := by
  have c28224 := (publicBatchWrapper86_copies882 a h).1
  have c28225 := (publicBatchWrapper86_copies882 a h).2.1
  have c28226 := (publicBatchWrapper86_copies882 a h).2.2.1
  have e_448_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_7
  simp only [← c28224, ← c28225, ← c28226] at e_448_7
  have hr := e_448_7
  linear_combination hr

theorem publicBatchWrapper86_f8611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 35) = a (.wire 48 11) * a (.virt 9266) := by
  have c28227 := (publicBatchWrapper86_copies882 a h).2.2.2.1
  have c28228 := (publicBatchWrapper86_copies882 a h).2.2.2.2.1
  have c28229 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.1
  have e_448_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_8
  simp only [← c28227, ← c28228, ← c28229] at e_448_8
  have hr := e_448_8
  linear_combination hr

theorem publicBatchWrapper86_f8612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 39) = a (.wire 48 11) * a (.virt 9267) := by
  have c28230 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.1
  have c28231 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.1
  have c28232 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.1
  have e_448_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_9
  simp only [← c28230, ← c28231, ← c28232] at e_448_9
  have hr := e_448_9
  linear_combination hr

theorem publicBatchWrapper86_f8613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 43) = a (.wire 48 11) * a (.virt 9268) := by
  have c28233 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.1
  have c28234 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28235 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_10
  simp only [← c28233, ← c28234, ← c28235] at e_448_10
  have hr := e_448_10
  linear_combination hr

theorem publicBatchWrapper86_f8614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 47) = a (.wire 48 11) * a (.virt 9269) := by
  have c28236 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28237 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28238 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_11
  simp only [← c28236, ← c28237, ← c28238] at e_448_11
  have hr := e_448_11
  linear_combination hr

theorem publicBatchWrapper86_f8615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 51) = a (.wire 48 11) * a (.virt 9271) := by
  have c28239 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28240 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28241 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_12
  simp only [← c28239, ← c28240, ← c28241] at e_448_12
  have hr := e_448_12
  linear_combination hr

theorem publicBatchWrapper86_f8616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 55) = a (.wire 48 11) * a (.virt 9272) := by
  have c28242 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28243 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28244 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_13
  simp only [← c28242, ← c28243, ← c28244] at e_448_13
  have hr := e_448_13
  linear_combination hr

theorem publicBatchWrapper86_f8617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 59) = a (.wire 48 11) * a (.virt 9273) := by
  have c28245 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28246 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28247 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_14
  simp only [← c28245, ← c28246, ← c28247] at e_448_14
  have hr := e_448_14
  linear_combination hr

theorem publicBatchWrapper86_f8618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 63) = a (.wire 48 11) * a (.virt 9274) := by
  have c28248 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28249 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28250 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_15
  simp only [← c28248, ← c28249, ← c28250] at e_448_15
  have hr := e_448_15
  linear_combination hr

theorem publicBatchWrapper86_f8619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 67) = a (.wire 48 11) * a (.virt 9276) := by
  have c28251 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28252 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28253 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_448_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_16
  simp only [← c28251, ← c28252, ← c28253] at e_448_16
  have hr := e_448_16
  linear_combination hr

theorem publicBatchWrapper86_f8620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 71) = a (.wire 48 11) * a (.virt 9277) := by
  have c28254 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28255 := (publicBatchWrapper86_copies882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28256 := (publicBatchWrapper86_copies883 a h).1
  have e_448_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_17
  simp only [← c28254, ← c28255, ← c28256] at e_448_17
  have hr := e_448_17
  linear_combination hr

theorem publicBatchWrapper86_f8621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 75) = a (.wire 48 11) * a (.virt 9278) := by
  have c28257 := (publicBatchWrapper86_copies883 a h).2.1
  have c28258 := (publicBatchWrapper86_copies883 a h).2.2.1
  have c28259 := (publicBatchWrapper86_copies883 a h).2.2.2.1
  have e_448_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_18
  simp only [← c28257, ← c28258, ← c28259] at e_448_18
  have hr := e_448_18
  linear_combination hr

theorem publicBatchWrapper86_f8622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 448 79) = a (.wire 48 11) * a (.virt 9279) := by
  have c28260 := (publicBatchWrapper86_copies883 a h).2.2.2.2.1
  have c28261 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.1
  have c28262 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.1
  have e_448_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row448 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_448_19
  simp only [← c28260, ← c28261, ← c28262] at e_448_19
  have hr := e_448_19
  linear_combination hr

theorem publicBatchWrapper86_f8623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 3) = a (.wire 48 11) * a (.virt 9281) := by
  have c28263 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.1
  have c28264 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.1
  have c28265 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.1
  have e_449_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_0
  simp only [← c28263, ← c28264, ← c28265] at e_449_0
  have hr := e_449_0
  linear_combination hr

theorem publicBatchWrapper86_f8624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 7) = a (.wire 48 11) * a (.virt 9282) := by
  have c28266 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28267 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28268 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_1
  simp only [← c28266, ← c28267, ← c28268] at e_449_1
  have hr := e_449_1
  linear_combination hr

theorem publicBatchWrapper86_f8625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 11) = a (.wire 48 11) * a (.virt 9283) := by
  have c28269 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28270 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28271 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_2
  simp only [← c28269, ← c28270, ← c28271] at e_449_2
  have hr := e_449_2
  linear_combination hr

theorem publicBatchWrapper86_f8626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 15) = a (.wire 48 11) * a (.virt 9284) := by
  have c28272 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28273 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28274 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_3
  simp only [← c28272, ← c28273, ← c28274] at e_449_3
  have hr := e_449_3
  linear_combination hr

theorem publicBatchWrapper86_f8627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 19) = a (.wire 48 11) * a (.virt 9286) := by
  have c28275 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28276 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28277 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_4
  simp only [← c28275, ← c28276, ← c28277] at e_449_4
  have hr := e_449_4
  linear_combination hr

theorem publicBatchWrapper86_f8628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 23) = a (.wire 48 11) * a (.virt 9287) := by
  have c28278 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28279 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28280 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_5
  simp only [← c28278, ← c28279, ← c28280] at e_449_5
  have hr := e_449_5
  linear_combination hr

theorem publicBatchWrapper86_f8629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 27) = a (.wire 48 11) * a (.virt 9288) := by
  have c28281 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28282 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28283 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_6
  simp only [← c28281, ← c28282, ← c28283] at e_449_6
  have hr := e_449_6
  linear_combination hr

theorem publicBatchWrapper86_f8630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 31) = a (.wire 48 11) * a (.virt 9289) := by
  have c28284 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28285 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28286 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_7
  simp only [← c28284, ← c28285, ← c28286] at e_449_7
  have hr := e_449_7
  linear_combination hr

theorem publicBatchWrapper86_f8631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 35) = a (.wire 48 11) * a (.virt 9291) := by
  have c28287 := (publicBatchWrapper86_copies883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28288 := (publicBatchWrapper86_copies884 a h).1
  have c28289 := (publicBatchWrapper86_copies884 a h).2.1
  have e_449_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_8
  simp only [← c28287, ← c28288, ← c28289] at e_449_8
  have hr := e_449_8
  linear_combination hr

theorem publicBatchWrapper86_f8632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 39) = a (.wire 48 11) * a (.virt 9292) := by
  have c28290 := (publicBatchWrapper86_copies884 a h).2.2.1
  have c28291 := (publicBatchWrapper86_copies884 a h).2.2.2.1
  have c28292 := (publicBatchWrapper86_copies884 a h).2.2.2.2.1
  have e_449_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_9
  simp only [← c28290, ← c28291, ← c28292] at e_449_9
  have hr := e_449_9
  linear_combination hr

theorem publicBatchWrapper86_f8633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 43) = a (.wire 48 11) * a (.virt 9293) := by
  have c28293 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.1
  have c28294 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.1
  have c28295 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.1
  have e_449_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_10
  simp only [← c28293, ← c28294, ← c28295] at e_449_10
  have hr := e_449_10
  linear_combination hr

theorem publicBatchWrapper86_f8634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 47) = a (.wire 48 11) * a (.virt 9294) := by
  have c28296 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.1
  have c28297 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.1
  have c28298 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_449_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_11
  simp only [← c28296, ← c28297, ← c28298] at e_449_11
  have hr := e_449_11
  linear_combination hr

theorem publicBatchWrapper86_f8635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 51) = a (.wire 48 11) * a (.virt 9296) := by
  have c28299 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28300 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28301 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_12
  simp only [← c28299, ← c28300, ← c28301] at e_449_12
  have hr := e_449_12
  linear_combination hr

theorem publicBatchWrapper86_f8636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 55) = a (.wire 48 11) * a (.virt 9297) := by
  have c28302 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28303 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28304 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_13
  simp only [← c28302, ← c28303, ← c28304] at e_449_13
  have hr := e_449_13
  linear_combination hr

theorem publicBatchWrapper86_f8637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 59) = a (.wire 48 11) * a (.virt 9298) := by
  have c28305 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28306 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28307 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_14
  simp only [← c28305, ← c28306, ← c28307] at e_449_14
  have hr := e_449_14
  linear_combination hr

theorem publicBatchWrapper86_f8638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 63) = a (.wire 48 11) * a (.virt 9299) := by
  have c28308 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28309 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28310 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_15
  simp only [← c28308, ← c28309, ← c28310] at e_449_15
  have hr := e_449_15
  linear_combination hr

theorem publicBatchWrapper86_f8639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 67) = a (.wire 48 11) * a (.virt 9301) := by
  have c28311 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28312 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28313 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_16
  simp only [← c28311, ← c28312, ← c28313] at e_449_16
  have hr := e_449_16
  linear_combination hr

theorem publicBatchWrapper86_f8640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 71) = a (.wire 48 11) * a (.virt 9302) := by
  have c28314 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28315 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28316 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_449_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_17
  simp only [← c28314, ← c28315, ← c28316] at e_449_17
  have hr := e_449_17
  linear_combination hr

theorem publicBatchWrapper86_f8641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 75) = a (.wire 48 11) * a (.virt 9303) := by
  have c28317 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28318 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28319 := (publicBatchWrapper86_copies884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_449_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_18
  simp only [← c28317, ← c28318, ← c28319] at e_449_18
  have hr := e_449_18
  linear_combination hr

theorem publicBatchWrapper86_f8642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 449 79) = a (.wire 48 11) * a (.virt 9304) := by
  have c28320 := (publicBatchWrapper86_copies885 a h).1
  have c28321 := (publicBatchWrapper86_copies885 a h).2.1
  have c28322 := (publicBatchWrapper86_copies885 a h).2.2.1
  have e_449_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row449 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_449_19
  simp only [← c28320, ← c28321, ← c28322] at e_449_19
  have hr := e_449_19
  linear_combination hr

theorem publicBatchWrapper86_f8643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 3) = a (.wire 48 11) * a (.virt 9306) := by
  have c28323 := (publicBatchWrapper86_copies885 a h).2.2.2.1
  have c28324 := (publicBatchWrapper86_copies885 a h).2.2.2.2.1
  have c28325 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.1
  have e_450_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_0
  simp only [← c28323, ← c28324, ← c28325] at e_450_0
  have hr := e_450_0
  linear_combination hr

theorem publicBatchWrapper86_f8644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 7) = a (.wire 48 11) * a (.virt 9307) := by
  have c28326 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.1
  have c28327 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.1
  have c28328 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.1
  have e_450_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_1
  simp only [← c28326, ← c28327, ← c28328] at e_450_1
  have hr := e_450_1
  linear_combination hr

theorem publicBatchWrapper86_f8645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 11) = a (.wire 48 11) * a (.virt 9308) := by
  have c28329 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.1
  have c28330 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28331 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_2
  simp only [← c28329, ← c28330, ← c28331] at e_450_2
  have hr := e_450_2
  linear_combination hr

theorem publicBatchWrapper86_f8646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 15) = a (.wire 48 11) * a (.virt 9309) := by
  have c28332 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28333 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28334 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_3
  simp only [← c28332, ← c28333, ← c28334] at e_450_3
  have hr := e_450_3
  linear_combination hr

theorem publicBatchWrapper86_f8647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 19) = a (.wire 48 11) * a (.virt 9311) := by
  have c28335 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28336 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28337 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_4
  simp only [← c28335, ← c28336, ← c28337] at e_450_4
  have hr := e_450_4
  linear_combination hr

theorem publicBatchWrapper86_f8648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 23) = a (.wire 48 11) * a (.virt 9312) := by
  have c28338 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28339 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28340 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_5
  simp only [← c28338, ← c28339, ← c28340] at e_450_5
  have hr := e_450_5
  linear_combination hr

theorem publicBatchWrapper86_f8649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 27) = a (.wire 48 11) * a (.virt 9313) := by
  have c28341 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28342 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28343 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_6
  simp only [← c28341, ← c28342, ← c28343] at e_450_6
  have hr := e_450_6
  linear_combination hr

theorem publicBatchWrapper86_f8650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 31) = a (.wire 48 11) * a (.virt 9314) := by
  have c28344 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28345 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28346 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_7
  simp only [← c28344, ← c28345, ← c28346] at e_450_7
  have hr := e_450_7
  linear_combination hr

theorem publicBatchWrapper86_f8651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 35) = a (.wire 48 11) * a (.virt 9316) := by
  have c28347 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28348 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28349 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_8
  simp only [← c28347, ← c28348, ← c28349] at e_450_8
  have hr := e_450_8
  linear_combination hr

theorem publicBatchWrapper86_f8652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 39) = a (.wire 48 11) * a (.virt 9317) := by
  have c28350 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28351 := (publicBatchWrapper86_copies885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28352 := (publicBatchWrapper86_copies886 a h).1
  have e_450_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_9
  simp only [← c28350, ← c28351, ← c28352] at e_450_9
  have hr := e_450_9
  linear_combination hr

theorem publicBatchWrapper86_f8653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 43) = a (.wire 48 11) * a (.virt 9318) := by
  have c28353 := (publicBatchWrapper86_copies886 a h).2.1
  have c28354 := (publicBatchWrapper86_copies886 a h).2.2.1
  have c28355 := (publicBatchWrapper86_copies886 a h).2.2.2.1
  have e_450_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_10
  simp only [← c28353, ← c28354, ← c28355] at e_450_10
  have hr := e_450_10
  linear_combination hr

theorem publicBatchWrapper86_f8654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 47) = a (.wire 48 11) * a (.virt 9319) := by
  have c28356 := (publicBatchWrapper86_copies886 a h).2.2.2.2.1
  have c28357 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.1
  have c28358 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.1
  have e_450_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_11
  simp only [← c28356, ← c28357, ← c28358] at e_450_11
  have hr := e_450_11
  linear_combination hr

theorem publicBatchWrapper86_f8655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 51) = a (.wire 48 11) * a (.virt 9321) := by
  have c28359 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.1
  have c28360 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.1
  have c28361 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.1
  have e_450_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_12
  simp only [← c28359, ← c28360, ← c28361] at e_450_12
  have hr := e_450_12
  linear_combination hr

theorem publicBatchWrapper86_f8656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 55) = a (.wire 48 11) * a (.virt 9322) := by
  have c28362 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28363 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28364 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_13
  simp only [← c28362, ← c28363, ← c28364] at e_450_13
  have hr := e_450_13
  linear_combination hr

theorem publicBatchWrapper86_f8657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 59) = a (.wire 48 11) * a (.virt 9323) := by
  have c28365 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28366 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28367 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_14
  simp only [← c28365, ← c28366, ← c28367] at e_450_14
  have hr := e_450_14
  linear_combination hr

theorem publicBatchWrapper86_f8658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 63) = a (.wire 48 11) * a (.virt 9324) := by
  have c28368 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28369 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28370 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_15
  simp only [← c28368, ← c28369, ← c28370] at e_450_15
  have hr := e_450_15
  linear_combination hr

theorem publicBatchWrapper86_f8659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 67) = a (.wire 48 11) * a (.virt 9326) := by
  have c28371 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28372 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28373 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_16
  simp only [← c28371, ← c28372, ← c28373] at e_450_16
  have hr := e_450_16
  linear_combination hr

theorem publicBatchWrapper86_f8660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 71) = a (.wire 48 11) * a (.virt 9327) := by
  have c28374 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28375 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28376 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_17
  simp only [← c28374, ← c28375, ← c28376] at e_450_17
  have hr := e_450_17
  linear_combination hr

theorem publicBatchWrapper86_f8661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 75) = a (.wire 48 11) * a (.virt 9328) := by
  have c28377 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28378 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28379 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_18
  simp only [← c28377, ← c28378, ← c28379] at e_450_18
  have hr := e_450_18
  linear_combination hr

theorem publicBatchWrapper86_f8662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 450 79) = a (.wire 48 11) * a (.virt 9329) := by
  have c28380 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28381 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28382 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_450_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row450 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_450_19
  simp only [← c28380, ← c28381, ← c28382] at e_450_19
  have hr := e_450_19
  linear_combination hr

theorem publicBatchWrapper86_f8663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 3) = a (.wire 48 11) * a (.virt 9331) := by
  have c28383 := (publicBatchWrapper86_copies886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28384 := (publicBatchWrapper86_copies887 a h).1
  have c28385 := (publicBatchWrapper86_copies887 a h).2.1
  have e_451_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_0
  simp only [← c28383, ← c28384, ← c28385] at e_451_0
  have hr := e_451_0
  linear_combination hr

theorem publicBatchWrapper86_f8664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 7) = a (.wire 48 11) * a (.virt 9332) := by
  have c28386 := (publicBatchWrapper86_copies887 a h).2.2.1
  have c28387 := (publicBatchWrapper86_copies887 a h).2.2.2.1
  have c28388 := (publicBatchWrapper86_copies887 a h).2.2.2.2.1
  have e_451_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_1
  simp only [← c28386, ← c28387, ← c28388] at e_451_1
  have hr := e_451_1
  linear_combination hr

theorem publicBatchWrapper86_f8665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 11) = a (.wire 48 11) * a (.virt 9333) := by
  have c28389 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.1
  have c28390 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.1
  have c28391 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.1
  have e_451_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_2
  simp only [← c28389, ← c28390, ← c28391] at e_451_2
  have hr := e_451_2
  linear_combination hr

theorem publicBatchWrapper86_f8666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 15) = a (.wire 48 11) * a (.virt 9334) := by
  have c28392 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.1
  have c28393 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.1
  have c28394 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_451_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_3
  simp only [← c28392, ← c28393, ← c28394] at e_451_3
  have hr := e_451_3
  linear_combination hr

theorem publicBatchWrapper86_f8667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 19) = a (.wire 48 11) * a (.virt 9336) := by
  have c28395 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28396 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28397 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_4
  simp only [← c28395, ← c28396, ← c28397] at e_451_4
  have hr := e_451_4
  linear_combination hr

theorem publicBatchWrapper86_f8668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 23) = a (.wire 48 11) * a (.virt 9337) := by
  have c28398 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28399 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28400 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_5
  simp only [← c28398, ← c28399, ← c28400] at e_451_5
  have hr := e_451_5
  linear_combination hr

theorem publicBatchWrapper86_f8669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 27) = a (.wire 48 11) * a (.virt 9338) := by
  have c28401 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28402 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28403 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_6
  simp only [← c28401, ← c28402, ← c28403] at e_451_6
  have hr := e_451_6
  linear_combination hr

theorem publicBatchWrapper86_f8670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 31) = a (.wire 48 11) * a (.virt 9339) := by
  have c28404 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28405 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28406 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_7
  simp only [← c28404, ← c28405, ← c28406] at e_451_7
  have hr := e_451_7
  linear_combination hr

theorem publicBatchWrapper86_f8671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 35) = a (.wire 48 11) * a (.virt 9341) := by
  have c28407 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28408 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28409 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_8
  simp only [← c28407, ← c28408, ← c28409] at e_451_8
  have hr := e_451_8
  linear_combination hr

theorem publicBatchWrapper86_f8672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 39) = a (.wire 48 11) * a (.virt 9342) := by
  have c28410 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28411 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28412 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_9
  simp only [← c28410, ← c28411, ← c28412] at e_451_9
  have hr := e_451_9
  linear_combination hr

theorem publicBatchWrapper86_f8673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 43) = a (.wire 48 11) * a (.virt 9343) := by
  have c28413 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28414 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28415 := (publicBatchWrapper86_copies887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_451_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_10
  simp only [← c28413, ← c28414, ← c28415] at e_451_10
  have hr := e_451_10
  linear_combination hr

theorem publicBatchWrapper86_f8674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 47) = a (.wire 48 11) * a (.virt 9344) := by
  have c28416 := (publicBatchWrapper86_copies888 a h).1
  have c28417 := (publicBatchWrapper86_copies888 a h).2.1
  have c28418 := (publicBatchWrapper86_copies888 a h).2.2.1
  have e_451_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_11
  simp only [← c28416, ← c28417, ← c28418] at e_451_11
  have hr := e_451_11
  linear_combination hr

theorem publicBatchWrapper86_f8675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 51) = a (.wire 48 11) * a (.virt 9346) := by
  have c28419 := (publicBatchWrapper86_copies888 a h).2.2.2.1
  have c28420 := (publicBatchWrapper86_copies888 a h).2.2.2.2.1
  have c28421 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.1
  have e_451_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_12
  simp only [← c28419, ← c28420, ← c28421] at e_451_12
  have hr := e_451_12
  linear_combination hr

theorem publicBatchWrapper86_f8676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 55) = a (.wire 48 11) * a (.virt 9347) := by
  have c28422 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.1
  have c28423 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.1
  have c28424 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.1
  have e_451_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_13
  simp only [← c28422, ← c28423, ← c28424] at e_451_13
  have hr := e_451_13
  linear_combination hr

theorem publicBatchWrapper86_f8677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 59) = a (.wire 48 11) * a (.virt 9348) := by
  have c28425 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.1
  have c28426 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28427 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_14
  simp only [← c28425, ← c28426, ← c28427] at e_451_14
  have hr := e_451_14
  linear_combination hr

theorem publicBatchWrapper86_f8678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 63) = a (.wire 48 11) * a (.virt 9349) := by
  have c28428 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28429 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28430 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_15
  simp only [← c28428, ← c28429, ← c28430] at e_451_15
  have hr := e_451_15
  linear_combination hr

theorem publicBatchWrapper86_f8679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 67) = a (.wire 48 11) * a (.virt 9351) := by
  have c28431 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28432 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28433 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_16
  simp only [← c28431, ← c28432, ← c28433] at e_451_16
  have hr := e_451_16
  linear_combination hr

theorem publicBatchWrapper86_f8680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 71) = a (.wire 48 11) * a (.virt 9352) := by
  have c28434 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28435 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28436 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_17
  simp only [← c28434, ← c28435, ← c28436] at e_451_17
  have hr := e_451_17
  linear_combination hr

theorem publicBatchWrapper86_f8681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 75) = a (.wire 48 11) * a (.virt 9353) := by
  have c28437 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28438 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28439 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_18
  simp only [← c28437, ← c28438, ← c28439] at e_451_18
  have hr := e_451_18
  linear_combination hr

theorem publicBatchWrapper86_f8682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 451 79) = a (.wire 48 11) * a (.virt 9354) := by
  have c28440 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28441 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28442 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_451_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row451 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_451_19
  simp only [← c28440, ← c28441, ← c28442] at e_451_19
  have hr := e_451_19
  linear_combination hr

theorem publicBatchWrapper86_f8683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 3) = a (.wire 48 11) * a (.virt 9356) := by
  have c28443 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28444 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28445 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_0
  simp only [← c28443, ← c28444, ← c28445] at e_452_0
  have hr := e_452_0
  linear_combination hr

theorem publicBatchWrapper86_f8684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 7) = a (.wire 48 11) * a (.virt 9357) := by
  have c28446 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28447 := (publicBatchWrapper86_copies888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28448 := (publicBatchWrapper86_copies889 a h).1
  have e_452_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_1
  simp only [← c28446, ← c28447, ← c28448] at e_452_1
  have hr := e_452_1
  linear_combination hr

theorem publicBatchWrapper86_f8685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 11) = a (.wire 48 11) * a (.virt 9358) := by
  have c28449 := (publicBatchWrapper86_copies889 a h).2.1
  have c28450 := (publicBatchWrapper86_copies889 a h).2.2.1
  have c28451 := (publicBatchWrapper86_copies889 a h).2.2.2.1
  have e_452_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_2
  simp only [← c28449, ← c28450, ← c28451] at e_452_2
  have hr := e_452_2
  linear_combination hr

theorem publicBatchWrapper86_f8686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 15) = a (.wire 48 11) * a (.virt 9359) := by
  have c28452 := (publicBatchWrapper86_copies889 a h).2.2.2.2.1
  have c28453 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.1
  have c28454 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.1
  have e_452_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_3
  simp only [← c28452, ← c28453, ← c28454] at e_452_3
  have hr := e_452_3
  linear_combination hr

theorem publicBatchWrapper86_f8687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 19) = a (.wire 48 11) * a (.virt 9361) := by
  have c28455 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.1
  have c28456 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.1
  have c28457 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.1
  have e_452_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_4
  simp only [← c28455, ← c28456, ← c28457] at e_452_4
  have hr := e_452_4
  linear_combination hr

theorem publicBatchWrapper86_f8688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 23) = a (.wire 48 11) * a (.virt 9362) := by
  have c28458 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28459 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28460 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_5
  simp only [← c28458, ← c28459, ← c28460] at e_452_5
  have hr := e_452_5
  linear_combination hr

theorem publicBatchWrapper86_f8689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 27) = a (.wire 48 11) * a (.virt 9363) := by
  have c28461 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28462 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28463 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_6
  simp only [← c28461, ← c28462, ← c28463] at e_452_6
  have hr := e_452_6
  linear_combination hr

theorem publicBatchWrapper86_f8690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 31) = a (.wire 48 11) * a (.virt 9364) := by
  have c28464 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28465 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28466 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_7
  simp only [← c28464, ← c28465, ← c28466] at e_452_7
  have hr := e_452_7
  linear_combination hr

theorem publicBatchWrapper86_f8691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 35) = a (.wire 48 11) * a (.virt 9366) := by
  have c28467 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28468 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28469 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_8
  simp only [← c28467, ← c28468, ← c28469] at e_452_8
  have hr := e_452_8
  linear_combination hr

theorem publicBatchWrapper86_f8692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 39) = a (.wire 48 11) * a (.virt 9367) := by
  have c28470 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28471 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28472 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_9
  simp only [← c28470, ← c28471, ← c28472] at e_452_9
  have hr := e_452_9
  linear_combination hr

theorem publicBatchWrapper86_f8693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 43) = a (.wire 48 11) * a (.virt 9368) := by
  have c28473 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28474 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28475 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_10
  simp only [← c28473, ← c28474, ← c28475] at e_452_10
  have hr := e_452_10
  linear_combination hr

theorem publicBatchWrapper86_f8694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 47) = a (.wire 48 11) * a (.virt 9369) := by
  have c28476 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28477 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28478 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_11
  simp only [← c28476, ← c28477, ← c28478] at e_452_11
  have hr := e_452_11
  linear_combination hr

theorem publicBatchWrapper86_f8695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 51) = a (.wire 48 47) * a (.virt 9411) := by
  have c28479 := (publicBatchWrapper86_copies889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c28480 := (publicBatchWrapper86_copies890 a h).1
  have c28481 := (publicBatchWrapper86_copies890 a h).2.1
  have e_452_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_12
  simp only [← c28479, ← c28480, ← c28481] at e_452_12
  have hr := e_452_12
  linear_combination hr

theorem publicBatchWrapper86_f8696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 55) = a (.wire 48 47) * a (.virt 9412) := by
  have c28482 := (publicBatchWrapper86_copies890 a h).2.2.1
  have c28483 := (publicBatchWrapper86_copies890 a h).2.2.2.1
  have c28484 := (publicBatchWrapper86_copies890 a h).2.2.2.2.1
  have e_452_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_13
  simp only [← c28482, ← c28483, ← c28484] at e_452_13
  have hr := e_452_13
  linear_combination hr

theorem publicBatchWrapper86_f8697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 59) = a (.wire 48 47) * a (.virt 9413) := by
  have c28485 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.1
  have c28486 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.1
  have c28487 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.1
  have e_452_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_14
  simp only [← c28485, ← c28486, ← c28487] at e_452_14
  have hr := e_452_14
  linear_combination hr

theorem publicBatchWrapper86_f8698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 63) = a (.wire 48 47) * a (.virt 9414) := by
  have c28488 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.1
  have c28489 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.1
  have c28490 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_452_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_15
  simp only [← c28488, ← c28489, ← c28490] at e_452_15
  have hr := e_452_15
  linear_combination hr

theorem publicBatchWrapper86_f8699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 67) = a (.wire 48 47) * a (.virt 9416) := by
  have c28491 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c28492 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28493 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_16
  simp only [← c28491, ← c28492, ← c28493] at e_452_16
  have hr := e_452_16
  linear_combination hr

theorem publicBatchWrapper86_f8700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 71) = a (.wire 48 47) * a (.virt 9417) := by
  have c28494 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28495 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28496 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_17
  simp only [← c28494, ← c28495, ← c28496] at e_452_17
  have hr := e_452_17
  linear_combination hr

theorem publicBatchWrapper86_f8701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 75) = a (.wire 48 47) * a (.virt 9418) := by
  have c28497 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28498 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28499 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_18
  simp only [← c28497, ← c28498, ← c28499] at e_452_18
  have hr := e_452_18
  linear_combination hr

theorem publicBatchWrapper86_f8702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 452 79) = a (.wire 48 47) * a (.virt 9419) := by
  have c28500 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28501 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28502 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_452_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row452 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_452_19
  simp only [← c28500, ← c28501, ← c28502] at e_452_19
  have hr := e_452_19
  linear_combination hr

theorem publicBatchWrapper86_f8703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 3) = a (.wire 48 47) * a (.virt 9421) := by
  have c28503 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28504 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28505 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_0
  simp only [← c28503, ← c28504, ← c28505] at e_453_0
  have hr := e_453_0
  linear_combination hr

theorem publicBatchWrapper86_f8704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 7) = a (.wire 48 47) * a (.virt 9422) := by
  have c28506 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28507 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28508 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_1
  simp only [← c28506, ← c28507, ← c28508] at e_453_1
  have hr := e_453_1
  linear_combination hr

theorem publicBatchWrapper86_f8705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 11) = a (.wire 48 47) * a (.virt 9423) := by
  have c28509 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28510 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28511 := (publicBatchWrapper86_copies890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_453_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_2
  simp only [← c28509, ← c28510, ← c28511] at e_453_2
  have hr := e_453_2
  linear_combination hr

theorem publicBatchWrapper86_f8706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 15) = a (.wire 48 47) * a (.virt 9424) := by
  have c28512 := (publicBatchWrapper86_copies891 a h).1
  have c28513 := (publicBatchWrapper86_copies891 a h).2.1
  have c28514 := (publicBatchWrapper86_copies891 a h).2.2.1
  have e_453_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_3
  simp only [← c28512, ← c28513, ← c28514] at e_453_3
  have hr := e_453_3
  linear_combination hr

theorem publicBatchWrapper86_f8707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 19) = a (.wire 48 47) * a (.virt 9426) := by
  have c28515 := (publicBatchWrapper86_copies891 a h).2.2.2.1
  have c28516 := (publicBatchWrapper86_copies891 a h).2.2.2.2.1
  have c28517 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.1
  have e_453_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_4
  simp only [← c28515, ← c28516, ← c28517] at e_453_4
  have hr := e_453_4
  linear_combination hr

theorem publicBatchWrapper86_f8708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 23) = a (.wire 48 47) * a (.virt 9427) := by
  have c28518 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.1
  have c28519 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.1
  have c28520 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.1
  have e_453_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_5
  simp only [← c28518, ← c28519, ← c28520] at e_453_5
  have hr := e_453_5
  linear_combination hr

theorem publicBatchWrapper86_f8709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 27) = a (.wire 48 47) * a (.virt 9428) := by
  have c28521 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.1
  have c28522 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.1
  have c28523 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_6
  simp only [← c28521, ← c28522, ← c28523] at e_453_6
  have hr := e_453_6
  linear_combination hr

theorem publicBatchWrapper86_f8710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 453 31) = a (.wire 48 47) * a (.virt 9429) := by
  have c28524 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28525 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c28526 := (publicBatchWrapper86_copies891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_453_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row453 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_453_7
  simp only [← c28524, ← c28525, ← c28526] at e_453_7
  have hr := e_453_7
  linear_combination hr

end Plonky2Spec.Generated
