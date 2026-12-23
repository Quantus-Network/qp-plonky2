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

theorem publicBatchWrapper86_f4711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 35) = a (.wire 17 15) * a (.virt 3151) := by
  have c16527 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16528 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16529 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_8
  simp only [← c16527, ← c16528, ← c16529] at e_253_8
  have hr := e_253_8
  linear_combination hr

theorem publicBatchWrapper86_f4712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 39) = a (.wire 17 15) * a (.virt 3152) := by
  have c16530 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16531 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16532 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_9
  simp only [← c16530, ← c16531, ← c16532] at e_253_9
  have hr := e_253_9
  linear_combination hr

theorem publicBatchWrapper86_f4713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 43) = a (.wire 17 15) * a (.virt 3153) := by
  have c16533 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16534 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16535 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_10
  simp only [← c16533, ← c16534, ← c16535] at e_253_10
  have hr := e_253_10
  linear_combination hr

theorem publicBatchWrapper86_f4714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 47) = a (.wire 17 15) * a (.virt 3154) := by
  have c16536 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16537 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16538 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_11
  simp only [← c16536, ← c16537, ← c16538] at e_253_11
  have hr := e_253_11
  linear_combination hr

theorem publicBatchWrapper86_f4715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 51) = a (.wire 17 15) * a (.virt 3156) := by
  have c16539 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16540 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16541 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_12
  simp only [← c16539, ← c16540, ← c16541] at e_253_12
  have hr := e_253_12
  linear_combination hr

theorem publicBatchWrapper86_f4716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 55) = a (.wire 17 15) * a (.virt 3157) := by
  have c16542 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16543 := (publicBatchWrapper86_copies516 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16544 := (publicBatchWrapper86_copies517 a h).1
  have e_253_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_13
  simp only [← c16542, ← c16543, ← c16544] at e_253_13
  have hr := e_253_13
  linear_combination hr

theorem publicBatchWrapper86_f4717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 59) = a (.wire 17 15) * a (.virt 3158) := by
  have c16545 := (publicBatchWrapper86_copies517 a h).2.1
  have c16546 := (publicBatchWrapper86_copies517 a h).2.2.1
  have c16547 := (publicBatchWrapper86_copies517 a h).2.2.2.1
  have e_253_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_14
  simp only [← c16545, ← c16546, ← c16547] at e_253_14
  have hr := e_253_14
  linear_combination hr

theorem publicBatchWrapper86_f4718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 63) = a (.wire 17 15) * a (.virt 3159) := by
  have c16548 := (publicBatchWrapper86_copies517 a h).2.2.2.2.1
  have c16549 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.1
  have c16550 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.1
  have e_253_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_15
  simp only [← c16548, ← c16549, ← c16550] at e_253_15
  have hr := e_253_15
  linear_combination hr

theorem publicBatchWrapper86_f4719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 67) = a (.wire 17 15) * a (.virt 3161) := by
  have c16551 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.1
  have c16552 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.1
  have c16553 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.1
  have e_253_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_16
  simp only [← c16551, ← c16552, ← c16553] at e_253_16
  have hr := e_253_16
  linear_combination hr

theorem publicBatchWrapper86_f4720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 71) = a (.wire 17 15) * a (.virt 3162) := by
  have c16554 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16555 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16556 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_17
  simp only [← c16554, ← c16555, ← c16556] at e_253_17
  have hr := e_253_17
  linear_combination hr

theorem publicBatchWrapper86_f4721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 75) = a (.wire 17 15) * a (.virt 3163) := by
  have c16557 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16558 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16559 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_18
  simp only [← c16557, ← c16558, ← c16559] at e_253_18
  have hr := e_253_18
  linear_combination hr

theorem publicBatchWrapper86_f4722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 253 79) = a (.wire 17 15) * a (.virt 3164) := by
  have c16560 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16561 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16562 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_253_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row253 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_253_19
  simp only [← c16560, ← c16561, ← c16562] at e_253_19
  have hr := e_253_19
  linear_combination hr

theorem publicBatchWrapper86_f4723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 3) = a (.wire 17 15) * a (.virt 3166) := by
  have c16563 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16564 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16565 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_0
  simp only [← c16563, ← c16564, ← c16565] at e_254_0
  have hr := e_254_0
  linear_combination hr

theorem publicBatchWrapper86_f4724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 7) = a (.wire 17 15) * a (.virt 3167) := by
  have c16566 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16567 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16568 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_1
  simp only [← c16566, ← c16567, ← c16568] at e_254_1
  have hr := e_254_1
  linear_combination hr

theorem publicBatchWrapper86_f4725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 11) = a (.wire 17 15) * a (.virt 3168) := by
  have c16569 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16570 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16571 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_2
  simp only [← c16569, ← c16570, ← c16571] at e_254_2
  have hr := e_254_2
  linear_combination hr

theorem publicBatchWrapper86_f4726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 15) = a (.wire 17 15) * a (.virt 3169) := by
  have c16572 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16573 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16574 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_3
  simp only [← c16572, ← c16573, ← c16574] at e_254_3
  have hr := e_254_3
  linear_combination hr

theorem publicBatchWrapper86_f4727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 19) = a (.wire 17 51) * a (.virt 3211) := by
  have c16575 := (publicBatchWrapper86_copies517 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16576 := (publicBatchWrapper86_copies518 a h).1
  have c16577 := (publicBatchWrapper86_copies518 a h).2.1
  have e_254_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_4
  simp only [← c16575, ← c16576, ← c16577] at e_254_4
  have hr := e_254_4
  linear_combination hr

theorem publicBatchWrapper86_f4728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 23) = a (.wire 17 51) * a (.virt 3212) := by
  have c16578 := (publicBatchWrapper86_copies518 a h).2.2.1
  have c16579 := (publicBatchWrapper86_copies518 a h).2.2.2.1
  have c16580 := (publicBatchWrapper86_copies518 a h).2.2.2.2.1
  have e_254_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_5
  simp only [← c16578, ← c16579, ← c16580] at e_254_5
  have hr := e_254_5
  linear_combination hr

theorem publicBatchWrapper86_f4729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 27) = a (.wire 17 51) * a (.virt 3213) := by
  have c16581 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.1
  have c16582 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.1
  have c16583 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.1
  have e_254_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_6
  simp only [← c16581, ← c16582, ← c16583] at e_254_6
  have hr := e_254_6
  linear_combination hr

theorem publicBatchWrapper86_f4730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 31) = a (.wire 17 51) * a (.virt 3214) := by
  have c16584 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.1
  have c16585 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.1
  have c16586 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_254_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_7
  simp only [← c16584, ← c16585, ← c16586] at e_254_7
  have hr := e_254_7
  linear_combination hr

theorem publicBatchWrapper86_f4731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 35) = a (.wire 17 51) * a (.virt 3216) := by
  have c16587 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16588 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16589 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_8
  simp only [← c16587, ← c16588, ← c16589] at e_254_8
  have hr := e_254_8
  linear_combination hr

theorem publicBatchWrapper86_f4732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 39) = a (.wire 17 51) * a (.virt 3217) := by
  have c16590 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16591 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16592 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_9
  simp only [← c16590, ← c16591, ← c16592] at e_254_9
  have hr := e_254_9
  linear_combination hr

theorem publicBatchWrapper86_f4733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 43) = a (.wire 17 51) * a (.virt 3218) := by
  have c16593 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16594 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16595 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_10
  simp only [← c16593, ← c16594, ← c16595] at e_254_10
  have hr := e_254_10
  linear_combination hr

theorem publicBatchWrapper86_f4734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 47) = a (.wire 17 51) * a (.virt 3219) := by
  have c16596 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16597 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16598 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_11
  simp only [← c16596, ← c16597, ← c16598] at e_254_11
  have hr := e_254_11
  linear_combination hr

theorem publicBatchWrapper86_f4735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 51) = a (.wire 17 51) * a (.virt 3221) := by
  have c16599 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16600 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16601 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_12
  simp only [← c16599, ← c16600, ← c16601] at e_254_12
  have hr := e_254_12
  linear_combination hr

theorem publicBatchWrapper86_f4736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 55) = a (.wire 17 51) * a (.virt 3222) := by
  have c16602 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16603 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16604 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_13
  simp only [← c16602, ← c16603, ← c16604] at e_254_13
  have hr := e_254_13
  linear_combination hr

theorem publicBatchWrapper86_f4737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 59) = a (.wire 17 51) * a (.virt 3223) := by
  have c16605 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16606 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16607 := (publicBatchWrapper86_copies518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_254_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_14
  simp only [← c16605, ← c16606, ← c16607] at e_254_14
  have hr := e_254_14
  linear_combination hr

theorem publicBatchWrapper86_f4738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 63) = a (.wire 17 51) * a (.virt 3224) := by
  have c16608 := (publicBatchWrapper86_copies519 a h).1
  have c16609 := (publicBatchWrapper86_copies519 a h).2.1
  have c16610 := (publicBatchWrapper86_copies519 a h).2.2.1
  have e_254_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_15
  simp only [← c16608, ← c16609, ← c16610] at e_254_15
  have hr := e_254_15
  linear_combination hr

theorem publicBatchWrapper86_f4739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 67) = a (.wire 17 51) * a (.virt 3226) := by
  have c16611 := (publicBatchWrapper86_copies519 a h).2.2.2.1
  have c16612 := (publicBatchWrapper86_copies519 a h).2.2.2.2.1
  have c16613 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.1
  have e_254_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_16
  simp only [← c16611, ← c16612, ← c16613] at e_254_16
  have hr := e_254_16
  linear_combination hr

theorem publicBatchWrapper86_f4740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 71) = a (.wire 17 51) * a (.virt 3227) := by
  have c16614 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.1
  have c16615 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.1
  have c16616 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.1
  have e_254_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_17
  simp only [← c16614, ← c16615, ← c16616] at e_254_17
  have hr := e_254_17
  linear_combination hr

theorem publicBatchWrapper86_f4741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 75) = a (.wire 17 51) * a (.virt 3228) := by
  have c16617 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.1
  have c16618 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16619 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_18
  simp only [← c16617, ← c16618, ← c16619] at e_254_18
  have hr := e_254_18
  linear_combination hr

theorem publicBatchWrapper86_f4742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 254 79) = a (.wire 17 51) * a (.virt 3229) := by
  have c16620 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16621 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16622 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_254_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row254 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_254_19
  simp only [← c16620, ← c16621, ← c16622] at e_254_19
  have hr := e_254_19
  linear_combination hr

theorem publicBatchWrapper86_f4743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 3) = a (.wire 17 51) * a (.virt 3231) := by
  have c16623 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16624 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16625 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_0
  simp only [← c16623, ← c16624, ← c16625] at e_255_0
  have hr := e_255_0
  linear_combination hr

theorem publicBatchWrapper86_f4744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 7) = a (.wire 17 51) * a (.virt 3232) := by
  have c16626 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16627 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16628 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_1
  simp only [← c16626, ← c16627, ← c16628] at e_255_1
  have hr := e_255_1
  linear_combination hr

theorem publicBatchWrapper86_f4745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 11) = a (.wire 17 51) * a (.virt 3233) := by
  have c16629 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16630 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16631 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_2
  simp only [← c16629, ← c16630, ← c16631] at e_255_2
  have hr := e_255_2
  linear_combination hr

theorem publicBatchWrapper86_f4746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 15) = a (.wire 17 51) * a (.virt 3234) := by
  have c16632 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16633 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16634 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_3
  simp only [← c16632, ← c16633, ← c16634] at e_255_3
  have hr := e_255_3
  linear_combination hr

theorem publicBatchWrapper86_f4747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 19) = a (.wire 17 51) * a (.virt 3236) := by
  have c16635 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16636 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16637 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_4
  simp only [← c16635, ← c16636, ← c16637] at e_255_4
  have hr := e_255_4
  linear_combination hr

theorem publicBatchWrapper86_f4748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 23) = a (.wire 17 51) * a (.virt 3237) := by
  have c16638 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16639 := (publicBatchWrapper86_copies519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16640 := (publicBatchWrapper86_copies520 a h).1
  have e_255_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_5
  simp only [← c16638, ← c16639, ← c16640] at e_255_5
  have hr := e_255_5
  linear_combination hr

theorem publicBatchWrapper86_f4749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 27) = a (.wire 17 51) * a (.virt 3238) := by
  have c16641 := (publicBatchWrapper86_copies520 a h).2.1
  have c16642 := (publicBatchWrapper86_copies520 a h).2.2.1
  have c16643 := (publicBatchWrapper86_copies520 a h).2.2.2.1
  have e_255_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_6
  simp only [← c16641, ← c16642, ← c16643] at e_255_6
  have hr := e_255_6
  linear_combination hr

theorem publicBatchWrapper86_f4750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 31) = a (.wire 17 51) * a (.virt 3239) := by
  have c16644 := (publicBatchWrapper86_copies520 a h).2.2.2.2.1
  have c16645 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.1
  have c16646 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.1
  have e_255_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_7
  simp only [← c16644, ← c16645, ← c16646] at e_255_7
  have hr := e_255_7
  linear_combination hr

theorem publicBatchWrapper86_f4751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 35) = a (.wire 17 51) * a (.virt 3241) := by
  have c16647 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.1
  have c16648 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.1
  have c16649 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.1
  have e_255_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_8
  simp only [← c16647, ← c16648, ← c16649] at e_255_8
  have hr := e_255_8
  linear_combination hr

theorem publicBatchWrapper86_f4752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 39) = a (.wire 17 51) * a (.virt 3242) := by
  have c16650 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16651 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16652 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_9
  simp only [← c16650, ← c16651, ← c16652] at e_255_9
  have hr := e_255_9
  linear_combination hr

theorem publicBatchWrapper86_f4753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 43) = a (.wire 17 51) * a (.virt 3243) := by
  have c16653 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16654 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16655 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_10
  simp only [← c16653, ← c16654, ← c16655] at e_255_10
  have hr := e_255_10
  linear_combination hr

theorem publicBatchWrapper86_f4754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 47) = a (.wire 17 51) * a (.virt 3244) := by
  have c16656 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16657 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16658 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_11
  simp only [← c16656, ← c16657, ← c16658] at e_255_11
  have hr := e_255_11
  linear_combination hr

theorem publicBatchWrapper86_f4755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 51) = a (.wire 17 51) * a (.virt 3246) := by
  have c16659 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16660 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16661 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_12
  simp only [← c16659, ← c16660, ← c16661] at e_255_12
  have hr := e_255_12
  linear_combination hr

theorem publicBatchWrapper86_f4756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 55) = a (.wire 17 51) * a (.virt 3247) := by
  have c16662 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16663 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16664 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_13
  simp only [← c16662, ← c16663, ← c16664] at e_255_13
  have hr := e_255_13
  linear_combination hr

theorem publicBatchWrapper86_f4757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 59) = a (.wire 17 51) * a (.virt 3248) := by
  have c16665 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16666 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16667 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_14
  simp only [← c16665, ← c16666, ← c16667] at e_255_14
  have hr := e_255_14
  linear_combination hr

theorem publicBatchWrapper86_f4758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 63) = a (.wire 17 51) * a (.virt 3249) := by
  have c16668 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16669 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16670 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_255_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_15
  simp only [← c16668, ← c16669, ← c16670] at e_255_15
  have hr := e_255_15
  linear_combination hr

theorem publicBatchWrapper86_f4759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 67) = a (.wire 17 51) * a (.virt 3251) := by
  have c16671 := (publicBatchWrapper86_copies520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16672 := (publicBatchWrapper86_copies521 a h).1
  have c16673 := (publicBatchWrapper86_copies521 a h).2.1
  have e_255_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_16
  simp only [← c16671, ← c16672, ← c16673] at e_255_16
  have hr := e_255_16
  linear_combination hr

theorem publicBatchWrapper86_f4760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 71) = a (.wire 17 51) * a (.virt 3252) := by
  have c16674 := (publicBatchWrapper86_copies521 a h).2.2.1
  have c16675 := (publicBatchWrapper86_copies521 a h).2.2.2.1
  have c16676 := (publicBatchWrapper86_copies521 a h).2.2.2.2.1
  have e_255_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_17
  simp only [← c16674, ← c16675, ← c16676] at e_255_17
  have hr := e_255_17
  linear_combination hr

theorem publicBatchWrapper86_f4761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 75) = a (.wire 17 51) * a (.virt 3253) := by
  have c16677 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.1
  have c16678 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.1
  have c16679 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.1
  have e_255_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_18
  simp only [← c16677, ← c16678, ← c16679] at e_255_18
  have hr := e_255_18
  linear_combination hr

theorem publicBatchWrapper86_f4762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 255 79) = a (.wire 17 51) * a (.virt 3254) := by
  have c16680 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.1
  have c16681 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.1
  have c16682 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_255_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row255 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_255_19
  simp only [← c16680, ← c16681, ← c16682] at e_255_19
  have hr := e_255_19
  linear_combination hr

theorem publicBatchWrapper86_f4763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 3) = a (.wire 17 51) * a (.virt 3256) := by
  have c16683 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16684 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16685 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_0
  simp only [← c16683, ← c16684, ← c16685] at e_256_0
  have hr := e_256_0
  linear_combination hr

theorem publicBatchWrapper86_f4764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 7) = a (.wire 17 51) * a (.virt 3257) := by
  have c16686 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16687 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16688 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_1
  simp only [← c16686, ← c16687, ← c16688] at e_256_1
  have hr := e_256_1
  linear_combination hr

theorem publicBatchWrapper86_f4765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 11) = a (.wire 17 51) * a (.virt 3258) := by
  have c16689 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16690 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16691 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_2
  simp only [← c16689, ← c16690, ← c16691] at e_256_2
  have hr := e_256_2
  linear_combination hr

theorem publicBatchWrapper86_f4766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 15) = a (.wire 17 51) * a (.virt 3259) := by
  have c16692 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16693 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16694 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_3
  simp only [← c16692, ← c16693, ← c16694] at e_256_3
  have hr := e_256_3
  linear_combination hr

theorem publicBatchWrapper86_f4767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 19) = a (.wire 17 51) * a (.virt 3261) := by
  have c16695 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16696 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16697 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_4
  simp only [← c16695, ← c16696, ← c16697] at e_256_4
  have hr := e_256_4
  linear_combination hr

theorem publicBatchWrapper86_f4768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 23) = a (.wire 17 51) * a (.virt 3262) := by
  have c16698 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16699 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16700 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_5
  simp only [← c16698, ← c16699, ← c16700] at e_256_5
  have hr := e_256_5
  linear_combination hr

theorem publicBatchWrapper86_f4769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 27) = a (.wire 17 51) * a (.virt 3263) := by
  have c16701 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16702 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16703 := (publicBatchWrapper86_copies521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_256_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_6
  simp only [← c16701, ← c16702, ← c16703] at e_256_6
  have hr := e_256_6
  linear_combination hr

theorem publicBatchWrapper86_f4770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 31) = a (.wire 17 51) * a (.virt 3264) := by
  have c16704 := (publicBatchWrapper86_copies522 a h).1
  have c16705 := (publicBatchWrapper86_copies522 a h).2.1
  have c16706 := (publicBatchWrapper86_copies522 a h).2.2.1
  have e_256_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_7
  simp only [← c16704, ← c16705, ← c16706] at e_256_7
  have hr := e_256_7
  linear_combination hr

theorem publicBatchWrapper86_f4771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 35) = a (.wire 17 51) * a (.virt 3266) := by
  have c16707 := (publicBatchWrapper86_copies522 a h).2.2.2.1
  have c16708 := (publicBatchWrapper86_copies522 a h).2.2.2.2.1
  have c16709 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.1
  have e_256_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_8
  simp only [← c16707, ← c16708, ← c16709] at e_256_8
  have hr := e_256_8
  linear_combination hr

theorem publicBatchWrapper86_f4772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 39) = a (.wire 17 51) * a (.virt 3267) := by
  have c16710 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.1
  have c16711 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.1
  have c16712 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.1
  have e_256_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_9
  simp only [← c16710, ← c16711, ← c16712] at e_256_9
  have hr := e_256_9
  linear_combination hr

theorem publicBatchWrapper86_f4773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 43) = a (.wire 17 51) * a (.virt 3268) := by
  have c16713 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.1
  have c16714 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16715 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_10
  simp only [← c16713, ← c16714, ← c16715] at e_256_10
  have hr := e_256_10
  linear_combination hr

theorem publicBatchWrapper86_f4774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 47) = a (.wire 17 51) * a (.virt 3269) := by
  have c16716 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16717 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16718 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_11
  simp only [← c16716, ← c16717, ← c16718] at e_256_11
  have hr := e_256_11
  linear_combination hr

theorem publicBatchWrapper86_f4775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 51) = a (.wire 17 51) * a (.virt 3271) := by
  have c16719 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16720 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16721 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_12
  simp only [← c16719, ← c16720, ← c16721] at e_256_12
  have hr := e_256_12
  linear_combination hr

theorem publicBatchWrapper86_f4776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 55) = a (.wire 17 51) * a (.virt 3272) := by
  have c16722 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16723 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16724 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_13
  simp only [← c16722, ← c16723, ← c16724] at e_256_13
  have hr := e_256_13
  linear_combination hr

theorem publicBatchWrapper86_f4777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 59) = a (.wire 17 51) * a (.virt 3273) := by
  have c16725 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16726 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16727 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_14
  simp only [← c16725, ← c16726, ← c16727] at e_256_14
  have hr := e_256_14
  linear_combination hr

theorem publicBatchWrapper86_f4778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 63) = a (.wire 17 51) * a (.virt 3274) := by
  have c16728 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16729 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16730 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_15
  simp only [← c16728, ← c16729, ← c16730] at e_256_15
  have hr := e_256_15
  linear_combination hr

theorem publicBatchWrapper86_f4779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 67) = a (.wire 17 51) * a (.virt 3276) := by
  have c16731 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16732 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16733 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_256_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_16
  simp only [← c16731, ← c16732, ← c16733] at e_256_16
  have hr := e_256_16
  linear_combination hr

theorem publicBatchWrapper86_f4780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 71) = a (.wire 17 51) * a (.virt 3277) := by
  have c16734 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16735 := (publicBatchWrapper86_copies522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16736 := (publicBatchWrapper86_copies523 a h).1
  have e_256_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_17
  simp only [← c16734, ← c16735, ← c16736] at e_256_17
  have hr := e_256_17
  linear_combination hr

theorem publicBatchWrapper86_f4781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 75) = a (.wire 17 51) * a (.virt 3278) := by
  have c16737 := (publicBatchWrapper86_copies523 a h).2.1
  have c16738 := (publicBatchWrapper86_copies523 a h).2.2.1
  have c16739 := (publicBatchWrapper86_copies523 a h).2.2.2.1
  have e_256_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_18
  simp only [← c16737, ← c16738, ← c16739] at e_256_18
  have hr := e_256_18
  linear_combination hr

theorem publicBatchWrapper86_f4782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 256 79) = a (.wire 17 51) * a (.virt 3279) := by
  have c16740 := (publicBatchWrapper86_copies523 a h).2.2.2.2.1
  have c16741 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.1
  have c16742 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.1
  have e_256_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row256 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_256_19
  simp only [← c16740, ← c16741, ← c16742] at e_256_19
  have hr := e_256_19
  linear_combination hr

theorem publicBatchWrapper86_f4783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 3) = a (.wire 17 51) * a (.virt 3281) := by
  have c16743 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.1
  have c16744 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.1
  have c16745 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.1
  have e_257_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_0
  simp only [← c16743, ← c16744, ← c16745] at e_257_0
  have hr := e_257_0
  linear_combination hr

theorem publicBatchWrapper86_f4784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 7) = a (.wire 17 51) * a (.virt 3282) := by
  have c16746 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16747 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16748 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_1
  simp only [← c16746, ← c16747, ← c16748] at e_257_1
  have hr := e_257_1
  linear_combination hr

theorem publicBatchWrapper86_f4785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 11) = a (.wire 17 51) * a (.virt 3283) := by
  have c16749 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16750 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16751 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_2
  simp only [← c16749, ← c16750, ← c16751] at e_257_2
  have hr := e_257_2
  linear_combination hr

theorem publicBatchWrapper86_f4786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 15) = a (.wire 17 51) * a (.virt 3284) := by
  have c16752 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16753 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16754 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_3
  simp only [← c16752, ← c16753, ← c16754] at e_257_3
  have hr := e_257_3
  linear_combination hr

theorem publicBatchWrapper86_f4787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 19) = a (.wire 17 51) * a (.virt 3286) := by
  have c16755 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16756 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16757 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_4
  simp only [← c16755, ← c16756, ← c16757] at e_257_4
  have hr := e_257_4
  linear_combination hr

theorem publicBatchWrapper86_f4788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 23) = a (.wire 17 51) * a (.virt 3287) := by
  have c16758 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16759 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16760 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_5
  simp only [← c16758, ← c16759, ← c16760] at e_257_5
  have hr := e_257_5
  linear_combination hr

theorem publicBatchWrapper86_f4789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 27) = a (.wire 17 51) * a (.virt 3288) := by
  have c16761 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16762 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16763 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_6
  simp only [← c16761, ← c16762, ← c16763] at e_257_6
  have hr := e_257_6
  linear_combination hr

theorem publicBatchWrapper86_f4790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 31) = a (.wire 17 51) * a (.virt 3289) := by
  have c16764 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16765 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16766 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_7
  simp only [← c16764, ← c16765, ← c16766] at e_257_7
  have hr := e_257_7
  linear_combination hr

theorem publicBatchWrapper86_f4791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 35) = a (.wire 17 51) * a (.virt 3291) := by
  have c16767 := (publicBatchWrapper86_copies523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16768 := (publicBatchWrapper86_copies524 a h).1
  have c16769 := (publicBatchWrapper86_copies524 a h).2.1
  have e_257_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_8
  simp only [← c16767, ← c16768, ← c16769] at e_257_8
  have hr := e_257_8
  linear_combination hr

theorem publicBatchWrapper86_f4792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 39) = a (.wire 17 51) * a (.virt 3292) := by
  have c16770 := (publicBatchWrapper86_copies524 a h).2.2.1
  have c16771 := (publicBatchWrapper86_copies524 a h).2.2.2.1
  have c16772 := (publicBatchWrapper86_copies524 a h).2.2.2.2.1
  have e_257_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_9
  simp only [← c16770, ← c16771, ← c16772] at e_257_9
  have hr := e_257_9
  linear_combination hr

theorem publicBatchWrapper86_f4793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 43) = a (.wire 17 51) * a (.virt 3293) := by
  have c16773 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.1
  have c16774 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.1
  have c16775 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.1
  have e_257_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_10
  simp only [← c16773, ← c16774, ← c16775] at e_257_10
  have hr := e_257_10
  linear_combination hr

theorem publicBatchWrapper86_f4794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 47) = a (.wire 17 51) * a (.virt 3294) := by
  have c16776 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.1
  have c16777 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.1
  have c16778 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_257_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_11
  simp only [← c16776, ← c16777, ← c16778] at e_257_11
  have hr := e_257_11
  linear_combination hr

theorem publicBatchWrapper86_f4795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 51) = a (.wire 17 51) * a (.virt 3296) := by
  have c16779 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16780 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16781 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_12
  simp only [← c16779, ← c16780, ← c16781] at e_257_12
  have hr := e_257_12
  linear_combination hr

theorem publicBatchWrapper86_f4796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 55) = a (.wire 17 51) * a (.virt 3297) := by
  have c16782 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16783 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16784 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_13
  simp only [← c16782, ← c16783, ← c16784] at e_257_13
  have hr := e_257_13
  linear_combination hr

theorem publicBatchWrapper86_f4797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 59) = a (.wire 17 51) * a (.virt 3298) := by
  have c16785 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16786 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16787 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_14
  simp only [← c16785, ← c16786, ← c16787] at e_257_14
  have hr := e_257_14
  linear_combination hr

theorem publicBatchWrapper86_f4798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 63) = a (.wire 17 51) * a (.virt 3299) := by
  have c16788 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16789 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16790 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_15
  simp only [← c16788, ← c16789, ← c16790] at e_257_15
  have hr := e_257_15
  linear_combination hr

theorem publicBatchWrapper86_f4799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 67) = a (.wire 17 51) * a (.virt 3301) := by
  have c16791 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16792 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16793 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_16
  simp only [← c16791, ← c16792, ← c16793] at e_257_16
  have hr := e_257_16
  linear_combination hr

theorem publicBatchWrapper86_f4800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 71) = a (.wire 17 51) * a (.virt 3302) := by
  have c16794 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16795 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16796 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_257_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_17
  simp only [← c16794, ← c16795, ← c16796] at e_257_17
  have hr := e_257_17
  linear_combination hr

theorem publicBatchWrapper86_f4801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 75) = a (.wire 17 51) * a (.virt 3303) := by
  have c16797 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16798 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16799 := (publicBatchWrapper86_copies524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_257_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_18
  simp only [← c16797, ← c16798, ← c16799] at e_257_18
  have hr := e_257_18
  linear_combination hr

theorem publicBatchWrapper86_f4802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 257 79) = a (.wire 17 51) * a (.virt 3304) := by
  have c16800 := (publicBatchWrapper86_copies525 a h).1
  have c16801 := (publicBatchWrapper86_copies525 a h).2.1
  have c16802 := (publicBatchWrapper86_copies525 a h).2.2.1
  have e_257_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row257 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_257_19
  simp only [← c16800, ← c16801, ← c16802] at e_257_19
  have hr := e_257_19
  linear_combination hr

theorem publicBatchWrapper86_f4803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 3) = a (.wire 17 51) * a (.virt 3306) := by
  have c16803 := (publicBatchWrapper86_copies525 a h).2.2.2.1
  have c16804 := (publicBatchWrapper86_copies525 a h).2.2.2.2.1
  have c16805 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.1
  have e_258_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_0
  simp only [← c16803, ← c16804, ← c16805] at e_258_0
  have hr := e_258_0
  linear_combination hr

theorem publicBatchWrapper86_f4804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 7) = a (.wire 17 51) * a (.virt 3307) := by
  have c16806 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.1
  have c16807 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.1
  have c16808 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.1
  have e_258_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_1
  simp only [← c16806, ← c16807, ← c16808] at e_258_1
  have hr := e_258_1
  linear_combination hr

theorem publicBatchWrapper86_f4805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 11) = a (.wire 17 51) * a (.virt 3308) := by
  have c16809 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.1
  have c16810 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16811 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_2
  simp only [← c16809, ← c16810, ← c16811] at e_258_2
  have hr := e_258_2
  linear_combination hr

theorem publicBatchWrapper86_f4806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 15) = a (.wire 17 51) * a (.virt 3309) := by
  have c16812 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16813 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16814 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_3
  simp only [← c16812, ← c16813, ← c16814] at e_258_3
  have hr := e_258_3
  linear_combination hr

theorem publicBatchWrapper86_f4807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 19) = a (.wire 17 51) * a (.virt 3311) := by
  have c16815 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16816 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16817 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_4
  simp only [← c16815, ← c16816, ← c16817] at e_258_4
  have hr := e_258_4
  linear_combination hr

theorem publicBatchWrapper86_f4808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 23) = a (.wire 17 51) * a (.virt 3312) := by
  have c16818 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16819 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16820 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_5
  simp only [← c16818, ← c16819, ← c16820] at e_258_5
  have hr := e_258_5
  linear_combination hr

theorem publicBatchWrapper86_f4809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 27) = a (.wire 17 51) * a (.virt 3313) := by
  have c16821 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16822 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16823 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_6
  simp only [← c16821, ← c16822, ← c16823] at e_258_6
  have hr := e_258_6
  linear_combination hr

theorem publicBatchWrapper86_f4810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 31) = a (.wire 17 51) * a (.virt 3314) := by
  have c16824 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16825 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16826 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_7
  simp only [← c16824, ← c16825, ← c16826] at e_258_7
  have hr := e_258_7
  linear_combination hr

theorem publicBatchWrapper86_f4811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 35) = a (.wire 17 51) * a (.virt 3316) := by
  have c16827 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16828 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16829 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_8
  simp only [← c16827, ← c16828, ← c16829] at e_258_8
  have hr := e_258_8
  linear_combination hr

theorem publicBatchWrapper86_f4812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 39) = a (.wire 17 51) * a (.virt 3317) := by
  have c16830 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16831 := (publicBatchWrapper86_copies525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16832 := (publicBatchWrapper86_copies526 a h).1
  have e_258_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_9
  simp only [← c16830, ← c16831, ← c16832] at e_258_9
  have hr := e_258_9
  linear_combination hr

theorem publicBatchWrapper86_f4813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 43) = a (.wire 17 51) * a (.virt 3318) := by
  have c16833 := (publicBatchWrapper86_copies526 a h).2.1
  have c16834 := (publicBatchWrapper86_copies526 a h).2.2.1
  have c16835 := (publicBatchWrapper86_copies526 a h).2.2.2.1
  have e_258_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_10
  simp only [← c16833, ← c16834, ← c16835] at e_258_10
  have hr := e_258_10
  linear_combination hr

theorem publicBatchWrapper86_f4814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 47) = a (.wire 17 51) * a (.virt 3319) := by
  have c16836 := (publicBatchWrapper86_copies526 a h).2.2.2.2.1
  have c16837 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.1
  have c16838 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.1
  have e_258_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_11
  simp only [← c16836, ← c16837, ← c16838] at e_258_11
  have hr := e_258_11
  linear_combination hr

theorem publicBatchWrapper86_f4815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 51) = a (.wire 17 51) * a (.virt 3321) := by
  have c16839 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.1
  have c16840 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.1
  have c16841 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.1
  have e_258_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_12
  simp only [← c16839, ← c16840, ← c16841] at e_258_12
  have hr := e_258_12
  linear_combination hr

theorem publicBatchWrapper86_f4816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 55) = a (.wire 17 51) * a (.virt 3322) := by
  have c16842 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16843 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16844 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_13
  simp only [← c16842, ← c16843, ← c16844] at e_258_13
  have hr := e_258_13
  linear_combination hr

theorem publicBatchWrapper86_f4817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 59) = a (.wire 17 51) * a (.virt 3323) := by
  have c16845 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16846 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16847 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_14
  simp only [← c16845, ← c16846, ← c16847] at e_258_14
  have hr := e_258_14
  linear_combination hr

theorem publicBatchWrapper86_f4818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 63) = a (.wire 17 51) * a (.virt 3324) := by
  have c16848 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16849 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16850 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_15
  simp only [← c16848, ← c16849, ← c16850] at e_258_15
  have hr := e_258_15
  linear_combination hr

theorem publicBatchWrapper86_f4819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 67) = a (.wire 17 51) * a (.virt 3326) := by
  have c16851 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16852 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16853 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_16
  simp only [← c16851, ← c16852, ← c16853] at e_258_16
  have hr := e_258_16
  linear_combination hr

theorem publicBatchWrapper86_f4820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 71) = a (.wire 17 51) * a (.virt 3327) := by
  have c16854 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16855 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16856 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_17
  simp only [← c16854, ← c16855, ← c16856] at e_258_17
  have hr := e_258_17
  linear_combination hr

theorem publicBatchWrapper86_f4821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 75) = a (.wire 17 51) * a (.virt 3328) := by
  have c16857 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16858 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16859 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_18
  simp only [← c16857, ← c16858, ← c16859] at e_258_18
  have hr := e_258_18
  linear_combination hr

theorem publicBatchWrapper86_f4822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 258 79) = a (.wire 17 51) * a (.virt 3329) := by
  have c16860 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16861 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16862 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_258_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row258 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_258_19
  simp only [← c16860, ← c16861, ← c16862] at e_258_19
  have hr := e_258_19
  linear_combination hr

theorem publicBatchWrapper86_f4823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 3) = a (.wire 17 51) * a (.virt 3331) := by
  have c16863 := (publicBatchWrapper86_copies526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16864 := (publicBatchWrapper86_copies527 a h).1
  have c16865 := (publicBatchWrapper86_copies527 a h).2.1
  have e_259_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_0
  simp only [← c16863, ← c16864, ← c16865] at e_259_0
  have hr := e_259_0
  linear_combination hr

theorem publicBatchWrapper86_f4824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 7) = a (.wire 17 51) * a (.virt 3332) := by
  have c16866 := (publicBatchWrapper86_copies527 a h).2.2.1
  have c16867 := (publicBatchWrapper86_copies527 a h).2.2.2.1
  have c16868 := (publicBatchWrapper86_copies527 a h).2.2.2.2.1
  have e_259_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_1
  simp only [← c16866, ← c16867, ← c16868] at e_259_1
  have hr := e_259_1
  linear_combination hr

theorem publicBatchWrapper86_f4825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 11) = a (.wire 17 51) * a (.virt 3333) := by
  have c16869 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.1
  have c16870 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.1
  have c16871 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.1
  have e_259_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_2
  simp only [← c16869, ← c16870, ← c16871] at e_259_2
  have hr := e_259_2
  linear_combination hr

theorem publicBatchWrapper86_f4826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 15) = a (.wire 17 51) * a (.virt 3334) := by
  have c16872 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.1
  have c16873 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.1
  have c16874 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_259_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_3
  simp only [← c16872, ← c16873, ← c16874] at e_259_3
  have hr := e_259_3
  linear_combination hr

theorem publicBatchWrapper86_f4827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 19) = a (.wire 17 51) * a (.virt 3336) := by
  have c16875 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16876 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16877 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_4
  simp only [← c16875, ← c16876, ← c16877] at e_259_4
  have hr := e_259_4
  linear_combination hr

theorem publicBatchWrapper86_f4828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 23) = a (.wire 17 51) * a (.virt 3337) := by
  have c16878 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16879 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16880 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_5
  simp only [← c16878, ← c16879, ← c16880] at e_259_5
  have hr := e_259_5
  linear_combination hr

theorem publicBatchWrapper86_f4829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 27) = a (.wire 17 51) * a (.virt 3338) := by
  have c16881 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16882 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16883 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_6
  simp only [← c16881, ← c16882, ← c16883] at e_259_6
  have hr := e_259_6
  linear_combination hr

theorem publicBatchWrapper86_f4830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 31) = a (.wire 17 51) * a (.virt 3339) := by
  have c16884 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16885 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16886 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_7
  simp only [← c16884, ← c16885, ← c16886] at e_259_7
  have hr := e_259_7
  linear_combination hr

theorem publicBatchWrapper86_f4831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 35) = a (.wire 17 51) * a (.virt 3341) := by
  have c16887 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16888 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16889 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_8
  simp only [← c16887, ← c16888, ← c16889] at e_259_8
  have hr := e_259_8
  linear_combination hr

theorem publicBatchWrapper86_f4832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 39) = a (.wire 17 51) * a (.virt 3342) := by
  have c16890 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16891 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16892 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_9
  simp only [← c16890, ← c16891, ← c16892] at e_259_9
  have hr := e_259_9
  linear_combination hr

theorem publicBatchWrapper86_f4833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 43) = a (.wire 17 51) * a (.virt 3343) := by
  have c16893 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16894 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16895 := (publicBatchWrapper86_copies527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_259_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_10
  simp only [← c16893, ← c16894, ← c16895] at e_259_10
  have hr := e_259_10
  linear_combination hr

theorem publicBatchWrapper86_f4834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 47) = a (.wire 17 51) * a (.virt 3344) := by
  have c16896 := (publicBatchWrapper86_copies528 a h).1
  have c16897 := (publicBatchWrapper86_copies528 a h).2.1
  have c16898 := (publicBatchWrapper86_copies528 a h).2.2.1
  have e_259_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_11
  simp only [← c16896, ← c16897, ← c16898] at e_259_11
  have hr := e_259_11
  linear_combination hr

theorem publicBatchWrapper86_f4835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 51) = a (.wire 17 51) * a (.virt 3346) := by
  have c16899 := (publicBatchWrapper86_copies528 a h).2.2.2.1
  have c16900 := (publicBatchWrapper86_copies528 a h).2.2.2.2.1
  have c16901 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.1
  have e_259_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_12
  simp only [← c16899, ← c16900, ← c16901] at e_259_12
  have hr := e_259_12
  linear_combination hr

theorem publicBatchWrapper86_f4836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 55) = a (.wire 17 51) * a (.virt 3347) := by
  have c16902 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.1
  have c16903 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.1
  have c16904 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.1
  have e_259_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_13
  simp only [← c16902, ← c16903, ← c16904] at e_259_13
  have hr := e_259_13
  linear_combination hr

theorem publicBatchWrapper86_f4837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 59) = a (.wire 17 51) * a (.virt 3348) := by
  have c16905 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.1
  have c16906 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16907 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_14
  simp only [← c16905, ← c16906, ← c16907] at e_259_14
  have hr := e_259_14
  linear_combination hr

theorem publicBatchWrapper86_f4838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 63) = a (.wire 17 51) * a (.virt 3349) := by
  have c16908 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16909 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16910 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_15
  simp only [← c16908, ← c16909, ← c16910] at e_259_15
  have hr := e_259_15
  linear_combination hr

theorem publicBatchWrapper86_f4839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 67) = a (.wire 17 51) * a (.virt 3351) := by
  have c16911 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16912 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16913 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_16
  simp only [← c16911, ← c16912, ← c16913] at e_259_16
  have hr := e_259_16
  linear_combination hr

theorem publicBatchWrapper86_f4840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 71) = a (.wire 17 51) * a (.virt 3352) := by
  have c16914 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16915 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16916 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_17
  simp only [← c16914, ← c16915, ← c16916] at e_259_17
  have hr := e_259_17
  linear_combination hr

theorem publicBatchWrapper86_f4841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 75) = a (.wire 17 51) * a (.virt 3353) := by
  have c16917 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16918 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16919 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_18
  simp only [← c16917, ← c16918, ← c16919] at e_259_18
  have hr := e_259_18
  linear_combination hr

theorem publicBatchWrapper86_f4842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 259 79) = a (.wire 17 51) * a (.virt 3354) := by
  have c16920 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16921 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16922 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_259_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row259 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_259_19
  simp only [← c16920, ← c16921, ← c16922] at e_259_19
  have hr := e_259_19
  linear_combination hr

theorem publicBatchWrapper86_f4843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 3) = a (.wire 17 51) * a (.virt 3356) := by
  have c16923 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16924 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16925 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_0
  simp only [← c16923, ← c16924, ← c16925] at e_260_0
  have hr := e_260_0
  linear_combination hr

theorem publicBatchWrapper86_f4844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 7) = a (.wire 17 51) * a (.virt 3357) := by
  have c16926 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16927 := (publicBatchWrapper86_copies528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16928 := (publicBatchWrapper86_copies529 a h).1
  have e_260_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_1
  simp only [← c16926, ← c16927, ← c16928] at e_260_1
  have hr := e_260_1
  linear_combination hr

theorem publicBatchWrapper86_f4845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 11) = a (.wire 17 51) * a (.virt 3358) := by
  have c16929 := (publicBatchWrapper86_copies529 a h).2.1
  have c16930 := (publicBatchWrapper86_copies529 a h).2.2.1
  have c16931 := (publicBatchWrapper86_copies529 a h).2.2.2.1
  have e_260_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_2
  simp only [← c16929, ← c16930, ← c16931] at e_260_2
  have hr := e_260_2
  linear_combination hr

theorem publicBatchWrapper86_f4846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 15) = a (.wire 17 51) * a (.virt 3359) := by
  have c16932 := (publicBatchWrapper86_copies529 a h).2.2.2.2.1
  have c16933 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.1
  have c16934 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.1
  have e_260_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_3
  simp only [← c16932, ← c16933, ← c16934] at e_260_3
  have hr := e_260_3
  linear_combination hr

theorem publicBatchWrapper86_f4847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 19) = a (.wire 17 51) * a (.virt 3361) := by
  have c16935 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.1
  have c16936 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.1
  have c16937 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.1
  have e_260_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_4
  simp only [← c16935, ← c16936, ← c16937] at e_260_4
  have hr := e_260_4
  linear_combination hr

theorem publicBatchWrapper86_f4848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 23) = a (.wire 17 51) * a (.virt 3362) := by
  have c16938 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.1
  have c16939 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16940 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_5
  simp only [← c16938, ← c16939, ← c16940] at e_260_5
  have hr := e_260_5
  linear_combination hr

theorem publicBatchWrapper86_f4849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 27) = a (.wire 17 51) * a (.virt 3363) := by
  have c16941 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16942 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16943 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_6
  simp only [← c16941, ← c16942, ← c16943] at e_260_6
  have hr := e_260_6
  linear_combination hr

theorem publicBatchWrapper86_f4850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 31) = a (.wire 17 51) * a (.virt 3364) := by
  have c16944 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16945 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16946 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_7
  simp only [← c16944, ← c16945, ← c16946] at e_260_7
  have hr := e_260_7
  linear_combination hr

theorem publicBatchWrapper86_f4851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 35) = a (.wire 17 51) * a (.virt 3366) := by
  have c16947 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16948 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16949 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_8
  simp only [← c16947, ← c16948, ← c16949] at e_260_8
  have hr := e_260_8
  linear_combination hr

theorem publicBatchWrapper86_f4852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 39) = a (.wire 17 51) * a (.virt 3367) := by
  have c16950 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16951 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16952 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_9
  simp only [← c16950, ← c16951, ← c16952] at e_260_9
  have hr := e_260_9
  linear_combination hr

theorem publicBatchWrapper86_f4853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 43) = a (.wire 17 51) * a (.virt 3368) := by
  have c16953 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16954 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16955 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_10
  simp only [← c16953, ← c16954, ← c16955] at e_260_10
  have hr := e_260_10
  linear_combination hr

theorem publicBatchWrapper86_f4854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 47) = a (.wire 17 51) * a (.virt 3369) := by
  have c16956 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16957 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16958 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_11
  simp only [← c16956, ← c16957, ← c16958] at e_260_11
  have hr := e_260_11
  linear_combination hr

theorem publicBatchWrapper86_f4855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 51) = a (.wire 19 7) * a (.virt 3411) := by
  have c16959 := (publicBatchWrapper86_copies529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c16960 := (publicBatchWrapper86_copies530 a h).1
  have c16961 := (publicBatchWrapper86_copies530 a h).2.1
  have e_260_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_12
  simp only [← c16959, ← c16960, ← c16961] at e_260_12
  have hr := e_260_12
  linear_combination hr

theorem publicBatchWrapper86_f4856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 55) = a (.wire 19 7) * a (.virt 3412) := by
  have c16962 := (publicBatchWrapper86_copies530 a h).2.2.1
  have c16963 := (publicBatchWrapper86_copies530 a h).2.2.2.1
  have c16964 := (publicBatchWrapper86_copies530 a h).2.2.2.2.1
  have e_260_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_13
  simp only [← c16962, ← c16963, ← c16964] at e_260_13
  have hr := e_260_13
  linear_combination hr

theorem publicBatchWrapper86_f4857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 59) = a (.wire 19 7) * a (.virt 3413) := by
  have c16965 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.1
  have c16966 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.1
  have c16967 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.1
  have e_260_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_14
  simp only [← c16965, ← c16966, ← c16967] at e_260_14
  have hr := e_260_14
  linear_combination hr

theorem publicBatchWrapper86_f4858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 63) = a (.wire 19 7) * a (.virt 3414) := by
  have c16968 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.1
  have c16969 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.1
  have c16970 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_260_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_15
  simp only [← c16968, ← c16969, ← c16970] at e_260_15
  have hr := e_260_15
  linear_combination hr

theorem publicBatchWrapper86_f4859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 67) = a (.wire 19 7) * a (.virt 3416) := by
  have c16971 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c16972 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16973 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_16
  simp only [← c16971, ← c16972, ← c16973] at e_260_16
  have hr := e_260_16
  linear_combination hr

theorem publicBatchWrapper86_f4860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 71) = a (.wire 19 7) * a (.virt 3417) := by
  have c16974 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16975 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16976 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_17
  simp only [← c16974, ← c16975, ← c16976] at e_260_17
  have hr := e_260_17
  linear_combination hr

theorem publicBatchWrapper86_f4861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 75) = a (.wire 19 7) * a (.virt 3418) := by
  have c16977 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16978 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16979 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_18
  simp only [← c16977, ← c16978, ← c16979] at e_260_18
  have hr := e_260_18
  linear_combination hr

theorem publicBatchWrapper86_f4862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 260 79) = a (.wire 19 7) * a (.virt 3419) := by
  have c16980 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16981 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16982 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_260_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row260 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_260_19
  simp only [← c16980, ← c16981, ← c16982] at e_260_19
  have hr := e_260_19
  linear_combination hr

theorem publicBatchWrapper86_f4863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 3) = a (.wire 19 7) * a (.virt 3421) := by
  have c16983 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16984 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16985 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_0
  simp only [← c16983, ← c16984, ← c16985] at e_261_0
  have hr := e_261_0
  linear_combination hr

theorem publicBatchWrapper86_f4864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 7) = a (.wire 19 7) * a (.virt 3422) := by
  have c16986 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16987 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16988 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_1
  simp only [← c16986, ← c16987, ← c16988] at e_261_1
  have hr := e_261_1
  linear_combination hr

theorem publicBatchWrapper86_f4865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 11) = a (.wire 19 7) * a (.virt 3423) := by
  have c16989 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16990 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c16991 := (publicBatchWrapper86_copies530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_261_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_2
  simp only [← c16989, ← c16990, ← c16991] at e_261_2
  have hr := e_261_2
  linear_combination hr

theorem publicBatchWrapper86_f4866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 15) = a (.wire 19 7) * a (.virt 3424) := by
  have c16992 := (publicBatchWrapper86_copies531 a h).1
  have c16993 := (publicBatchWrapper86_copies531 a h).2.1
  have c16994 := (publicBatchWrapper86_copies531 a h).2.2.1
  have e_261_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_3
  simp only [← c16992, ← c16993, ← c16994] at e_261_3
  have hr := e_261_3
  linear_combination hr

theorem publicBatchWrapper86_f4867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 19) = a (.wire 19 7) * a (.virt 3426) := by
  have c16995 := (publicBatchWrapper86_copies531 a h).2.2.2.1
  have c16996 := (publicBatchWrapper86_copies531 a h).2.2.2.2.1
  have c16997 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.1
  have e_261_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_4
  simp only [← c16995, ← c16996, ← c16997] at e_261_4
  have hr := e_261_4
  linear_combination hr

theorem publicBatchWrapper86_f4868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 23) = a (.wire 19 7) * a (.virt 3427) := by
  have c16998 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.1
  have c16999 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.1
  have c17000 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.1
  have e_261_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_5
  simp only [← c16998, ← c16999, ← c17000] at e_261_5
  have hr := e_261_5
  linear_combination hr

theorem publicBatchWrapper86_f4869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 27) = a (.wire 19 7) * a (.virt 3428) := by
  have c17001 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.1
  have c17002 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17003 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_6
  simp only [← c17001, ← c17002, ← c17003] at e_261_6
  have hr := e_261_6
  linear_combination hr

theorem publicBatchWrapper86_f4870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 31) = a (.wire 19 7) * a (.virt 3429) := by
  have c17004 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17005 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17006 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_7
  simp only [← c17004, ← c17005, ← c17006] at e_261_7
  have hr := e_261_7
  linear_combination hr

theorem publicBatchWrapper86_f4871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 35) = a (.wire 19 7) * a (.virt 3431) := by
  have c17007 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17008 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17009 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_8
  simp only [← c17007, ← c17008, ← c17009] at e_261_8
  have hr := e_261_8
  linear_combination hr

theorem publicBatchWrapper86_f4872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 39) = a (.wire 19 7) * a (.virt 3432) := by
  have c17010 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17011 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17012 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_9
  simp only [← c17010, ← c17011, ← c17012] at e_261_9
  have hr := e_261_9
  linear_combination hr

theorem publicBatchWrapper86_f4873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 43) = a (.wire 19 7) * a (.virt 3433) := by
  have c17013 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17014 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17015 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_10
  simp only [← c17013, ← c17014, ← c17015] at e_261_10
  have hr := e_261_10
  linear_combination hr

theorem publicBatchWrapper86_f4874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 47) = a (.wire 19 7) * a (.virt 3434) := by
  have c17016 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17017 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17018 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_11
  simp only [← c17016, ← c17017, ← c17018] at e_261_11
  have hr := e_261_11
  linear_combination hr

theorem publicBatchWrapper86_f4875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 51) = a (.wire 19 7) * a (.virt 3436) := by
  have c17019 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17020 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17021 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_12
  simp only [← c17019, ← c17020, ← c17021] at e_261_12
  have hr := e_261_12
  linear_combination hr

theorem publicBatchWrapper86_f4876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 55) = a (.wire 19 7) * a (.virt 3437) := by
  have c17022 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17023 := (publicBatchWrapper86_copies531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17024 := (publicBatchWrapper86_copies532 a h).1
  have e_261_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_13
  simp only [← c17022, ← c17023, ← c17024] at e_261_13
  have hr := e_261_13
  linear_combination hr

theorem publicBatchWrapper86_f4877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 59) = a (.wire 19 7) * a (.virt 3438) := by
  have c17025 := (publicBatchWrapper86_copies532 a h).2.1
  have c17026 := (publicBatchWrapper86_copies532 a h).2.2.1
  have c17027 := (publicBatchWrapper86_copies532 a h).2.2.2.1
  have e_261_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_14
  simp only [← c17025, ← c17026, ← c17027] at e_261_14
  have hr := e_261_14
  linear_combination hr

theorem publicBatchWrapper86_f4878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 63) = a (.wire 19 7) * a (.virt 3439) := by
  have c17028 := (publicBatchWrapper86_copies532 a h).2.2.2.2.1
  have c17029 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.1
  have c17030 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.1
  have e_261_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_15
  simp only [← c17028, ← c17029, ← c17030] at e_261_15
  have hr := e_261_15
  linear_combination hr

theorem publicBatchWrapper86_f4879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 67) = a (.wire 19 7) * a (.virt 3441) := by
  have c17031 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.1
  have c17032 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.1
  have c17033 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.1
  have e_261_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_16
  simp only [← c17031, ← c17032, ← c17033] at e_261_16
  have hr := e_261_16
  linear_combination hr

theorem publicBatchWrapper86_f4880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 71) = a (.wire 19 7) * a (.virt 3442) := by
  have c17034 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17035 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17036 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_17
  simp only [← c17034, ← c17035, ← c17036] at e_261_17
  have hr := e_261_17
  linear_combination hr

theorem publicBatchWrapper86_f4881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 75) = a (.wire 19 7) * a (.virt 3443) := by
  have c17037 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17038 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17039 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_18
  simp only [← c17037, ← c17038, ← c17039] at e_261_18
  have hr := e_261_18
  linear_combination hr

theorem publicBatchWrapper86_f4882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 261 79) = a (.wire 19 7) * a (.virt 3444) := by
  have c17040 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17041 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17042 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_261_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row261 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_261_19
  simp only [← c17040, ← c17041, ← c17042] at e_261_19
  have hr := e_261_19
  linear_combination hr

theorem publicBatchWrapper86_f4883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 3) = a (.wire 19 7) * a (.virt 3446) := by
  have c17043 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17044 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17045 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_0
  simp only [← c17043, ← c17044, ← c17045] at e_262_0
  have hr := e_262_0
  linear_combination hr

theorem publicBatchWrapper86_f4884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 7) = a (.wire 19 7) * a (.virt 3447) := by
  have c17046 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17047 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17048 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_1
  simp only [← c17046, ← c17047, ← c17048] at e_262_1
  have hr := e_262_1
  linear_combination hr

theorem publicBatchWrapper86_f4885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 11) = a (.wire 19 7) * a (.virt 3448) := by
  have c17049 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17050 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17051 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_2
  simp only [← c17049, ← c17050, ← c17051] at e_262_2
  have hr := e_262_2
  linear_combination hr

theorem publicBatchWrapper86_f4886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 15) = a (.wire 19 7) * a (.virt 3449) := by
  have c17052 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17053 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17054 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_3
  simp only [← c17052, ← c17053, ← c17054] at e_262_3
  have hr := e_262_3
  linear_combination hr

theorem publicBatchWrapper86_f4887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 19) = a (.wire 19 7) * a (.virt 3451) := by
  have c17055 := (publicBatchWrapper86_copies532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17056 := (publicBatchWrapper86_copies533 a h).1
  have c17057 := (publicBatchWrapper86_copies533 a h).2.1
  have e_262_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_4
  simp only [← c17055, ← c17056, ← c17057] at e_262_4
  have hr := e_262_4
  linear_combination hr

theorem publicBatchWrapper86_f4888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 23) = a (.wire 19 7) * a (.virt 3452) := by
  have c17058 := (publicBatchWrapper86_copies533 a h).2.2.1
  have c17059 := (publicBatchWrapper86_copies533 a h).2.2.2.1
  have c17060 := (publicBatchWrapper86_copies533 a h).2.2.2.2.1
  have e_262_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_5
  simp only [← c17058, ← c17059, ← c17060] at e_262_5
  have hr := e_262_5
  linear_combination hr

theorem publicBatchWrapper86_f4889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 27) = a (.wire 19 7) * a (.virt 3453) := by
  have c17061 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.1
  have c17062 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.1
  have c17063 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.1
  have e_262_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_6
  simp only [← c17061, ← c17062, ← c17063] at e_262_6
  have hr := e_262_6
  linear_combination hr

theorem publicBatchWrapper86_f4890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 31) = a (.wire 19 7) * a (.virt 3454) := by
  have c17064 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.1
  have c17065 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.1
  have c17066 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_262_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_7
  simp only [← c17064, ← c17065, ← c17066] at e_262_7
  have hr := e_262_7
  linear_combination hr

theorem publicBatchWrapper86_f4891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 35) = a (.wire 19 7) * a (.virt 3456) := by
  have c17067 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17068 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17069 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_8
  simp only [← c17067, ← c17068, ← c17069] at e_262_8
  have hr := e_262_8
  linear_combination hr

theorem publicBatchWrapper86_f4892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 39) = a (.wire 19 7) * a (.virt 3457) := by
  have c17070 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17071 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17072 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_9
  simp only [← c17070, ← c17071, ← c17072] at e_262_9
  have hr := e_262_9
  linear_combination hr

theorem publicBatchWrapper86_f4893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 43) = a (.wire 19 7) * a (.virt 3458) := by
  have c17073 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17074 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17075 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_10
  simp only [← c17073, ← c17074, ← c17075] at e_262_10
  have hr := e_262_10
  linear_combination hr

theorem publicBatchWrapper86_f4894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 47) = a (.wire 19 7) * a (.virt 3459) := by
  have c17076 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17077 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17078 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_11
  simp only [← c17076, ← c17077, ← c17078] at e_262_11
  have hr := e_262_11
  linear_combination hr

theorem publicBatchWrapper86_f4895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 51) = a (.wire 19 7) * a (.virt 3461) := by
  have c17079 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17080 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17081 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_12
  simp only [← c17079, ← c17080, ← c17081] at e_262_12
  have hr := e_262_12
  linear_combination hr

theorem publicBatchWrapper86_f4896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 55) = a (.wire 19 7) * a (.virt 3462) := by
  have c17082 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17083 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17084 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_13
  simp only [← c17082, ← c17083, ← c17084] at e_262_13
  have hr := e_262_13
  linear_combination hr

theorem publicBatchWrapper86_f4897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 59) = a (.wire 19 7) * a (.virt 3463) := by
  have c17085 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17086 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17087 := (publicBatchWrapper86_copies533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_262_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_14
  simp only [← c17085, ← c17086, ← c17087] at e_262_14
  have hr := e_262_14
  linear_combination hr

theorem publicBatchWrapper86_f4898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 63) = a (.wire 19 7) * a (.virt 3464) := by
  have c17088 := (publicBatchWrapper86_copies534 a h).1
  have c17089 := (publicBatchWrapper86_copies534 a h).2.1
  have c17090 := (publicBatchWrapper86_copies534 a h).2.2.1
  have e_262_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_15
  simp only [← c17088, ← c17089, ← c17090] at e_262_15
  have hr := e_262_15
  linear_combination hr

theorem publicBatchWrapper86_f4899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 67) = a (.wire 19 7) * a (.virt 3466) := by
  have c17091 := (publicBatchWrapper86_copies534 a h).2.2.2.1
  have c17092 := (publicBatchWrapper86_copies534 a h).2.2.2.2.1
  have c17093 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.1
  have e_262_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_16
  simp only [← c17091, ← c17092, ← c17093] at e_262_16
  have hr := e_262_16
  linear_combination hr

theorem publicBatchWrapper86_f4900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 71) = a (.wire 19 7) * a (.virt 3467) := by
  have c17094 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.1
  have c17095 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.1
  have c17096 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.1
  have e_262_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_17
  simp only [← c17094, ← c17095, ← c17096] at e_262_17
  have hr := e_262_17
  linear_combination hr

theorem publicBatchWrapper86_f4901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 75) = a (.wire 19 7) * a (.virt 3468) := by
  have c17097 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.1
  have c17098 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17099 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_18
  simp only [← c17097, ← c17098, ← c17099] at e_262_18
  have hr := e_262_18
  linear_combination hr

theorem publicBatchWrapper86_f4902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 262 79) = a (.wire 19 7) * a (.virt 3469) := by
  have c17100 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17101 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17102 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_262_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row262 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_262_19
  simp only [← c17100, ← c17101, ← c17102] at e_262_19
  have hr := e_262_19
  linear_combination hr

theorem publicBatchWrapper86_f4903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 3) = a (.wire 19 7) * a (.virt 3471) := by
  have c17103 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17104 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17105 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_0
  simp only [← c17103, ← c17104, ← c17105] at e_263_0
  have hr := e_263_0
  linear_combination hr

theorem publicBatchWrapper86_f4904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 7) = a (.wire 19 7) * a (.virt 3472) := by
  have c17106 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17107 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17108 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_1
  simp only [← c17106, ← c17107, ← c17108] at e_263_1
  have hr := e_263_1
  linear_combination hr

theorem publicBatchWrapper86_f4905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 11) = a (.wire 19 7) * a (.virt 3473) := by
  have c17109 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17110 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17111 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_2
  simp only [← c17109, ← c17110, ← c17111] at e_263_2
  have hr := e_263_2
  linear_combination hr

theorem publicBatchWrapper86_f4906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 15) = a (.wire 19 7) * a (.virt 3474) := by
  have c17112 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17113 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17114 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_3
  simp only [← c17112, ← c17113, ← c17114] at e_263_3
  have hr := e_263_3
  linear_combination hr

theorem publicBatchWrapper86_f4907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 19) = a (.wire 19 7) * a (.virt 3476) := by
  have c17115 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17116 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17117 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_4
  simp only [← c17115, ← c17116, ← c17117] at e_263_4
  have hr := e_263_4
  linear_combination hr

theorem publicBatchWrapper86_f4908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 23) = a (.wire 19 7) * a (.virt 3477) := by
  have c17118 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17119 := (publicBatchWrapper86_copies534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17120 := (publicBatchWrapper86_copies535 a h).1
  have e_263_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_5
  simp only [← c17118, ← c17119, ← c17120] at e_263_5
  have hr := e_263_5
  linear_combination hr

theorem publicBatchWrapper86_f4909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 27) = a (.wire 19 7) * a (.virt 3478) := by
  have c17121 := (publicBatchWrapper86_copies535 a h).2.1
  have c17122 := (publicBatchWrapper86_copies535 a h).2.2.1
  have c17123 := (publicBatchWrapper86_copies535 a h).2.2.2.1
  have e_263_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_6
  simp only [← c17121, ← c17122, ← c17123] at e_263_6
  have hr := e_263_6
  linear_combination hr

theorem publicBatchWrapper86_f4910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 31) = a (.wire 19 7) * a (.virt 3479) := by
  have c17124 := (publicBatchWrapper86_copies535 a h).2.2.2.2.1
  have c17125 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.1
  have c17126 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.1
  have e_263_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_7
  simp only [← c17124, ← c17125, ← c17126] at e_263_7
  have hr := e_263_7
  linear_combination hr

theorem publicBatchWrapper86_f4911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 35) = a (.wire 19 7) * a (.virt 3481) := by
  have c17127 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.1
  have c17128 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.1
  have c17129 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.1
  have e_263_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_8
  simp only [← c17127, ← c17128, ← c17129] at e_263_8
  have hr := e_263_8
  linear_combination hr

theorem publicBatchWrapper86_f4912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 39) = a (.wire 19 7) * a (.virt 3482) := by
  have c17130 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17131 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17132 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_9
  simp only [← c17130, ← c17131, ← c17132] at e_263_9
  have hr := e_263_9
  linear_combination hr

theorem publicBatchWrapper86_f4913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 43) = a (.wire 19 7) * a (.virt 3483) := by
  have c17133 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17134 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17135 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_10
  simp only [← c17133, ← c17134, ← c17135] at e_263_10
  have hr := e_263_10
  linear_combination hr

theorem publicBatchWrapper86_f4914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 47) = a (.wire 19 7) * a (.virt 3484) := by
  have c17136 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17137 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17138 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_11
  simp only [← c17136, ← c17137, ← c17138] at e_263_11
  have hr := e_263_11
  linear_combination hr

theorem publicBatchWrapper86_f4915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 51) = a (.wire 19 7) * a (.virt 3486) := by
  have c17139 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17140 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17141 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_12
  simp only [← c17139, ← c17140, ← c17141] at e_263_12
  have hr := e_263_12
  linear_combination hr

theorem publicBatchWrapper86_f4916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 55) = a (.wire 19 7) * a (.virt 3487) := by
  have c17142 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17143 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17144 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_13
  simp only [← c17142, ← c17143, ← c17144] at e_263_13
  have hr := e_263_13
  linear_combination hr

theorem publicBatchWrapper86_f4917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 59) = a (.wire 19 7) * a (.virt 3488) := by
  have c17145 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17146 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17147 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_14
  simp only [← c17145, ← c17146, ← c17147] at e_263_14
  have hr := e_263_14
  linear_combination hr

theorem publicBatchWrapper86_f4918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 63) = a (.wire 19 7) * a (.virt 3489) := by
  have c17148 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17149 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17150 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_263_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_15
  simp only [← c17148, ← c17149, ← c17150] at e_263_15
  have hr := e_263_15
  linear_combination hr

theorem publicBatchWrapper86_f4919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 67) = a (.wire 19 7) * a (.virt 3491) := by
  have c17151 := (publicBatchWrapper86_copies535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17152 := (publicBatchWrapper86_copies536 a h).1
  have c17153 := (publicBatchWrapper86_copies536 a h).2.1
  have e_263_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_16
  simp only [← c17151, ← c17152, ← c17153] at e_263_16
  have hr := e_263_16
  linear_combination hr

theorem publicBatchWrapper86_f4920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 71) = a (.wire 19 7) * a (.virt 3492) := by
  have c17154 := (publicBatchWrapper86_copies536 a h).2.2.1
  have c17155 := (publicBatchWrapper86_copies536 a h).2.2.2.1
  have c17156 := (publicBatchWrapper86_copies536 a h).2.2.2.2.1
  have e_263_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_17
  simp only [← c17154, ← c17155, ← c17156] at e_263_17
  have hr := e_263_17
  linear_combination hr

theorem publicBatchWrapper86_f4921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 75) = a (.wire 19 7) * a (.virt 3493) := by
  have c17157 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.1
  have c17158 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.1
  have c17159 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.1
  have e_263_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_18
  simp only [← c17157, ← c17158, ← c17159] at e_263_18
  have hr := e_263_18
  linear_combination hr

theorem publicBatchWrapper86_f4922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 263 79) = a (.wire 19 7) * a (.virt 3494) := by
  have c17160 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.1
  have c17161 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.1
  have c17162 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_263_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row263 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_263_19
  simp only [← c17160, ← c17161, ← c17162] at e_263_19
  have hr := e_263_19
  linear_combination hr

theorem publicBatchWrapper86_f4923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 3) = a (.wire 19 7) * a (.virt 3496) := by
  have c17163 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17164 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17165 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_0
  simp only [← c17163, ← c17164, ← c17165] at e_264_0
  have hr := e_264_0
  linear_combination hr

theorem publicBatchWrapper86_f4924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 7) = a (.wire 19 7) * a (.virt 3497) := by
  have c17166 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17167 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17168 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_1
  simp only [← c17166, ← c17167, ← c17168] at e_264_1
  have hr := e_264_1
  linear_combination hr

theorem publicBatchWrapper86_f4925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 11) = a (.wire 19 7) * a (.virt 3498) := by
  have c17169 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17170 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17171 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_2
  simp only [← c17169, ← c17170, ← c17171] at e_264_2
  have hr := e_264_2
  linear_combination hr

theorem publicBatchWrapper86_f4926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 15) = a (.wire 19 7) * a (.virt 3499) := by
  have c17172 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17173 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17174 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_3
  simp only [← c17172, ← c17173, ← c17174] at e_264_3
  have hr := e_264_3
  linear_combination hr

theorem publicBatchWrapper86_f4927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 19) = a (.wire 19 7) * a (.virt 3501) := by
  have c17175 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17176 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17177 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_4
  simp only [← c17175, ← c17176, ← c17177] at e_264_4
  have hr := e_264_4
  linear_combination hr

theorem publicBatchWrapper86_f4928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 23) = a (.wire 19 7) * a (.virt 3502) := by
  have c17178 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17179 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17180 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_5
  simp only [← c17178, ← c17179, ← c17180] at e_264_5
  have hr := e_264_5
  linear_combination hr

theorem publicBatchWrapper86_f4929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 27) = a (.wire 19 7) * a (.virt 3503) := by
  have c17181 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17182 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17183 := (publicBatchWrapper86_copies536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_264_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_6
  simp only [← c17181, ← c17182, ← c17183] at e_264_6
  have hr := e_264_6
  linear_combination hr

theorem publicBatchWrapper86_f4930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 31) = a (.wire 19 7) * a (.virt 3504) := by
  have c17184 := (publicBatchWrapper86_copies537 a h).1
  have c17185 := (publicBatchWrapper86_copies537 a h).2.1
  have c17186 := (publicBatchWrapper86_copies537 a h).2.2.1
  have e_264_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_7
  simp only [← c17184, ← c17185, ← c17186] at e_264_7
  have hr := e_264_7
  linear_combination hr

theorem publicBatchWrapper86_f4931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 35) = a (.wire 19 7) * a (.virt 3506) := by
  have c17187 := (publicBatchWrapper86_copies537 a h).2.2.2.1
  have c17188 := (publicBatchWrapper86_copies537 a h).2.2.2.2.1
  have c17189 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.1
  have e_264_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_8
  simp only [← c17187, ← c17188, ← c17189] at e_264_8
  have hr := e_264_8
  linear_combination hr

theorem publicBatchWrapper86_f4932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 39) = a (.wire 19 7) * a (.virt 3507) := by
  have c17190 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.1
  have c17191 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.1
  have c17192 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.1
  have e_264_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_9
  simp only [← c17190, ← c17191, ← c17192] at e_264_9
  have hr := e_264_9
  linear_combination hr

theorem publicBatchWrapper86_f4933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 43) = a (.wire 19 7) * a (.virt 3508) := by
  have c17193 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.1
  have c17194 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17195 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_10
  simp only [← c17193, ← c17194, ← c17195] at e_264_10
  have hr := e_264_10
  linear_combination hr

theorem publicBatchWrapper86_f4934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 47) = a (.wire 19 7) * a (.virt 3509) := by
  have c17196 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17197 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17198 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_11
  simp only [← c17196, ← c17197, ← c17198] at e_264_11
  have hr := e_264_11
  linear_combination hr

theorem publicBatchWrapper86_f4935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 51) = a (.wire 19 7) * a (.virt 3511) := by
  have c17199 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17200 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17201 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_12
  simp only [← c17199, ← c17200, ← c17201] at e_264_12
  have hr := e_264_12
  linear_combination hr

theorem publicBatchWrapper86_f4936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 55) = a (.wire 19 7) * a (.virt 3512) := by
  have c17202 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17203 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17204 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_13
  simp only [← c17202, ← c17203, ← c17204] at e_264_13
  have hr := e_264_13
  linear_combination hr

theorem publicBatchWrapper86_f4937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 59) = a (.wire 19 7) * a (.virt 3513) := by
  have c17205 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17206 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17207 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_14
  simp only [← c17205, ← c17206, ← c17207] at e_264_14
  have hr := e_264_14
  linear_combination hr

theorem publicBatchWrapper86_f4938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 63) = a (.wire 19 7) * a (.virt 3514) := by
  have c17208 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17209 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17210 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_15
  simp only [← c17208, ← c17209, ← c17210] at e_264_15
  have hr := e_264_15
  linear_combination hr

theorem publicBatchWrapper86_f4939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 67) = a (.wire 19 7) * a (.virt 3516) := by
  have c17211 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17212 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17213 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_264_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_16
  simp only [← c17211, ← c17212, ← c17213] at e_264_16
  have hr := e_264_16
  linear_combination hr

theorem publicBatchWrapper86_f4940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 71) = a (.wire 19 7) * a (.virt 3517) := by
  have c17214 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17215 := (publicBatchWrapper86_copies537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17216 := (publicBatchWrapper86_copies538 a h).1
  have e_264_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_17
  simp only [← c17214, ← c17215, ← c17216] at e_264_17
  have hr := e_264_17
  linear_combination hr

theorem publicBatchWrapper86_f4941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 75) = a (.wire 19 7) * a (.virt 3518) := by
  have c17217 := (publicBatchWrapper86_copies538 a h).2.1
  have c17218 := (publicBatchWrapper86_copies538 a h).2.2.1
  have c17219 := (publicBatchWrapper86_copies538 a h).2.2.2.1
  have e_264_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_18
  simp only [← c17217, ← c17218, ← c17219] at e_264_18
  have hr := e_264_18
  linear_combination hr

theorem publicBatchWrapper86_f4942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 264 79) = a (.wire 19 7) * a (.virt 3519) := by
  have c17220 := (publicBatchWrapper86_copies538 a h).2.2.2.2.1
  have c17221 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.1
  have c17222 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.1
  have e_264_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row264 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_264_19
  simp only [← c17220, ← c17221, ← c17222] at e_264_19
  have hr := e_264_19
  linear_combination hr

theorem publicBatchWrapper86_f4943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 3) = a (.wire 19 7) * a (.virt 3521) := by
  have c17223 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.1
  have c17224 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.1
  have c17225 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.1
  have e_265_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_0
  simp only [← c17223, ← c17224, ← c17225] at e_265_0
  have hr := e_265_0
  linear_combination hr

theorem publicBatchWrapper86_f4944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 7) = a (.wire 19 7) * a (.virt 3522) := by
  have c17226 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17227 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17228 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_1
  simp only [← c17226, ← c17227, ← c17228] at e_265_1
  have hr := e_265_1
  linear_combination hr

theorem publicBatchWrapper86_f4945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 11) = a (.wire 19 7) * a (.virt 3523) := by
  have c17229 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17230 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17231 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_2
  simp only [← c17229, ← c17230, ← c17231] at e_265_2
  have hr := e_265_2
  linear_combination hr

theorem publicBatchWrapper86_f4946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 15) = a (.wire 19 7) * a (.virt 3524) := by
  have c17232 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17233 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17234 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_3
  simp only [← c17232, ← c17233, ← c17234] at e_265_3
  have hr := e_265_3
  linear_combination hr

theorem publicBatchWrapper86_f4947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 19) = a (.wire 19 7) * a (.virt 3526) := by
  have c17235 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17236 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17237 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_4
  simp only [← c17235, ← c17236, ← c17237] at e_265_4
  have hr := e_265_4
  linear_combination hr

theorem publicBatchWrapper86_f4948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 23) = a (.wire 19 7) * a (.virt 3527) := by
  have c17238 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17239 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17240 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_5
  simp only [← c17238, ← c17239, ← c17240] at e_265_5
  have hr := e_265_5
  linear_combination hr

theorem publicBatchWrapper86_f4949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 27) = a (.wire 19 7) * a (.virt 3528) := by
  have c17241 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17242 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17243 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_6
  simp only [← c17241, ← c17242, ← c17243] at e_265_6
  have hr := e_265_6
  linear_combination hr

theorem publicBatchWrapper86_f4950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 31) = a (.wire 19 7) * a (.virt 3529) := by
  have c17244 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17245 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17246 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_7
  simp only [← c17244, ← c17245, ← c17246] at e_265_7
  have hr := e_265_7
  linear_combination hr

theorem publicBatchWrapper86_f4951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 35) = a (.wire 19 7) * a (.virt 3531) := by
  have c17247 := (publicBatchWrapper86_copies538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17248 := (publicBatchWrapper86_copies539 a h).1
  have c17249 := (publicBatchWrapper86_copies539 a h).2.1
  have e_265_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_8
  simp only [← c17247, ← c17248, ← c17249] at e_265_8
  have hr := e_265_8
  linear_combination hr

theorem publicBatchWrapper86_f4952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 39) = a (.wire 19 7) * a (.virt 3532) := by
  have c17250 := (publicBatchWrapper86_copies539 a h).2.2.1
  have c17251 := (publicBatchWrapper86_copies539 a h).2.2.2.1
  have c17252 := (publicBatchWrapper86_copies539 a h).2.2.2.2.1
  have e_265_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_9
  simp only [← c17250, ← c17251, ← c17252] at e_265_9
  have hr := e_265_9
  linear_combination hr

theorem publicBatchWrapper86_f4953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 43) = a (.wire 19 7) * a (.virt 3533) := by
  have c17253 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.1
  have c17254 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.1
  have c17255 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.1
  have e_265_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_10
  simp only [← c17253, ← c17254, ← c17255] at e_265_10
  have hr := e_265_10
  linear_combination hr

theorem publicBatchWrapper86_f4954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 47) = a (.wire 19 7) * a (.virt 3534) := by
  have c17256 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.1
  have c17257 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.1
  have c17258 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_265_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_11
  simp only [← c17256, ← c17257, ← c17258] at e_265_11
  have hr := e_265_11
  linear_combination hr

theorem publicBatchWrapper86_f4955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 51) = a (.wire 19 7) * a (.virt 3536) := by
  have c17259 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17260 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17261 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_12
  simp only [← c17259, ← c17260, ← c17261] at e_265_12
  have hr := e_265_12
  linear_combination hr

theorem publicBatchWrapper86_f4956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 55) = a (.wire 19 7) * a (.virt 3537) := by
  have c17262 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17263 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17264 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_13
  simp only [← c17262, ← c17263, ← c17264] at e_265_13
  have hr := e_265_13
  linear_combination hr

theorem publicBatchWrapper86_f4957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 59) = a (.wire 19 7) * a (.virt 3538) := by
  have c17265 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17266 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17267 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_14
  simp only [← c17265, ← c17266, ← c17267] at e_265_14
  have hr := e_265_14
  linear_combination hr

theorem publicBatchWrapper86_f4958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 63) = a (.wire 19 7) * a (.virt 3539) := by
  have c17268 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17269 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17270 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_15
  simp only [← c17268, ← c17269, ← c17270] at e_265_15
  have hr := e_265_15
  linear_combination hr

theorem publicBatchWrapper86_f4959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 67) = a (.wire 19 7) * a (.virt 3541) := by
  have c17271 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17272 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17273 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_16
  simp only [← c17271, ← c17272, ← c17273] at e_265_16
  have hr := e_265_16
  linear_combination hr

theorem publicBatchWrapper86_f4960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 71) = a (.wire 19 7) * a (.virt 3542) := by
  have c17274 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17275 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17276 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_265_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_17
  simp only [← c17274, ← c17275, ← c17276] at e_265_17
  have hr := e_265_17
  linear_combination hr

theorem publicBatchWrapper86_f4961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 75) = a (.wire 19 7) * a (.virt 3543) := by
  have c17277 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17278 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17279 := (publicBatchWrapper86_copies539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_265_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_18
  simp only [← c17277, ← c17278, ← c17279] at e_265_18
  have hr := e_265_18
  linear_combination hr

theorem publicBatchWrapper86_f4962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 265 79) = a (.wire 19 7) * a (.virt 3544) := by
  have c17280 := (publicBatchWrapper86_copies540 a h).1
  have c17281 := (publicBatchWrapper86_copies540 a h).2.1
  have c17282 := (publicBatchWrapper86_copies540 a h).2.2.1
  have e_265_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row265 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_265_19
  simp only [← c17280, ← c17281, ← c17282] at e_265_19
  have hr := e_265_19
  linear_combination hr

theorem publicBatchWrapper86_f4963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 3) = a (.wire 19 7) * a (.virt 3546) := by
  have c17283 := (publicBatchWrapper86_copies540 a h).2.2.2.1
  have c17284 := (publicBatchWrapper86_copies540 a h).2.2.2.2.1
  have c17285 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.1
  have e_266_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_0
  simp only [← c17283, ← c17284, ← c17285] at e_266_0
  have hr := e_266_0
  linear_combination hr

theorem publicBatchWrapper86_f4964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 7) = a (.wire 19 7) * a (.virt 3547) := by
  have c17286 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.1
  have c17287 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.1
  have c17288 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.1
  have e_266_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_1
  simp only [← c17286, ← c17287, ← c17288] at e_266_1
  have hr := e_266_1
  linear_combination hr

theorem publicBatchWrapper86_f4965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 11) = a (.wire 19 7) * a (.virt 3548) := by
  have c17289 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.1
  have c17290 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17291 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_2
  simp only [← c17289, ← c17290, ← c17291] at e_266_2
  have hr := e_266_2
  linear_combination hr

theorem publicBatchWrapper86_f4966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 15) = a (.wire 19 7) * a (.virt 3549) := by
  have c17292 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17293 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17294 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_3
  simp only [← c17292, ← c17293, ← c17294] at e_266_3
  have hr := e_266_3
  linear_combination hr

theorem publicBatchWrapper86_f4967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 19) = a (.wire 19 7) * a (.virt 3551) := by
  have c17295 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17296 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17297 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_4
  simp only [← c17295, ← c17296, ← c17297] at e_266_4
  have hr := e_266_4
  linear_combination hr

theorem publicBatchWrapper86_f4968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 23) = a (.wire 19 7) * a (.virt 3552) := by
  have c17298 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17299 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17300 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_5
  simp only [← c17298, ← c17299, ← c17300] at e_266_5
  have hr := e_266_5
  linear_combination hr

theorem publicBatchWrapper86_f4969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 27) = a (.wire 19 7) * a (.virt 3553) := by
  have c17301 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17302 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17303 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_6
  simp only [← c17301, ← c17302, ← c17303] at e_266_6
  have hr := e_266_6
  linear_combination hr

theorem publicBatchWrapper86_f4970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 31) = a (.wire 19 7) * a (.virt 3554) := by
  have c17304 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17305 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17306 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_7
  simp only [← c17304, ← c17305, ← c17306] at e_266_7
  have hr := e_266_7
  linear_combination hr

theorem publicBatchWrapper86_f4971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 35) = a (.wire 19 7) * a (.virt 3556) := by
  have c17307 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17308 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17309 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_8
  simp only [← c17307, ← c17308, ← c17309] at e_266_8
  have hr := e_266_8
  linear_combination hr

theorem publicBatchWrapper86_f4972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 39) = a (.wire 19 7) * a (.virt 3557) := by
  have c17310 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17311 := (publicBatchWrapper86_copies540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17312 := (publicBatchWrapper86_copies541 a h).1
  have e_266_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_9
  simp only [← c17310, ← c17311, ← c17312] at e_266_9
  have hr := e_266_9
  linear_combination hr

theorem publicBatchWrapper86_f4973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 43) = a (.wire 19 7) * a (.virt 3558) := by
  have c17313 := (publicBatchWrapper86_copies541 a h).2.1
  have c17314 := (publicBatchWrapper86_copies541 a h).2.2.1
  have c17315 := (publicBatchWrapper86_copies541 a h).2.2.2.1
  have e_266_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_10
  simp only [← c17313, ← c17314, ← c17315] at e_266_10
  have hr := e_266_10
  linear_combination hr

theorem publicBatchWrapper86_f4974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 47) = a (.wire 19 7) * a (.virt 3559) := by
  have c17316 := (publicBatchWrapper86_copies541 a h).2.2.2.2.1
  have c17317 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.1
  have c17318 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.1
  have e_266_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_11
  simp only [← c17316, ← c17317, ← c17318] at e_266_11
  have hr := e_266_11
  linear_combination hr

theorem publicBatchWrapper86_f4975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 51) = a (.wire 19 7) * a (.virt 3561) := by
  have c17319 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.1
  have c17320 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.1
  have c17321 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.1
  have e_266_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_12
  simp only [← c17319, ← c17320, ← c17321] at e_266_12
  have hr := e_266_12
  linear_combination hr

theorem publicBatchWrapper86_f4976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 55) = a (.wire 19 7) * a (.virt 3562) := by
  have c17322 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17323 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17324 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_13
  simp only [← c17322, ← c17323, ← c17324] at e_266_13
  have hr := e_266_13
  linear_combination hr

theorem publicBatchWrapper86_f4977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 59) = a (.wire 19 7) * a (.virt 3563) := by
  have c17325 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17326 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17327 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_14
  simp only [← c17325, ← c17326, ← c17327] at e_266_14
  have hr := e_266_14
  linear_combination hr

theorem publicBatchWrapper86_f4978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 63) = a (.wire 19 7) * a (.virt 3564) := by
  have c17328 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17329 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17330 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_15
  simp only [← c17328, ← c17329, ← c17330] at e_266_15
  have hr := e_266_15
  linear_combination hr

theorem publicBatchWrapper86_f4979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 67) = a (.wire 19 7) * a (.virt 3566) := by
  have c17331 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17332 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17333 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_16
  simp only [← c17331, ← c17332, ← c17333] at e_266_16
  have hr := e_266_16
  linear_combination hr

theorem publicBatchWrapper86_f4980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 71) = a (.wire 19 7) * a (.virt 3567) := by
  have c17334 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17335 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17336 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_17
  simp only [← c17334, ← c17335, ← c17336] at e_266_17
  have hr := e_266_17
  linear_combination hr

theorem publicBatchWrapper86_f4981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 75) = a (.wire 19 7) * a (.virt 3568) := by
  have c17337 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17338 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17339 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_18
  simp only [← c17337, ← c17338, ← c17339] at e_266_18
  have hr := e_266_18
  linear_combination hr

theorem publicBatchWrapper86_f4982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 266 79) = a (.wire 19 7) * a (.virt 3569) := by
  have c17340 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17341 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17342 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_266_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row266 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_266_19
  simp only [← c17340, ← c17341, ← c17342] at e_266_19
  have hr := e_266_19
  linear_combination hr

theorem publicBatchWrapper86_f4983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 3) = a (.wire 19 43) * a (.virt 3611) := by
  have c17343 := (publicBatchWrapper86_copies541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17344 := (publicBatchWrapper86_copies542 a h).1
  have c17345 := (publicBatchWrapper86_copies542 a h).2.1
  have e_267_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_0
  simp only [← c17343, ← c17344, ← c17345] at e_267_0
  have hr := e_267_0
  linear_combination hr

theorem publicBatchWrapper86_f4984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 7) = a (.wire 19 43) * a (.virt 3612) := by
  have c17346 := (publicBatchWrapper86_copies542 a h).2.2.1
  have c17347 := (publicBatchWrapper86_copies542 a h).2.2.2.1
  have c17348 := (publicBatchWrapper86_copies542 a h).2.2.2.2.1
  have e_267_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_1
  simp only [← c17346, ← c17347, ← c17348] at e_267_1
  have hr := e_267_1
  linear_combination hr

theorem publicBatchWrapper86_f4985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 11) = a (.wire 19 43) * a (.virt 3613) := by
  have c17349 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.1
  have c17350 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.1
  have c17351 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.1
  have e_267_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_2
  simp only [← c17349, ← c17350, ← c17351] at e_267_2
  have hr := e_267_2
  linear_combination hr

theorem publicBatchWrapper86_f4986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 15) = a (.wire 19 43) * a (.virt 3614) := by
  have c17352 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.1
  have c17353 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.1
  have c17354 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_267_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_3
  simp only [← c17352, ← c17353, ← c17354] at e_267_3
  have hr := e_267_3
  linear_combination hr

theorem publicBatchWrapper86_f4987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 19) = a (.wire 19 43) * a (.virt 3616) := by
  have c17355 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17356 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17357 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_4
  simp only [← c17355, ← c17356, ← c17357] at e_267_4
  have hr := e_267_4
  linear_combination hr

theorem publicBatchWrapper86_f4988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 23) = a (.wire 19 43) * a (.virt 3617) := by
  have c17358 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17359 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17360 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_5
  simp only [← c17358, ← c17359, ← c17360] at e_267_5
  have hr := e_267_5
  linear_combination hr

theorem publicBatchWrapper86_f4989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 27) = a (.wire 19 43) * a (.virt 3618) := by
  have c17361 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17362 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17363 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_6
  simp only [← c17361, ← c17362, ← c17363] at e_267_6
  have hr := e_267_6
  linear_combination hr

theorem publicBatchWrapper86_f4990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 31) = a (.wire 19 43) * a (.virt 3619) := by
  have c17364 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17365 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17366 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_7
  simp only [← c17364, ← c17365, ← c17366] at e_267_7
  have hr := e_267_7
  linear_combination hr

theorem publicBatchWrapper86_f4991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 35) = a (.wire 19 43) * a (.virt 3621) := by
  have c17367 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17368 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17369 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_8
  simp only [← c17367, ← c17368, ← c17369] at e_267_8
  have hr := e_267_8
  linear_combination hr

theorem publicBatchWrapper86_f4992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 39) = a (.wire 19 43) * a (.virt 3622) := by
  have c17370 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17371 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17372 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_9
  simp only [← c17370, ← c17371, ← c17372] at e_267_9
  have hr := e_267_9
  linear_combination hr

theorem publicBatchWrapper86_f4993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 43) = a (.wire 19 43) * a (.virt 3623) := by
  have c17373 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17374 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17375 := (publicBatchWrapper86_copies542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_267_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_10
  simp only [← c17373, ← c17374, ← c17375] at e_267_10
  have hr := e_267_10
  linear_combination hr

theorem publicBatchWrapper86_f4994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 47) = a (.wire 19 43) * a (.virt 3624) := by
  have c17376 := (publicBatchWrapper86_copies543 a h).1
  have c17377 := (publicBatchWrapper86_copies543 a h).2.1
  have c17378 := (publicBatchWrapper86_copies543 a h).2.2.1
  have e_267_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_11
  simp only [← c17376, ← c17377, ← c17378] at e_267_11
  have hr := e_267_11
  linear_combination hr

theorem publicBatchWrapper86_f4995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 51) = a (.wire 19 43) * a (.virt 3626) := by
  have c17379 := (publicBatchWrapper86_copies543 a h).2.2.2.1
  have c17380 := (publicBatchWrapper86_copies543 a h).2.2.2.2.1
  have c17381 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.1
  have e_267_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_12
  simp only [← c17379, ← c17380, ← c17381] at e_267_12
  have hr := e_267_12
  linear_combination hr

theorem publicBatchWrapper86_f4996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 55) = a (.wire 19 43) * a (.virt 3627) := by
  have c17382 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.1
  have c17383 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.1
  have c17384 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.1
  have e_267_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_13
  simp only [← c17382, ← c17383, ← c17384] at e_267_13
  have hr := e_267_13
  linear_combination hr

theorem publicBatchWrapper86_f4997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 59) = a (.wire 19 43) * a (.virt 3628) := by
  have c17385 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.1
  have c17386 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17387 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_14
  simp only [← c17385, ← c17386, ← c17387] at e_267_14
  have hr := e_267_14
  linear_combination hr

theorem publicBatchWrapper86_f4998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 63) = a (.wire 19 43) * a (.virt 3629) := by
  have c17388 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17389 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17390 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_15
  simp only [← c17388, ← c17389, ← c17390] at e_267_15
  have hr := e_267_15
  linear_combination hr

theorem publicBatchWrapper86_f4999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 67) = a (.wire 19 43) * a (.virt 3631) := by
  have c17391 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17392 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17393 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_16
  simp only [← c17391, ← c17392, ← c17393] at e_267_16
  have hr := e_267_16
  linear_combination hr

theorem publicBatchWrapper86_f5000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 71) = a (.wire 19 43) * a (.virt 3632) := by
  have c17394 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17395 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17396 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_17
  simp only [← c17394, ← c17395, ← c17396] at e_267_17
  have hr := e_267_17
  linear_combination hr

theorem publicBatchWrapper86_f5001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 75) = a (.wire 19 43) * a (.virt 3633) := by
  have c17397 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17398 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17399 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_18
  simp only [← c17397, ← c17398, ← c17399] at e_267_18
  have hr := e_267_18
  linear_combination hr

theorem publicBatchWrapper86_f5002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 267 79) = a (.wire 19 43) * a (.virt 3634) := by
  have c17400 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17401 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17402 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_267_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row267 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_267_19
  simp only [← c17400, ← c17401, ← c17402] at e_267_19
  have hr := e_267_19
  linear_combination hr

theorem publicBatchWrapper86_f5003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 3) = a (.wire 19 43) * a (.virt 3636) := by
  have c17403 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17404 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17405 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_0
  simp only [← c17403, ← c17404, ← c17405] at e_268_0
  have hr := e_268_0
  linear_combination hr

theorem publicBatchWrapper86_f5004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 7) = a (.wire 19 43) * a (.virt 3637) := by
  have c17406 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17407 := (publicBatchWrapper86_copies543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17408 := (publicBatchWrapper86_copies544 a h).1
  have e_268_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_1
  simp only [← c17406, ← c17407, ← c17408] at e_268_1
  have hr := e_268_1
  linear_combination hr

theorem publicBatchWrapper86_f5005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 11) = a (.wire 19 43) * a (.virt 3638) := by
  have c17409 := (publicBatchWrapper86_copies544 a h).2.1
  have c17410 := (publicBatchWrapper86_copies544 a h).2.2.1
  have c17411 := (publicBatchWrapper86_copies544 a h).2.2.2.1
  have e_268_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_2
  simp only [← c17409, ← c17410, ← c17411] at e_268_2
  have hr := e_268_2
  linear_combination hr

theorem publicBatchWrapper86_f5006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 15) = a (.wire 19 43) * a (.virt 3639) := by
  have c17412 := (publicBatchWrapper86_copies544 a h).2.2.2.2.1
  have c17413 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.1
  have c17414 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.1
  have e_268_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_3
  simp only [← c17412, ← c17413, ← c17414] at e_268_3
  have hr := e_268_3
  linear_combination hr

theorem publicBatchWrapper86_f5007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 19) = a (.wire 19 43) * a (.virt 3641) := by
  have c17415 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.1
  have c17416 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.1
  have c17417 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.1
  have e_268_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_4
  simp only [← c17415, ← c17416, ← c17417] at e_268_4
  have hr := e_268_4
  linear_combination hr

theorem publicBatchWrapper86_f5008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 23) = a (.wire 19 43) * a (.virt 3642) := by
  have c17418 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17419 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17420 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_5
  simp only [← c17418, ← c17419, ← c17420] at e_268_5
  have hr := e_268_5
  linear_combination hr

theorem publicBatchWrapper86_f5009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 27) = a (.wire 19 43) * a (.virt 3643) := by
  have c17421 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17422 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17423 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_6
  simp only [← c17421, ← c17422, ← c17423] at e_268_6
  have hr := e_268_6
  linear_combination hr

theorem publicBatchWrapper86_f5010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 31) = a (.wire 19 43) * a (.virt 3644) := by
  have c17424 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17425 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17426 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_7
  simp only [← c17424, ← c17425, ← c17426] at e_268_7
  have hr := e_268_7
  linear_combination hr

theorem publicBatchWrapper86_f5011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 35) = a (.wire 19 43) * a (.virt 3646) := by
  have c17427 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17428 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17429 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_8
  simp only [← c17427, ← c17428, ← c17429] at e_268_8
  have hr := e_268_8
  linear_combination hr

theorem publicBatchWrapper86_f5012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 39) = a (.wire 19 43) * a (.virt 3647) := by
  have c17430 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17431 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17432 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_9
  simp only [← c17430, ← c17431, ← c17432] at e_268_9
  have hr := e_268_9
  linear_combination hr

theorem publicBatchWrapper86_f5013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 43) = a (.wire 19 43) * a (.virt 3648) := by
  have c17433 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17434 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17435 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_10
  simp only [← c17433, ← c17434, ← c17435] at e_268_10
  have hr := e_268_10
  linear_combination hr

theorem publicBatchWrapper86_f5014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 47) = a (.wire 19 43) * a (.virt 3649) := by
  have c17436 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17437 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17438 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_11
  simp only [← c17436, ← c17437, ← c17438] at e_268_11
  have hr := e_268_11
  linear_combination hr

theorem publicBatchWrapper86_f5015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 51) = a (.wire 19 43) * a (.virt 3651) := by
  have c17439 := (publicBatchWrapper86_copies544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17440 := (publicBatchWrapper86_copies545 a h).1
  have c17441 := (publicBatchWrapper86_copies545 a h).2.1
  have e_268_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_12
  simp only [← c17439, ← c17440, ← c17441] at e_268_12
  have hr := e_268_12
  linear_combination hr

theorem publicBatchWrapper86_f5016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 55) = a (.wire 19 43) * a (.virt 3652) := by
  have c17442 := (publicBatchWrapper86_copies545 a h).2.2.1
  have c17443 := (publicBatchWrapper86_copies545 a h).2.2.2.1
  have c17444 := (publicBatchWrapper86_copies545 a h).2.2.2.2.1
  have e_268_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_13
  simp only [← c17442, ← c17443, ← c17444] at e_268_13
  have hr := e_268_13
  linear_combination hr

theorem publicBatchWrapper86_f5017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 59) = a (.wire 19 43) * a (.virt 3653) := by
  have c17445 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.1
  have c17446 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.1
  have c17447 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.1
  have e_268_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_14
  simp only [← c17445, ← c17446, ← c17447] at e_268_14
  have hr := e_268_14
  linear_combination hr

theorem publicBatchWrapper86_f5018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 63) = a (.wire 19 43) * a (.virt 3654) := by
  have c17448 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.1
  have c17449 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.1
  have c17450 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_268_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_15
  simp only [← c17448, ← c17449, ← c17450] at e_268_15
  have hr := e_268_15
  linear_combination hr

theorem publicBatchWrapper86_f5019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 67) = a (.wire 19 43) * a (.virt 3656) := by
  have c17451 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17452 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17453 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_16
  simp only [← c17451, ← c17452, ← c17453] at e_268_16
  have hr := e_268_16
  linear_combination hr

theorem publicBatchWrapper86_f5020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 71) = a (.wire 19 43) * a (.virt 3657) := by
  have c17454 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17455 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17456 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_17
  simp only [← c17454, ← c17455, ← c17456] at e_268_17
  have hr := e_268_17
  linear_combination hr

theorem publicBatchWrapper86_f5021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 75) = a (.wire 19 43) * a (.virt 3658) := by
  have c17457 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17458 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17459 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_18
  simp only [← c17457, ← c17458, ← c17459] at e_268_18
  have hr := e_268_18
  linear_combination hr

theorem publicBatchWrapper86_f5022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 268 79) = a (.wire 19 43) * a (.virt 3659) := by
  have c17460 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17461 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17462 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_268_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row268 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_268_19
  simp only [← c17460, ← c17461, ← c17462] at e_268_19
  have hr := e_268_19
  linear_combination hr

theorem publicBatchWrapper86_f5023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 3) = a (.wire 19 43) * a (.virt 3661) := by
  have c17463 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17464 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17465 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_0
  simp only [← c17463, ← c17464, ← c17465] at e_269_0
  have hr := e_269_0
  linear_combination hr

theorem publicBatchWrapper86_f5024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 7) = a (.wire 19 43) * a (.virt 3662) := by
  have c17466 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17467 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17468 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_1
  simp only [← c17466, ← c17467, ← c17468] at e_269_1
  have hr := e_269_1
  linear_combination hr

theorem publicBatchWrapper86_f5025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 11) = a (.wire 19 43) * a (.virt 3663) := by
  have c17469 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17470 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17471 := (publicBatchWrapper86_copies545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_269_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_2
  simp only [← c17469, ← c17470, ← c17471] at e_269_2
  have hr := e_269_2
  linear_combination hr

theorem publicBatchWrapper86_f5026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 15) = a (.wire 19 43) * a (.virt 3664) := by
  have c17472 := (publicBatchWrapper86_copies546 a h).1
  have c17473 := (publicBatchWrapper86_copies546 a h).2.1
  have c17474 := (publicBatchWrapper86_copies546 a h).2.2.1
  have e_269_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_3
  simp only [← c17472, ← c17473, ← c17474] at e_269_3
  have hr := e_269_3
  linear_combination hr

theorem publicBatchWrapper86_f5027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 19) = a (.wire 19 43) * a (.virt 3666) := by
  have c17475 := (publicBatchWrapper86_copies546 a h).2.2.2.1
  have c17476 := (publicBatchWrapper86_copies546 a h).2.2.2.2.1
  have c17477 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.1
  have e_269_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_4
  simp only [← c17475, ← c17476, ← c17477] at e_269_4
  have hr := e_269_4
  linear_combination hr

theorem publicBatchWrapper86_f5028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 23) = a (.wire 19 43) * a (.virt 3667) := by
  have c17478 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.1
  have c17479 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.1
  have c17480 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.1
  have e_269_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_5
  simp only [← c17478, ← c17479, ← c17480] at e_269_5
  have hr := e_269_5
  linear_combination hr

theorem publicBatchWrapper86_f5029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 27) = a (.wire 19 43) * a (.virt 3668) := by
  have c17481 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.1
  have c17482 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17483 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_6
  simp only [← c17481, ← c17482, ← c17483] at e_269_6
  have hr := e_269_6
  linear_combination hr

theorem publicBatchWrapper86_f5030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 31) = a (.wire 19 43) * a (.virt 3669) := by
  have c17484 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17485 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17486 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_7
  simp only [← c17484, ← c17485, ← c17486] at e_269_7
  have hr := e_269_7
  linear_combination hr

theorem publicBatchWrapper86_f5031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 35) = a (.wire 19 43) * a (.virt 3671) := by
  have c17487 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17488 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17489 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_8
  simp only [← c17487, ← c17488, ← c17489] at e_269_8
  have hr := e_269_8
  linear_combination hr

theorem publicBatchWrapper86_f5032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 39) = a (.wire 19 43) * a (.virt 3672) := by
  have c17490 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17491 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17492 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_9
  simp only [← c17490, ← c17491, ← c17492] at e_269_9
  have hr := e_269_9
  linear_combination hr

theorem publicBatchWrapper86_f5033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 43) = a (.wire 19 43) * a (.virt 3673) := by
  have c17493 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17494 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17495 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_10
  simp only [← c17493, ← c17494, ← c17495] at e_269_10
  have hr := e_269_10
  linear_combination hr

theorem publicBatchWrapper86_f5034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 47) = a (.wire 19 43) * a (.virt 3674) := by
  have c17496 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17497 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17498 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_11
  simp only [← c17496, ← c17497, ← c17498] at e_269_11
  have hr := e_269_11
  linear_combination hr

theorem publicBatchWrapper86_f5035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 51) = a (.wire 19 43) * a (.virt 3676) := by
  have c17499 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17500 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17501 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_12
  simp only [← c17499, ← c17500, ← c17501] at e_269_12
  have hr := e_269_12
  linear_combination hr

theorem publicBatchWrapper86_f5036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 55) = a (.wire 19 43) * a (.virt 3677) := by
  have c17502 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17503 := (publicBatchWrapper86_copies546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17504 := (publicBatchWrapper86_copies547 a h).1
  have e_269_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_13
  simp only [← c17502, ← c17503, ← c17504] at e_269_13
  have hr := e_269_13
  linear_combination hr

theorem publicBatchWrapper86_f5037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 59) = a (.wire 19 43) * a (.virt 3678) := by
  have c17505 := (publicBatchWrapper86_copies547 a h).2.1
  have c17506 := (publicBatchWrapper86_copies547 a h).2.2.1
  have c17507 := (publicBatchWrapper86_copies547 a h).2.2.2.1
  have e_269_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_14
  simp only [← c17505, ← c17506, ← c17507] at e_269_14
  have hr := e_269_14
  linear_combination hr

theorem publicBatchWrapper86_f5038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 63) = a (.wire 19 43) * a (.virt 3679) := by
  have c17508 := (publicBatchWrapper86_copies547 a h).2.2.2.2.1
  have c17509 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.1
  have c17510 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.1
  have e_269_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_15
  simp only [← c17508, ← c17509, ← c17510] at e_269_15
  have hr := e_269_15
  linear_combination hr

theorem publicBatchWrapper86_f5039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 67) = a (.wire 19 43) * a (.virt 3681) := by
  have c17511 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.1
  have c17512 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.1
  have c17513 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.1
  have e_269_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_16
  simp only [← c17511, ← c17512, ← c17513] at e_269_16
  have hr := e_269_16
  linear_combination hr

theorem publicBatchWrapper86_f5040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 71) = a (.wire 19 43) * a (.virt 3682) := by
  have c17514 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17515 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17516 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_17
  simp only [← c17514, ← c17515, ← c17516] at e_269_17
  have hr := e_269_17
  linear_combination hr

theorem publicBatchWrapper86_f5041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 75) = a (.wire 19 43) * a (.virt 3683) := by
  have c17517 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17518 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17519 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_18
  simp only [← c17517, ← c17518, ← c17519] at e_269_18
  have hr := e_269_18
  linear_combination hr

theorem publicBatchWrapper86_f5042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 269 79) = a (.wire 19 43) * a (.virt 3684) := by
  have c17520 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17521 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17522 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_269_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row269 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_269_19
  simp only [← c17520, ← c17521, ← c17522] at e_269_19
  have hr := e_269_19
  linear_combination hr

theorem publicBatchWrapper86_f5043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 3) = a (.wire 19 43) * a (.virt 3686) := by
  have c17523 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17524 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17525 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_0
  simp only [← c17523, ← c17524, ← c17525] at e_270_0
  have hr := e_270_0
  linear_combination hr

theorem publicBatchWrapper86_f5044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 7) = a (.wire 19 43) * a (.virt 3687) := by
  have c17526 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17527 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17528 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_1
  simp only [← c17526, ← c17527, ← c17528] at e_270_1
  have hr := e_270_1
  linear_combination hr

theorem publicBatchWrapper86_f5045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 11) = a (.wire 19 43) * a (.virt 3688) := by
  have c17529 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17530 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17531 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_2
  simp only [← c17529, ← c17530, ← c17531] at e_270_2
  have hr := e_270_2
  linear_combination hr

theorem publicBatchWrapper86_f5046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 15) = a (.wire 19 43) * a (.virt 3689) := by
  have c17532 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17533 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17534 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_3
  simp only [← c17532, ← c17533, ← c17534] at e_270_3
  have hr := e_270_3
  linear_combination hr

theorem publicBatchWrapper86_f5047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 19) = a (.wire 19 43) * a (.virt 3691) := by
  have c17535 := (publicBatchWrapper86_copies547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17536 := (publicBatchWrapper86_copies548 a h).1
  have c17537 := (publicBatchWrapper86_copies548 a h).2.1
  have e_270_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_4
  simp only [← c17535, ← c17536, ← c17537] at e_270_4
  have hr := e_270_4
  linear_combination hr

theorem publicBatchWrapper86_f5048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 23) = a (.wire 19 43) * a (.virt 3692) := by
  have c17538 := (publicBatchWrapper86_copies548 a h).2.2.1
  have c17539 := (publicBatchWrapper86_copies548 a h).2.2.2.1
  have c17540 := (publicBatchWrapper86_copies548 a h).2.2.2.2.1
  have e_270_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_5
  simp only [← c17538, ← c17539, ← c17540] at e_270_5
  have hr := e_270_5
  linear_combination hr

theorem publicBatchWrapper86_f5049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 27) = a (.wire 19 43) * a (.virt 3693) := by
  have c17541 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.1
  have c17542 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.1
  have c17543 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.1
  have e_270_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_6
  simp only [← c17541, ← c17542, ← c17543] at e_270_6
  have hr := e_270_6
  linear_combination hr

theorem publicBatchWrapper86_f5050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 31) = a (.wire 19 43) * a (.virt 3694) := by
  have c17544 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.1
  have c17545 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.1
  have c17546 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_270_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_7
  simp only [← c17544, ← c17545, ← c17546] at e_270_7
  have hr := e_270_7
  linear_combination hr

theorem publicBatchWrapper86_f5051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 35) = a (.wire 19 43) * a (.virt 3696) := by
  have c17547 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17548 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17549 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_8
  simp only [← c17547, ← c17548, ← c17549] at e_270_8
  have hr := e_270_8
  linear_combination hr

theorem publicBatchWrapper86_f5052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 39) = a (.wire 19 43) * a (.virt 3697) := by
  have c17550 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17551 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17552 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_9
  simp only [← c17550, ← c17551, ← c17552] at e_270_9
  have hr := e_270_9
  linear_combination hr

theorem publicBatchWrapper86_f5053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 43) = a (.wire 19 43) * a (.virt 3698) := by
  have c17553 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17554 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17555 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_10
  simp only [← c17553, ← c17554, ← c17555] at e_270_10
  have hr := e_270_10
  linear_combination hr

theorem publicBatchWrapper86_f5054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 47) = a (.wire 19 43) * a (.virt 3699) := by
  have c17556 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17557 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17558 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_11
  simp only [← c17556, ← c17557, ← c17558] at e_270_11
  have hr := e_270_11
  linear_combination hr

theorem publicBatchWrapper86_f5055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 51) = a (.wire 19 43) * a (.virt 3701) := by
  have c17559 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17560 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17561 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_12
  simp only [← c17559, ← c17560, ← c17561] at e_270_12
  have hr := e_270_12
  linear_combination hr

theorem publicBatchWrapper86_f5056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 55) = a (.wire 19 43) * a (.virt 3702) := by
  have c17562 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17563 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17564 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_13
  simp only [← c17562, ← c17563, ← c17564] at e_270_13
  have hr := e_270_13
  linear_combination hr

theorem publicBatchWrapper86_f5057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 59) = a (.wire 19 43) * a (.virt 3703) := by
  have c17565 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17566 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17567 := (publicBatchWrapper86_copies548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_270_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_14
  simp only [← c17565, ← c17566, ← c17567] at e_270_14
  have hr := e_270_14
  linear_combination hr

theorem publicBatchWrapper86_f5058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 63) = a (.wire 19 43) * a (.virt 3704) := by
  have c17568 := (publicBatchWrapper86_copies549 a h).1
  have c17569 := (publicBatchWrapper86_copies549 a h).2.1
  have c17570 := (publicBatchWrapper86_copies549 a h).2.2.1
  have e_270_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_15
  simp only [← c17568, ← c17569, ← c17570] at e_270_15
  have hr := e_270_15
  linear_combination hr

theorem publicBatchWrapper86_f5059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 67) = a (.wire 19 43) * a (.virt 3706) := by
  have c17571 := (publicBatchWrapper86_copies549 a h).2.2.2.1
  have c17572 := (publicBatchWrapper86_copies549 a h).2.2.2.2.1
  have c17573 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.1
  have e_270_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_16
  simp only [← c17571, ← c17572, ← c17573] at e_270_16
  have hr := e_270_16
  linear_combination hr

theorem publicBatchWrapper86_f5060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 71) = a (.wire 19 43) * a (.virt 3707) := by
  have c17574 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.1
  have c17575 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.1
  have c17576 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.1
  have e_270_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_17
  simp only [← c17574, ← c17575, ← c17576] at e_270_17
  have hr := e_270_17
  linear_combination hr

theorem publicBatchWrapper86_f5061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 75) = a (.wire 19 43) * a (.virt 3708) := by
  have c17577 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.1
  have c17578 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17579 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_18
  simp only [← c17577, ← c17578, ← c17579] at e_270_18
  have hr := e_270_18
  linear_combination hr

theorem publicBatchWrapper86_f5062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 270 79) = a (.wire 19 43) * a (.virt 3709) := by
  have c17580 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17581 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17582 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_270_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row270 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_270_19
  simp only [← c17580, ← c17581, ← c17582] at e_270_19
  have hr := e_270_19
  linear_combination hr

theorem publicBatchWrapper86_f5063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 3) = a (.wire 19 43) * a (.virt 3711) := by
  have c17583 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17584 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17585 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_0
  simp only [← c17583, ← c17584, ← c17585] at e_271_0
  have hr := e_271_0
  linear_combination hr

theorem publicBatchWrapper86_f5064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 7) = a (.wire 19 43) * a (.virt 3712) := by
  have c17586 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17587 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17588 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_1
  simp only [← c17586, ← c17587, ← c17588] at e_271_1
  have hr := e_271_1
  linear_combination hr

theorem publicBatchWrapper86_f5065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 11) = a (.wire 19 43) * a (.virt 3713) := by
  have c17589 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17590 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17591 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_2
  simp only [← c17589, ← c17590, ← c17591] at e_271_2
  have hr := e_271_2
  linear_combination hr

theorem publicBatchWrapper86_f5066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 15) = a (.wire 19 43) * a (.virt 3714) := by
  have c17592 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17593 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17594 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_3
  simp only [← c17592, ← c17593, ← c17594] at e_271_3
  have hr := e_271_3
  linear_combination hr

theorem publicBatchWrapper86_f5067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 19) = a (.wire 19 43) * a (.virt 3716) := by
  have c17595 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17596 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17597 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_4
  simp only [← c17595, ← c17596, ← c17597] at e_271_4
  have hr := e_271_4
  linear_combination hr

theorem publicBatchWrapper86_f5068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 23) = a (.wire 19 43) * a (.virt 3717) := by
  have c17598 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17599 := (publicBatchWrapper86_copies549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17600 := (publicBatchWrapper86_copies550 a h).1
  have e_271_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_5
  simp only [← c17598, ← c17599, ← c17600] at e_271_5
  have hr := e_271_5
  linear_combination hr

theorem publicBatchWrapper86_f5069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 27) = a (.wire 19 43) * a (.virt 3718) := by
  have c17601 := (publicBatchWrapper86_copies550 a h).2.1
  have c17602 := (publicBatchWrapper86_copies550 a h).2.2.1
  have c17603 := (publicBatchWrapper86_copies550 a h).2.2.2.1
  have e_271_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_6
  simp only [← c17601, ← c17602, ← c17603] at e_271_6
  have hr := e_271_6
  linear_combination hr

theorem publicBatchWrapper86_f5070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 31) = a (.wire 19 43) * a (.virt 3719) := by
  have c17604 := (publicBatchWrapper86_copies550 a h).2.2.2.2.1
  have c17605 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.1
  have c17606 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.1
  have e_271_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_7
  simp only [← c17604, ← c17605, ← c17606] at e_271_7
  have hr := e_271_7
  linear_combination hr

theorem publicBatchWrapper86_f5071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 35) = a (.wire 19 43) * a (.virt 3721) := by
  have c17607 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.1
  have c17608 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.1
  have c17609 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.1
  have e_271_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_8
  simp only [← c17607, ← c17608, ← c17609] at e_271_8
  have hr := e_271_8
  linear_combination hr

theorem publicBatchWrapper86_f5072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 39) = a (.wire 19 43) * a (.virt 3722) := by
  have c17610 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17611 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17612 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_9
  simp only [← c17610, ← c17611, ← c17612] at e_271_9
  have hr := e_271_9
  linear_combination hr

theorem publicBatchWrapper86_f5073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 43) = a (.wire 19 43) * a (.virt 3723) := by
  have c17613 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17614 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17615 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_10
  simp only [← c17613, ← c17614, ← c17615] at e_271_10
  have hr := e_271_10
  linear_combination hr

theorem publicBatchWrapper86_f5074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 47) = a (.wire 19 43) * a (.virt 3724) := by
  have c17616 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17617 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17618 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_11
  simp only [← c17616, ← c17617, ← c17618] at e_271_11
  have hr := e_271_11
  linear_combination hr

theorem publicBatchWrapper86_f5075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 51) = a (.wire 19 43) * a (.virt 3726) := by
  have c17619 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17620 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17621 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_12
  simp only [← c17619, ← c17620, ← c17621] at e_271_12
  have hr := e_271_12
  linear_combination hr

theorem publicBatchWrapper86_f5076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 55) = a (.wire 19 43) * a (.virt 3727) := by
  have c17622 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17623 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17624 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_13
  simp only [← c17622, ← c17623, ← c17624] at e_271_13
  have hr := e_271_13
  linear_combination hr

theorem publicBatchWrapper86_f5077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 59) = a (.wire 19 43) * a (.virt 3728) := by
  have c17625 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17626 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17627 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_14
  simp only [← c17625, ← c17626, ← c17627] at e_271_14
  have hr := e_271_14
  linear_combination hr

theorem publicBatchWrapper86_f5078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 63) = a (.wire 19 43) * a (.virt 3729) := by
  have c17628 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17629 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17630 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_271_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_15
  simp only [← c17628, ← c17629, ← c17630] at e_271_15
  have hr := e_271_15
  linear_combination hr

theorem publicBatchWrapper86_f5079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 67) = a (.wire 19 43) * a (.virt 3731) := by
  have c17631 := (publicBatchWrapper86_copies550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17632 := (publicBatchWrapper86_copies551 a h).1
  have c17633 := (publicBatchWrapper86_copies551 a h).2.1
  have e_271_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_16
  simp only [← c17631, ← c17632, ← c17633] at e_271_16
  have hr := e_271_16
  linear_combination hr

theorem publicBatchWrapper86_f5080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 71) = a (.wire 19 43) * a (.virt 3732) := by
  have c17634 := (publicBatchWrapper86_copies551 a h).2.2.1
  have c17635 := (publicBatchWrapper86_copies551 a h).2.2.2.1
  have c17636 := (publicBatchWrapper86_copies551 a h).2.2.2.2.1
  have e_271_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_17
  simp only [← c17634, ← c17635, ← c17636] at e_271_17
  have hr := e_271_17
  linear_combination hr

theorem publicBatchWrapper86_f5081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 75) = a (.wire 19 43) * a (.virt 3733) := by
  have c17637 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.1
  have c17638 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.1
  have c17639 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.1
  have e_271_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_18
  simp only [← c17637, ← c17638, ← c17639] at e_271_18
  have hr := e_271_18
  linear_combination hr

theorem publicBatchWrapper86_f5082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 271 79) = a (.wire 19 43) * a (.virt 3734) := by
  have c17640 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.1
  have c17641 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.1
  have c17642 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_271_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row271 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_271_19
  simp only [← c17640, ← c17641, ← c17642] at e_271_19
  have hr := e_271_19
  linear_combination hr

theorem publicBatchWrapper86_f5083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 3) = a (.wire 19 43) * a (.virt 3736) := by
  have c17643 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17644 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17645 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_0
  simp only [← c17643, ← c17644, ← c17645] at e_272_0
  have hr := e_272_0
  linear_combination hr

theorem publicBatchWrapper86_f5084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 7) = a (.wire 19 43) * a (.virt 3737) := by
  have c17646 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17647 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17648 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_1
  simp only [← c17646, ← c17647, ← c17648] at e_272_1
  have hr := e_272_1
  linear_combination hr

theorem publicBatchWrapper86_f5085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 11) = a (.wire 19 43) * a (.virt 3738) := by
  have c17649 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17650 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17651 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_2
  simp only [← c17649, ← c17650, ← c17651] at e_272_2
  have hr := e_272_2
  linear_combination hr

theorem publicBatchWrapper86_f5086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 15) = a (.wire 19 43) * a (.virt 3739) := by
  have c17652 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17653 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17654 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_3
  simp only [← c17652, ← c17653, ← c17654] at e_272_3
  have hr := e_272_3
  linear_combination hr

theorem publicBatchWrapper86_f5087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 19) = a (.wire 19 43) * a (.virt 3741) := by
  have c17655 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17656 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17657 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_4
  simp only [← c17655, ← c17656, ← c17657] at e_272_4
  have hr := e_272_4
  linear_combination hr

theorem publicBatchWrapper86_f5088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 23) = a (.wire 19 43) * a (.virt 3742) := by
  have c17658 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17659 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17660 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_5
  simp only [← c17658, ← c17659, ← c17660] at e_272_5
  have hr := e_272_5
  linear_combination hr

theorem publicBatchWrapper86_f5089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 27) = a (.wire 19 43) * a (.virt 3743) := by
  have c17661 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17662 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17663 := (publicBatchWrapper86_copies551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_272_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_6
  simp only [← c17661, ← c17662, ← c17663] at e_272_6
  have hr := e_272_6
  linear_combination hr

theorem publicBatchWrapper86_f5090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 31) = a (.wire 19 43) * a (.virt 3744) := by
  have c17664 := (publicBatchWrapper86_copies552 a h).1
  have c17665 := (publicBatchWrapper86_copies552 a h).2.1
  have c17666 := (publicBatchWrapper86_copies552 a h).2.2.1
  have e_272_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_7
  simp only [← c17664, ← c17665, ← c17666] at e_272_7
  have hr := e_272_7
  linear_combination hr

theorem publicBatchWrapper86_f5091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 35) = a (.wire 19 43) * a (.virt 3746) := by
  have c17667 := (publicBatchWrapper86_copies552 a h).2.2.2.1
  have c17668 := (publicBatchWrapper86_copies552 a h).2.2.2.2.1
  have c17669 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.1
  have e_272_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_8
  simp only [← c17667, ← c17668, ← c17669] at e_272_8
  have hr := e_272_8
  linear_combination hr

theorem publicBatchWrapper86_f5092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 39) = a (.wire 19 43) * a (.virt 3747) := by
  have c17670 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.1
  have c17671 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.1
  have c17672 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.1
  have e_272_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_9
  simp only [← c17670, ← c17671, ← c17672] at e_272_9
  have hr := e_272_9
  linear_combination hr

theorem publicBatchWrapper86_f5093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 43) = a (.wire 19 43) * a (.virt 3748) := by
  have c17673 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.1
  have c17674 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17675 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_10
  simp only [← c17673, ← c17674, ← c17675] at e_272_10
  have hr := e_272_10
  linear_combination hr

theorem publicBatchWrapper86_f5094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 47) = a (.wire 19 43) * a (.virt 3749) := by
  have c17676 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17677 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17678 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_11
  simp only [← c17676, ← c17677, ← c17678] at e_272_11
  have hr := e_272_11
  linear_combination hr

theorem publicBatchWrapper86_f5095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 51) = a (.wire 19 43) * a (.virt 3751) := by
  have c17679 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17680 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17681 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_12
  simp only [← c17679, ← c17680, ← c17681] at e_272_12
  have hr := e_272_12
  linear_combination hr

theorem publicBatchWrapper86_f5096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 55) = a (.wire 19 43) * a (.virt 3752) := by
  have c17682 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17683 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17684 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_13
  simp only [← c17682, ← c17683, ← c17684] at e_272_13
  have hr := e_272_13
  linear_combination hr

theorem publicBatchWrapper86_f5097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 59) = a (.wire 19 43) * a (.virt 3753) := by
  have c17685 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17686 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17687 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_14
  simp only [← c17685, ← c17686, ← c17687] at e_272_14
  have hr := e_272_14
  linear_combination hr

theorem publicBatchWrapper86_f5098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 63) = a (.wire 19 43) * a (.virt 3754) := by
  have c17688 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17689 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17690 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_15
  simp only [← c17688, ← c17689, ← c17690] at e_272_15
  have hr := e_272_15
  linear_combination hr

theorem publicBatchWrapper86_f5099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 67) = a (.wire 19 43) * a (.virt 3756) := by
  have c17691 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17692 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17693 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_272_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_16
  simp only [← c17691, ← c17692, ← c17693] at e_272_16
  have hr := e_272_16
  linear_combination hr

theorem publicBatchWrapper86_f5100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 71) = a (.wire 19 43) * a (.virt 3757) := by
  have c17694 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17695 := (publicBatchWrapper86_copies552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17696 := (publicBatchWrapper86_copies553 a h).1
  have e_272_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_17
  simp only [← c17694, ← c17695, ← c17696] at e_272_17
  have hr := e_272_17
  linear_combination hr

theorem publicBatchWrapper86_f5101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 75) = a (.wire 19 43) * a (.virt 3758) := by
  have c17697 := (publicBatchWrapper86_copies553 a h).2.1
  have c17698 := (publicBatchWrapper86_copies553 a h).2.2.1
  have c17699 := (publicBatchWrapper86_copies553 a h).2.2.2.1
  have e_272_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_18
  simp only [← c17697, ← c17698, ← c17699] at e_272_18
  have hr := e_272_18
  linear_combination hr

theorem publicBatchWrapper86_f5102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 272 79) = a (.wire 19 43) * a (.virt 3759) := by
  have c17700 := (publicBatchWrapper86_copies553 a h).2.2.2.2.1
  have c17701 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.1
  have c17702 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.1
  have e_272_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row272 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_272_19
  simp only [← c17700, ← c17701, ← c17702] at e_272_19
  have hr := e_272_19
  linear_combination hr

theorem publicBatchWrapper86_f5103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 3) = a (.wire 19 43) * a (.virt 3761) := by
  have c17703 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.1
  have c17704 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.1
  have c17705 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.1
  have e_273_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_0
  simp only [← c17703, ← c17704, ← c17705] at e_273_0
  have hr := e_273_0
  linear_combination hr

theorem publicBatchWrapper86_f5104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 7) = a (.wire 19 43) * a (.virt 3762) := by
  have c17706 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17707 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17708 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_1
  simp only [← c17706, ← c17707, ← c17708] at e_273_1
  have hr := e_273_1
  linear_combination hr

theorem publicBatchWrapper86_f5105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 11) = a (.wire 19 43) * a (.virt 3763) := by
  have c17709 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17710 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17711 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_2
  simp only [← c17709, ← c17710, ← c17711] at e_273_2
  have hr := e_273_2
  linear_combination hr

theorem publicBatchWrapper86_f5106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 15) = a (.wire 19 43) * a (.virt 3764) := by
  have c17712 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17713 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17714 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_3
  simp only [← c17712, ← c17713, ← c17714] at e_273_3
  have hr := e_273_3
  linear_combination hr

theorem publicBatchWrapper86_f5107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 19) = a (.wire 19 43) * a (.virt 3766) := by
  have c17715 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17716 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17717 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_4
  simp only [← c17715, ← c17716, ← c17717] at e_273_4
  have hr := e_273_4
  linear_combination hr

theorem publicBatchWrapper86_f5108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 23) = a (.wire 19 43) * a (.virt 3767) := by
  have c17718 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17719 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17720 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_5
  simp only [← c17718, ← c17719, ← c17720] at e_273_5
  have hr := e_273_5
  linear_combination hr

theorem publicBatchWrapper86_f5109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 27) = a (.wire 19 43) * a (.virt 3768) := by
  have c17721 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17722 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17723 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_6
  simp only [← c17721, ← c17722, ← c17723] at e_273_6
  have hr := e_273_6
  linear_combination hr

theorem publicBatchWrapper86_f5110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 31) = a (.wire 19 43) * a (.virt 3769) := by
  have c17724 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17725 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17726 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_7
  simp only [← c17724, ← c17725, ← c17726] at e_273_7
  have hr := e_273_7
  linear_combination hr

theorem publicBatchWrapper86_f5111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 35) = a (.wire 19 79) * a (.virt 3811) := by
  have c17727 := (publicBatchWrapper86_copies553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17728 := (publicBatchWrapper86_copies554 a h).1
  have c17729 := (publicBatchWrapper86_copies554 a h).2.1
  have e_273_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_8
  simp only [← c17727, ← c17728, ← c17729] at e_273_8
  have hr := e_273_8
  linear_combination hr

theorem publicBatchWrapper86_f5112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 39) = a (.wire 19 79) * a (.virt 3812) := by
  have c17730 := (publicBatchWrapper86_copies554 a h).2.2.1
  have c17731 := (publicBatchWrapper86_copies554 a h).2.2.2.1
  have c17732 := (publicBatchWrapper86_copies554 a h).2.2.2.2.1
  have e_273_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_9
  simp only [← c17730, ← c17731, ← c17732] at e_273_9
  have hr := e_273_9
  linear_combination hr

theorem publicBatchWrapper86_f5113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 43) = a (.wire 19 79) * a (.virt 3813) := by
  have c17733 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.1
  have c17734 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.1
  have c17735 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.1
  have e_273_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_10
  simp only [← c17733, ← c17734, ← c17735] at e_273_10
  have hr := e_273_10
  linear_combination hr

theorem publicBatchWrapper86_f5114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 47) = a (.wire 19 79) * a (.virt 3814) := by
  have c17736 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.1
  have c17737 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.1
  have c17738 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_273_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_11
  simp only [← c17736, ← c17737, ← c17738] at e_273_11
  have hr := e_273_11
  linear_combination hr

theorem publicBatchWrapper86_f5115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 51) = a (.wire 19 79) * a (.virt 3816) := by
  have c17739 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17740 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17741 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_12
  simp only [← c17739, ← c17740, ← c17741] at e_273_12
  have hr := e_273_12
  linear_combination hr

theorem publicBatchWrapper86_f5116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 55) = a (.wire 19 79) * a (.virt 3817) := by
  have c17742 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17743 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17744 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_13
  simp only [← c17742, ← c17743, ← c17744] at e_273_13
  have hr := e_273_13
  linear_combination hr

theorem publicBatchWrapper86_f5117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 59) = a (.wire 19 79) * a (.virt 3818) := by
  have c17745 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17746 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17747 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_14
  simp only [← c17745, ← c17746, ← c17747] at e_273_14
  have hr := e_273_14
  linear_combination hr

theorem publicBatchWrapper86_f5118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 63) = a (.wire 19 79) * a (.virt 3819) := by
  have c17748 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17749 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17750 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_15
  simp only [← c17748, ← c17749, ← c17750] at e_273_15
  have hr := e_273_15
  linear_combination hr

theorem publicBatchWrapper86_f5119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 67) = a (.wire 19 79) * a (.virt 3821) := by
  have c17751 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17752 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17753 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_16
  simp only [← c17751, ← c17752, ← c17753] at e_273_16
  have hr := e_273_16
  linear_combination hr

theorem publicBatchWrapper86_f5120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 71) = a (.wire 19 79) * a (.virt 3822) := by
  have c17754 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17755 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17756 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_273_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_17
  simp only [← c17754, ← c17755, ← c17756] at e_273_17
  have hr := e_273_17
  linear_combination hr

theorem publicBatchWrapper86_f5121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 75) = a (.wire 19 79) * a (.virt 3823) := by
  have c17757 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17758 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17759 := (publicBatchWrapper86_copies554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_273_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_18
  simp only [← c17757, ← c17758, ← c17759] at e_273_18
  have hr := e_273_18
  linear_combination hr

theorem publicBatchWrapper86_f5122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 273 79) = a (.wire 19 79) * a (.virt 3824) := by
  have c17760 := (publicBatchWrapper86_copies555 a h).1
  have c17761 := (publicBatchWrapper86_copies555 a h).2.1
  have c17762 := (publicBatchWrapper86_copies555 a h).2.2.1
  have e_273_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row273 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_273_19
  simp only [← c17760, ← c17761, ← c17762] at e_273_19
  have hr := e_273_19
  linear_combination hr

theorem publicBatchWrapper86_f5123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 3) = a (.wire 19 79) * a (.virt 3826) := by
  have c17763 := (publicBatchWrapper86_copies555 a h).2.2.2.1
  have c17764 := (publicBatchWrapper86_copies555 a h).2.2.2.2.1
  have c17765 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.1
  have e_274_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_0
  simp only [← c17763, ← c17764, ← c17765] at e_274_0
  have hr := e_274_0
  linear_combination hr

theorem publicBatchWrapper86_f5124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 7) = a (.wire 19 79) * a (.virt 3827) := by
  have c17766 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.1
  have c17767 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.1
  have c17768 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.1
  have e_274_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_1
  simp only [← c17766, ← c17767, ← c17768] at e_274_1
  have hr := e_274_1
  linear_combination hr

theorem publicBatchWrapper86_f5125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 11) = a (.wire 19 79) * a (.virt 3828) := by
  have c17769 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.1
  have c17770 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17771 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_2
  simp only [← c17769, ← c17770, ← c17771] at e_274_2
  have hr := e_274_2
  linear_combination hr

theorem publicBatchWrapper86_f5126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 15) = a (.wire 19 79) * a (.virt 3829) := by
  have c17772 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17773 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17774 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_3
  simp only [← c17772, ← c17773, ← c17774] at e_274_3
  have hr := e_274_3
  linear_combination hr

theorem publicBatchWrapper86_f5127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 19) = a (.wire 19 79) * a (.virt 3831) := by
  have c17775 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17776 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17777 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_4
  simp only [← c17775, ← c17776, ← c17777] at e_274_4
  have hr := e_274_4
  linear_combination hr

theorem publicBatchWrapper86_f5128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 23) = a (.wire 19 79) * a (.virt 3832) := by
  have c17778 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17779 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17780 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_5
  simp only [← c17778, ← c17779, ← c17780] at e_274_5
  have hr := e_274_5
  linear_combination hr

theorem publicBatchWrapper86_f5129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 27) = a (.wire 19 79) * a (.virt 3833) := by
  have c17781 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17782 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17783 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_6
  simp only [← c17781, ← c17782, ← c17783] at e_274_6
  have hr := e_274_6
  linear_combination hr

theorem publicBatchWrapper86_f5130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 31) = a (.wire 19 79) * a (.virt 3834) := by
  have c17784 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17785 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17786 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_7
  simp only [← c17784, ← c17785, ← c17786] at e_274_7
  have hr := e_274_7
  linear_combination hr

theorem publicBatchWrapper86_f5131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 35) = a (.wire 19 79) * a (.virt 3836) := by
  have c17787 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17788 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17789 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_8
  simp only [← c17787, ← c17788, ← c17789] at e_274_8
  have hr := e_274_8
  linear_combination hr

theorem publicBatchWrapper86_f5132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 39) = a (.wire 19 79) * a (.virt 3837) := by
  have c17790 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17791 := (publicBatchWrapper86_copies555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17792 := (publicBatchWrapper86_copies556 a h).1
  have e_274_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_9
  simp only [← c17790, ← c17791, ← c17792] at e_274_9
  have hr := e_274_9
  linear_combination hr

theorem publicBatchWrapper86_f5133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 43) = a (.wire 19 79) * a (.virt 3838) := by
  have c17793 := (publicBatchWrapper86_copies556 a h).2.1
  have c17794 := (publicBatchWrapper86_copies556 a h).2.2.1
  have c17795 := (publicBatchWrapper86_copies556 a h).2.2.2.1
  have e_274_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_10
  simp only [← c17793, ← c17794, ← c17795] at e_274_10
  have hr := e_274_10
  linear_combination hr

theorem publicBatchWrapper86_f5134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 47) = a (.wire 19 79) * a (.virt 3839) := by
  have c17796 := (publicBatchWrapper86_copies556 a h).2.2.2.2.1
  have c17797 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.1
  have c17798 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.1
  have e_274_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_11
  simp only [← c17796, ← c17797, ← c17798] at e_274_11
  have hr := e_274_11
  linear_combination hr

theorem publicBatchWrapper86_f5135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 51) = a (.wire 19 79) * a (.virt 3841) := by
  have c17799 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.1
  have c17800 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.1
  have c17801 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.1
  have e_274_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_12
  simp only [← c17799, ← c17800, ← c17801] at e_274_12
  have hr := e_274_12
  linear_combination hr

theorem publicBatchWrapper86_f5136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 55) = a (.wire 19 79) * a (.virt 3842) := by
  have c17802 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17803 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17804 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_13
  simp only [← c17802, ← c17803, ← c17804] at e_274_13
  have hr := e_274_13
  linear_combination hr

theorem publicBatchWrapper86_f5137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 59) = a (.wire 19 79) * a (.virt 3843) := by
  have c17805 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17806 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17807 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_14
  simp only [← c17805, ← c17806, ← c17807] at e_274_14
  have hr := e_274_14
  linear_combination hr

theorem publicBatchWrapper86_f5138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 63) = a (.wire 19 79) * a (.virt 3844) := by
  have c17808 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17809 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17810 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_15
  simp only [← c17808, ← c17809, ← c17810] at e_274_15
  have hr := e_274_15
  linear_combination hr

theorem publicBatchWrapper86_f5139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 67) = a (.wire 19 79) * a (.virt 3846) := by
  have c17811 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17812 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17813 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_16
  simp only [← c17811, ← c17812, ← c17813] at e_274_16
  have hr := e_274_16
  linear_combination hr

theorem publicBatchWrapper86_f5140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 71) = a (.wire 19 79) * a (.virt 3847) := by
  have c17814 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17815 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17816 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_17
  simp only [← c17814, ← c17815, ← c17816] at e_274_17
  have hr := e_274_17
  linear_combination hr

theorem publicBatchWrapper86_f5141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 75) = a (.wire 19 79) * a (.virt 3848) := by
  have c17817 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17818 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17819 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_18
  simp only [← c17817, ← c17818, ← c17819] at e_274_18
  have hr := e_274_18
  linear_combination hr

theorem publicBatchWrapper86_f5142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 274 79) = a (.wire 19 79) * a (.virt 3849) := by
  have c17820 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17821 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17822 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_274_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row274 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_274_19
  simp only [← c17820, ← c17821, ← c17822] at e_274_19
  have hr := e_274_19
  linear_combination hr

theorem publicBatchWrapper86_f5143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 3) = a (.wire 19 79) * a (.virt 3851) := by
  have c17823 := (publicBatchWrapper86_copies556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17824 := (publicBatchWrapper86_copies557 a h).1
  have c17825 := (publicBatchWrapper86_copies557 a h).2.1
  have e_275_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_0
  simp only [← c17823, ← c17824, ← c17825] at e_275_0
  have hr := e_275_0
  linear_combination hr

theorem publicBatchWrapper86_f5144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 7) = a (.wire 19 79) * a (.virt 3852) := by
  have c17826 := (publicBatchWrapper86_copies557 a h).2.2.1
  have c17827 := (publicBatchWrapper86_copies557 a h).2.2.2.1
  have c17828 := (publicBatchWrapper86_copies557 a h).2.2.2.2.1
  have e_275_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_1
  simp only [← c17826, ← c17827, ← c17828] at e_275_1
  have hr := e_275_1
  linear_combination hr

theorem publicBatchWrapper86_f5145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 11) = a (.wire 19 79) * a (.virt 3853) := by
  have c17829 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.1
  have c17830 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.1
  have c17831 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.1
  have e_275_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_2
  simp only [← c17829, ← c17830, ← c17831] at e_275_2
  have hr := e_275_2
  linear_combination hr

theorem publicBatchWrapper86_f5146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 15) = a (.wire 19 79) * a (.virt 3854) := by
  have c17832 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.1
  have c17833 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.1
  have c17834 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_275_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_3
  simp only [← c17832, ← c17833, ← c17834] at e_275_3
  have hr := e_275_3
  linear_combination hr

theorem publicBatchWrapper86_f5147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 19) = a (.wire 19 79) * a (.virt 3856) := by
  have c17835 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17836 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17837 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_4
  simp only [← c17835, ← c17836, ← c17837] at e_275_4
  have hr := e_275_4
  linear_combination hr

theorem publicBatchWrapper86_f5148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 23) = a (.wire 19 79) * a (.virt 3857) := by
  have c17838 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17839 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17840 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_5
  simp only [← c17838, ← c17839, ← c17840] at e_275_5
  have hr := e_275_5
  linear_combination hr

theorem publicBatchWrapper86_f5149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 27) = a (.wire 19 79) * a (.virt 3858) := by
  have c17841 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17842 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17843 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_6
  simp only [← c17841, ← c17842, ← c17843] at e_275_6
  have hr := e_275_6
  linear_combination hr

theorem publicBatchWrapper86_f5150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 31) = a (.wire 19 79) * a (.virt 3859) := by
  have c17844 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17845 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17846 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_7
  simp only [← c17844, ← c17845, ← c17846] at e_275_7
  have hr := e_275_7
  linear_combination hr

theorem publicBatchWrapper86_f5151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 35) = a (.wire 19 79) * a (.virt 3861) := by
  have c17847 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17848 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17849 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_8
  simp only [← c17847, ← c17848, ← c17849] at e_275_8
  have hr := e_275_8
  linear_combination hr

theorem publicBatchWrapper86_f5152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 39) = a (.wire 19 79) * a (.virt 3862) := by
  have c17850 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17851 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17852 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_9
  simp only [← c17850, ← c17851, ← c17852] at e_275_9
  have hr := e_275_9
  linear_combination hr

theorem publicBatchWrapper86_f5153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 43) = a (.wire 19 79) * a (.virt 3863) := by
  have c17853 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17854 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17855 := (publicBatchWrapper86_copies557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_275_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_10
  simp only [← c17853, ← c17854, ← c17855] at e_275_10
  have hr := e_275_10
  linear_combination hr

theorem publicBatchWrapper86_f5154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 47) = a (.wire 19 79) * a (.virt 3864) := by
  have c17856 := (publicBatchWrapper86_copies558 a h).1
  have c17857 := (publicBatchWrapper86_copies558 a h).2.1
  have c17858 := (publicBatchWrapper86_copies558 a h).2.2.1
  have e_275_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_11
  simp only [← c17856, ← c17857, ← c17858] at e_275_11
  have hr := e_275_11
  linear_combination hr

theorem publicBatchWrapper86_f5155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 51) = a (.wire 19 79) * a (.virt 3866) := by
  have c17859 := (publicBatchWrapper86_copies558 a h).2.2.2.1
  have c17860 := (publicBatchWrapper86_copies558 a h).2.2.2.2.1
  have c17861 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.1
  have e_275_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_12
  simp only [← c17859, ← c17860, ← c17861] at e_275_12
  have hr := e_275_12
  linear_combination hr

theorem publicBatchWrapper86_f5156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 55) = a (.wire 19 79) * a (.virt 3867) := by
  have c17862 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.1
  have c17863 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.1
  have c17864 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.1
  have e_275_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_13
  simp only [← c17862, ← c17863, ← c17864] at e_275_13
  have hr := e_275_13
  linear_combination hr

theorem publicBatchWrapper86_f5157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 59) = a (.wire 19 79) * a (.virt 3868) := by
  have c17865 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.1
  have c17866 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17867 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_14
  simp only [← c17865, ← c17866, ← c17867] at e_275_14
  have hr := e_275_14
  linear_combination hr

theorem publicBatchWrapper86_f5158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 63) = a (.wire 19 79) * a (.virt 3869) := by
  have c17868 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17869 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17870 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_15
  simp only [← c17868, ← c17869, ← c17870] at e_275_15
  have hr := e_275_15
  linear_combination hr

theorem publicBatchWrapper86_f5159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 67) = a (.wire 19 79) * a (.virt 3871) := by
  have c17871 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17872 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17873 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_16
  simp only [← c17871, ← c17872, ← c17873] at e_275_16
  have hr := e_275_16
  linear_combination hr

theorem publicBatchWrapper86_f5160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 71) = a (.wire 19 79) * a (.virt 3872) := by
  have c17874 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17875 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17876 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_17
  simp only [← c17874, ← c17875, ← c17876] at e_275_17
  have hr := e_275_17
  linear_combination hr

theorem publicBatchWrapper86_f5161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 75) = a (.wire 19 79) * a (.virt 3873) := by
  have c17877 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17878 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17879 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_18
  simp only [← c17877, ← c17878, ← c17879] at e_275_18
  have hr := e_275_18
  linear_combination hr

theorem publicBatchWrapper86_f5162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 275 79) = a (.wire 19 79) * a (.virt 3874) := by
  have c17880 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17881 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17882 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_275_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row275 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_275_19
  simp only [← c17880, ← c17881, ← c17882] at e_275_19
  have hr := e_275_19
  linear_combination hr

theorem publicBatchWrapper86_f5163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 3) = a (.wire 19 79) * a (.virt 3876) := by
  have c17883 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17884 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17885 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_0
  simp only [← c17883, ← c17884, ← c17885] at e_276_0
  have hr := e_276_0
  linear_combination hr

theorem publicBatchWrapper86_f5164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 7) = a (.wire 19 79) * a (.virt 3877) := by
  have c17886 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17887 := (publicBatchWrapper86_copies558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17888 := (publicBatchWrapper86_copies559 a h).1
  have e_276_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_1
  simp only [← c17886, ← c17887, ← c17888] at e_276_1
  have hr := e_276_1
  linear_combination hr

theorem publicBatchWrapper86_f5165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 11) = a (.wire 19 79) * a (.virt 3878) := by
  have c17889 := (publicBatchWrapper86_copies559 a h).2.1
  have c17890 := (publicBatchWrapper86_copies559 a h).2.2.1
  have c17891 := (publicBatchWrapper86_copies559 a h).2.2.2.1
  have e_276_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_2
  simp only [← c17889, ← c17890, ← c17891] at e_276_2
  have hr := e_276_2
  linear_combination hr

theorem publicBatchWrapper86_f5166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 15) = a (.wire 19 79) * a (.virt 3879) := by
  have c17892 := (publicBatchWrapper86_copies559 a h).2.2.2.2.1
  have c17893 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.1
  have c17894 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.1
  have e_276_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_3
  simp only [← c17892, ← c17893, ← c17894] at e_276_3
  have hr := e_276_3
  linear_combination hr

theorem publicBatchWrapper86_f5167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 19) = a (.wire 19 79) * a (.virt 3881) := by
  have c17895 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.1
  have c17896 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.1
  have c17897 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.1
  have e_276_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_4
  simp only [← c17895, ← c17896, ← c17897] at e_276_4
  have hr := e_276_4
  linear_combination hr

theorem publicBatchWrapper86_f5168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 23) = a (.wire 19 79) * a (.virt 3882) := by
  have c17898 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17899 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17900 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_5
  simp only [← c17898, ← c17899, ← c17900] at e_276_5
  have hr := e_276_5
  linear_combination hr

theorem publicBatchWrapper86_f5169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 27) = a (.wire 19 79) * a (.virt 3883) := by
  have c17901 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17902 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17903 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_6
  simp only [← c17901, ← c17902, ← c17903] at e_276_6
  have hr := e_276_6
  linear_combination hr

theorem publicBatchWrapper86_f5170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 31) = a (.wire 19 79) * a (.virt 3884) := by
  have c17904 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17905 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17906 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_7
  simp only [← c17904, ← c17905, ← c17906] at e_276_7
  have hr := e_276_7
  linear_combination hr

theorem publicBatchWrapper86_f5171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 35) = a (.wire 19 79) * a (.virt 3886) := by
  have c17907 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17908 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17909 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_8
  simp only [← c17907, ← c17908, ← c17909] at e_276_8
  have hr := e_276_8
  linear_combination hr

theorem publicBatchWrapper86_f5172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 39) = a (.wire 19 79) * a (.virt 3887) := by
  have c17910 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17911 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17912 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_9
  simp only [← c17910, ← c17911, ← c17912] at e_276_9
  have hr := e_276_9
  linear_combination hr

theorem publicBatchWrapper86_f5173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 43) = a (.wire 19 79) * a (.virt 3888) := by
  have c17913 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17914 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17915 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_10
  simp only [← c17913, ← c17914, ← c17915] at e_276_10
  have hr := e_276_10
  linear_combination hr

theorem publicBatchWrapper86_f5174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 47) = a (.wire 19 79) * a (.virt 3889) := by
  have c17916 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17917 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17918 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_11
  simp only [← c17916, ← c17917, ← c17918] at e_276_11
  have hr := e_276_11
  linear_combination hr

theorem publicBatchWrapper86_f5175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 51) = a (.wire 19 79) * a (.virt 3891) := by
  have c17919 := (publicBatchWrapper86_copies559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17920 := (publicBatchWrapper86_copies560 a h).1
  have c17921 := (publicBatchWrapper86_copies560 a h).2.1
  have e_276_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_12
  simp only [← c17919, ← c17920, ← c17921] at e_276_12
  have hr := e_276_12
  linear_combination hr

theorem publicBatchWrapper86_f5176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 55) = a (.wire 19 79) * a (.virt 3892) := by
  have c17922 := (publicBatchWrapper86_copies560 a h).2.2.1
  have c17923 := (publicBatchWrapper86_copies560 a h).2.2.2.1
  have c17924 := (publicBatchWrapper86_copies560 a h).2.2.2.2.1
  have e_276_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_13
  simp only [← c17922, ← c17923, ← c17924] at e_276_13
  have hr := e_276_13
  linear_combination hr

theorem publicBatchWrapper86_f5177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 59) = a (.wire 19 79) * a (.virt 3893) := by
  have c17925 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.1
  have c17926 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.1
  have c17927 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.1
  have e_276_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_14
  simp only [← c17925, ← c17926, ← c17927] at e_276_14
  have hr := e_276_14
  linear_combination hr

theorem publicBatchWrapper86_f5178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 63) = a (.wire 19 79) * a (.virt 3894) := by
  have c17928 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.1
  have c17929 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.1
  have c17930 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_276_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_15
  simp only [← c17928, ← c17929, ← c17930] at e_276_15
  have hr := e_276_15
  linear_combination hr

theorem publicBatchWrapper86_f5179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 67) = a (.wire 19 79) * a (.virt 3896) := by
  have c17931 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17932 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17933 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_16
  simp only [← c17931, ← c17932, ← c17933] at e_276_16
  have hr := e_276_16
  linear_combination hr

theorem publicBatchWrapper86_f5180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 71) = a (.wire 19 79) * a (.virt 3897) := by
  have c17934 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17935 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17936 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_17
  simp only [← c17934, ← c17935, ← c17936] at e_276_17
  have hr := e_276_17
  linear_combination hr

theorem publicBatchWrapper86_f5181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 75) = a (.wire 19 79) * a (.virt 3898) := by
  have c17937 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17938 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17939 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_18
  simp only [← c17937, ← c17938, ← c17939] at e_276_18
  have hr := e_276_18
  linear_combination hr

theorem publicBatchWrapper86_f5182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 276 79) = a (.wire 19 79) * a (.virt 3899) := by
  have c17940 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17941 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17942 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_276_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row276 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_276_19
  simp only [← c17940, ← c17941, ← c17942] at e_276_19
  have hr := e_276_19
  linear_combination hr

theorem publicBatchWrapper86_f5183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 3) = a (.wire 19 79) * a (.virt 3901) := by
  have c17943 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17944 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17945 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_0
  simp only [← c17943, ← c17944, ← c17945] at e_277_0
  have hr := e_277_0
  linear_combination hr

theorem publicBatchWrapper86_f5184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 7) = a (.wire 19 79) * a (.virt 3902) := by
  have c17946 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17947 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17948 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_1
  simp only [← c17946, ← c17947, ← c17948] at e_277_1
  have hr := e_277_1
  linear_combination hr

theorem publicBatchWrapper86_f5185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 11) = a (.wire 19 79) * a (.virt 3903) := by
  have c17949 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17950 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17951 := (publicBatchWrapper86_copies560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_277_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_2
  simp only [← c17949, ← c17950, ← c17951] at e_277_2
  have hr := e_277_2
  linear_combination hr

theorem publicBatchWrapper86_f5186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 15) = a (.wire 19 79) * a (.virt 3904) := by
  have c17952 := (publicBatchWrapper86_copies561 a h).1
  have c17953 := (publicBatchWrapper86_copies561 a h).2.1
  have c17954 := (publicBatchWrapper86_copies561 a h).2.2.1
  have e_277_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_3
  simp only [← c17952, ← c17953, ← c17954] at e_277_3
  have hr := e_277_3
  linear_combination hr

theorem publicBatchWrapper86_f5187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 19) = a (.wire 19 79) * a (.virt 3906) := by
  have c17955 := (publicBatchWrapper86_copies561 a h).2.2.2.1
  have c17956 := (publicBatchWrapper86_copies561 a h).2.2.2.2.1
  have c17957 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.1
  have e_277_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_4
  simp only [← c17955, ← c17956, ← c17957] at e_277_4
  have hr := e_277_4
  linear_combination hr

theorem publicBatchWrapper86_f5188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 23) = a (.wire 19 79) * a (.virt 3907) := by
  have c17958 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.1
  have c17959 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.1
  have c17960 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.1
  have e_277_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_5
  simp only [← c17958, ← c17959, ← c17960] at e_277_5
  have hr := e_277_5
  linear_combination hr

theorem publicBatchWrapper86_f5189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 27) = a (.wire 19 79) * a (.virt 3908) := by
  have c17961 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.1
  have c17962 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17963 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_6
  simp only [← c17961, ← c17962, ← c17963] at e_277_6
  have hr := e_277_6
  linear_combination hr

theorem publicBatchWrapper86_f5190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 31) = a (.wire 19 79) * a (.virt 3909) := by
  have c17964 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17965 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17966 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_7
  simp only [← c17964, ← c17965, ← c17966] at e_277_7
  have hr := e_277_7
  linear_combination hr

theorem publicBatchWrapper86_f5191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 35) = a (.wire 19 79) * a (.virt 3911) := by
  have c17967 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17968 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17969 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_8
  simp only [← c17967, ← c17968, ← c17969] at e_277_8
  have hr := e_277_8
  linear_combination hr

theorem publicBatchWrapper86_f5192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 39) = a (.wire 19 79) * a (.virt 3912) := by
  have c17970 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17971 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17972 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_9
  simp only [← c17970, ← c17971, ← c17972] at e_277_9
  have hr := e_277_9
  linear_combination hr

theorem publicBatchWrapper86_f5193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 43) = a (.wire 19 79) * a (.virt 3913) := by
  have c17973 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17974 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17975 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_10
  simp only [← c17973, ← c17974, ← c17975] at e_277_10
  have hr := e_277_10
  linear_combination hr

theorem publicBatchWrapper86_f5194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 47) = a (.wire 19 79) * a (.virt 3914) := by
  have c17976 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17977 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17978 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_11
  simp only [← c17976, ← c17977, ← c17978] at e_277_11
  have hr := e_277_11
  linear_combination hr

theorem publicBatchWrapper86_f5195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 51) = a (.wire 19 79) * a (.virt 3916) := by
  have c17979 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17980 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17981 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_12
  simp only [← c17979, ← c17980, ← c17981] at e_277_12
  have hr := e_277_12
  linear_combination hr

theorem publicBatchWrapper86_f5196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 55) = a (.wire 19 79) * a (.virt 3917) := by
  have c17982 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17983 := (publicBatchWrapper86_copies561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c17984 := (publicBatchWrapper86_copies562 a h).1
  have e_277_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_13
  simp only [← c17982, ← c17983, ← c17984] at e_277_13
  have hr := e_277_13
  linear_combination hr

theorem publicBatchWrapper86_f5197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 59) = a (.wire 19 79) * a (.virt 3918) := by
  have c17985 := (publicBatchWrapper86_copies562 a h).2.1
  have c17986 := (publicBatchWrapper86_copies562 a h).2.2.1
  have c17987 := (publicBatchWrapper86_copies562 a h).2.2.2.1
  have e_277_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_14
  simp only [← c17985, ← c17986, ← c17987] at e_277_14
  have hr := e_277_14
  linear_combination hr

theorem publicBatchWrapper86_f5198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 63) = a (.wire 19 79) * a (.virt 3919) := by
  have c17988 := (publicBatchWrapper86_copies562 a h).2.2.2.2.1
  have c17989 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.1
  have c17990 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.1
  have e_277_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_15
  simp only [← c17988, ← c17989, ← c17990] at e_277_15
  have hr := e_277_15
  linear_combination hr

theorem publicBatchWrapper86_f5199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 67) = a (.wire 19 79) * a (.virt 3921) := by
  have c17991 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.1
  have c17992 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.1
  have c17993 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.1
  have e_277_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_16
  simp only [← c17991, ← c17992, ← c17993] at e_277_16
  have hr := e_277_16
  linear_combination hr

theorem publicBatchWrapper86_f5200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 71) = a (.wire 19 79) * a (.virt 3922) := by
  have c17994 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.1
  have c17995 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c17996 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_17
  simp only [← c17994, ← c17995, ← c17996] at e_277_17
  have hr := e_277_17
  linear_combination hr

theorem publicBatchWrapper86_f5201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 75) = a (.wire 19 79) * a (.virt 3923) := by
  have c17997 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17998 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c17999 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_18
  simp only [← c17997, ← c17998, ← c17999] at e_277_18
  have hr := e_277_18
  linear_combination hr

theorem publicBatchWrapper86_f5202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 277 79) = a (.wire 19 79) * a (.virt 3924) := by
  have c18000 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18001 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18002 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_277_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row277 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_277_19
  simp only [← c18000, ← c18001, ← c18002] at e_277_19
  have hr := e_277_19
  linear_combination hr

theorem publicBatchWrapper86_f5203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 3) = a (.wire 19 79) * a (.virt 3926) := by
  have c18003 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18004 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18005 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_0
  simp only [← c18003, ← c18004, ← c18005] at e_278_0
  have hr := e_278_0
  linear_combination hr

theorem publicBatchWrapper86_f5204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 7) = a (.wire 19 79) * a (.virt 3927) := by
  have c18006 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18007 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18008 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_1
  simp only [← c18006, ← c18007, ← c18008] at e_278_1
  have hr := e_278_1
  linear_combination hr

theorem publicBatchWrapper86_f5205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 11) = a (.wire 19 79) * a (.virt 3928) := by
  have c18009 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18010 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18011 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_2
  simp only [← c18009, ← c18010, ← c18011] at e_278_2
  have hr := e_278_2
  linear_combination hr

theorem publicBatchWrapper86_f5206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 15) = a (.wire 19 79) * a (.virt 3929) := by
  have c18012 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18013 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18014 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_3
  simp only [← c18012, ← c18013, ← c18014] at e_278_3
  have hr := e_278_3
  linear_combination hr

theorem publicBatchWrapper86_f5207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 19) = a (.wire 19 79) * a (.virt 3931) := by
  have c18015 := (publicBatchWrapper86_copies562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18016 := (publicBatchWrapper86_copies563 a h).1
  have c18017 := (publicBatchWrapper86_copies563 a h).2.1
  have e_278_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_4
  simp only [← c18015, ← c18016, ← c18017] at e_278_4
  have hr := e_278_4
  linear_combination hr

theorem publicBatchWrapper86_f5208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 23) = a (.wire 19 79) * a (.virt 3932) := by
  have c18018 := (publicBatchWrapper86_copies563 a h).2.2.1
  have c18019 := (publicBatchWrapper86_copies563 a h).2.2.2.1
  have c18020 := (publicBatchWrapper86_copies563 a h).2.2.2.2.1
  have e_278_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_5
  simp only [← c18018, ← c18019, ← c18020] at e_278_5
  have hr := e_278_5
  linear_combination hr

theorem publicBatchWrapper86_f5209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 27) = a (.wire 19 79) * a (.virt 3933) := by
  have c18021 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.1
  have c18022 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.1
  have c18023 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.1
  have e_278_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_6
  simp only [← c18021, ← c18022, ← c18023] at e_278_6
  have hr := e_278_6
  linear_combination hr

theorem publicBatchWrapper86_f5210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 31) = a (.wire 19 79) * a (.virt 3934) := by
  have c18024 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.1
  have c18025 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.1
  have c18026 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_278_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_7
  simp only [← c18024, ← c18025, ← c18026] at e_278_7
  have hr := e_278_7
  linear_combination hr

theorem publicBatchWrapper86_f5211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 35) = a (.wire 19 79) * a (.virt 3936) := by
  have c18027 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18028 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18029 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_8
  simp only [← c18027, ← c18028, ← c18029] at e_278_8
  have hr := e_278_8
  linear_combination hr

theorem publicBatchWrapper86_f5212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 39) = a (.wire 19 79) * a (.virt 3937) := by
  have c18030 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18031 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18032 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_9
  simp only [← c18030, ← c18031, ← c18032] at e_278_9
  have hr := e_278_9
  linear_combination hr

theorem publicBatchWrapper86_f5213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 43) = a (.wire 19 79) * a (.virt 3938) := by
  have c18033 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18034 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18035 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_10
  simp only [← c18033, ← c18034, ← c18035] at e_278_10
  have hr := e_278_10
  linear_combination hr

theorem publicBatchWrapper86_f5214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 47) = a (.wire 19 79) * a (.virt 3939) := by
  have c18036 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18037 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18038 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_11
  simp only [← c18036, ← c18037, ← c18038] at e_278_11
  have hr := e_278_11
  linear_combination hr

theorem publicBatchWrapper86_f5215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 51) = a (.wire 19 79) * a (.virt 3941) := by
  have c18039 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18040 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18041 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_12
  simp only [← c18039, ← c18040, ← c18041] at e_278_12
  have hr := e_278_12
  linear_combination hr

theorem publicBatchWrapper86_f5216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 55) = a (.wire 19 79) * a (.virt 3942) := by
  have c18042 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18043 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18044 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_13
  simp only [← c18042, ← c18043, ← c18044] at e_278_13
  have hr := e_278_13
  linear_combination hr

theorem publicBatchWrapper86_f5217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 59) = a (.wire 19 79) * a (.virt 3943) := by
  have c18045 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18046 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18047 := (publicBatchWrapper86_copies563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_278_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_14
  simp only [← c18045, ← c18046, ← c18047] at e_278_14
  have hr := e_278_14
  linear_combination hr

theorem publicBatchWrapper86_f5218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 63) = a (.wire 19 79) * a (.virt 3944) := by
  have c18048 := (publicBatchWrapper86_copies564 a h).1
  have c18049 := (publicBatchWrapper86_copies564 a h).2.1
  have c18050 := (publicBatchWrapper86_copies564 a h).2.2.1
  have e_278_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_15
  simp only [← c18048, ← c18049, ← c18050] at e_278_15
  have hr := e_278_15
  linear_combination hr

theorem publicBatchWrapper86_f5219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 67) = a (.wire 19 79) * a (.virt 3946) := by
  have c18051 := (publicBatchWrapper86_copies564 a h).2.2.2.1
  have c18052 := (publicBatchWrapper86_copies564 a h).2.2.2.2.1
  have c18053 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.1
  have e_278_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_16
  simp only [← c18051, ← c18052, ← c18053] at e_278_16
  have hr := e_278_16
  linear_combination hr

theorem publicBatchWrapper86_f5220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 71) = a (.wire 19 79) * a (.virt 3947) := by
  have c18054 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.1
  have c18055 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.1
  have c18056 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.1
  have e_278_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_17
  simp only [← c18054, ← c18055, ← c18056] at e_278_17
  have hr := e_278_17
  linear_combination hr

theorem publicBatchWrapper86_f5221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 75) = a (.wire 19 79) * a (.virt 3948) := by
  have c18057 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.1
  have c18058 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18059 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_18
  simp only [← c18057, ← c18058, ← c18059] at e_278_18
  have hr := e_278_18
  linear_combination hr

theorem publicBatchWrapper86_f5222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 278 79) = a (.wire 19 79) * a (.virt 3949) := by
  have c18060 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18061 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18062 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_278_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row278 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_278_19
  simp only [← c18060, ← c18061, ← c18062] at e_278_19
  have hr := e_278_19
  linear_combination hr

theorem publicBatchWrapper86_f5223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 3) = a (.wire 19 79) * a (.virt 3951) := by
  have c18063 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18064 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18065 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_0
  simp only [← c18063, ← c18064, ← c18065] at e_279_0
  have hr := e_279_0
  linear_combination hr

theorem publicBatchWrapper86_f5224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 7) = a (.wire 19 79) * a (.virt 3952) := by
  have c18066 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18067 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18068 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_1
  simp only [← c18066, ← c18067, ← c18068] at e_279_1
  have hr := e_279_1
  linear_combination hr

theorem publicBatchWrapper86_f5225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 11) = a (.wire 19 79) * a (.virt 3953) := by
  have c18069 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18070 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18071 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_2
  simp only [← c18069, ← c18070, ← c18071] at e_279_2
  have hr := e_279_2
  linear_combination hr

theorem publicBatchWrapper86_f5226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 15) = a (.wire 19 79) * a (.virt 3954) := by
  have c18072 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18073 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18074 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_3
  simp only [← c18072, ← c18073, ← c18074] at e_279_3
  have hr := e_279_3
  linear_combination hr

theorem publicBatchWrapper86_f5227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 19) = a (.wire 19 79) * a (.virt 3956) := by
  have c18075 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18076 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18077 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_4
  simp only [← c18075, ← c18076, ← c18077] at e_279_4
  have hr := e_279_4
  linear_combination hr

theorem publicBatchWrapper86_f5228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 23) = a (.wire 19 79) * a (.virt 3957) := by
  have c18078 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18079 := (publicBatchWrapper86_copies564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18080 := (publicBatchWrapper86_copies565 a h).1
  have e_279_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_5
  simp only [← c18078, ← c18079, ← c18080] at e_279_5
  have hr := e_279_5
  linear_combination hr

theorem publicBatchWrapper86_f5229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 27) = a (.wire 19 79) * a (.virt 3958) := by
  have c18081 := (publicBatchWrapper86_copies565 a h).2.1
  have c18082 := (publicBatchWrapper86_copies565 a h).2.2.1
  have c18083 := (publicBatchWrapper86_copies565 a h).2.2.2.1
  have e_279_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_6
  simp only [← c18081, ← c18082, ← c18083] at e_279_6
  have hr := e_279_6
  linear_combination hr

theorem publicBatchWrapper86_f5230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 31) = a (.wire 19 79) * a (.virt 3959) := by
  have c18084 := (publicBatchWrapper86_copies565 a h).2.2.2.2.1
  have c18085 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.1
  have c18086 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.1
  have e_279_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_7
  simp only [← c18084, ← c18085, ← c18086] at e_279_7
  have hr := e_279_7
  linear_combination hr

theorem publicBatchWrapper86_f5231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 35) = a (.wire 19 79) * a (.virt 3961) := by
  have c18087 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.1
  have c18088 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.1
  have c18089 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.1
  have e_279_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_8
  simp only [← c18087, ← c18088, ← c18089] at e_279_8
  have hr := e_279_8
  linear_combination hr

theorem publicBatchWrapper86_f5232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 39) = a (.wire 19 79) * a (.virt 3962) := by
  have c18090 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18091 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18092 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_9
  simp only [← c18090, ← c18091, ← c18092] at e_279_9
  have hr := e_279_9
  linear_combination hr

theorem publicBatchWrapper86_f5233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 43) = a (.wire 19 79) * a (.virt 3963) := by
  have c18093 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18094 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18095 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_10
  simp only [← c18093, ← c18094, ← c18095] at e_279_10
  have hr := e_279_10
  linear_combination hr

theorem publicBatchWrapper86_f5234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 47) = a (.wire 19 79) * a (.virt 3964) := by
  have c18096 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18097 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18098 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_11
  simp only [← c18096, ← c18097, ← c18098] at e_279_11
  have hr := e_279_11
  linear_combination hr

theorem publicBatchWrapper86_f5235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 51) = a (.wire 19 79) * a (.virt 3966) := by
  have c18099 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18100 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18101 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_12
  simp only [← c18099, ← c18100, ← c18101] at e_279_12
  have hr := e_279_12
  linear_combination hr

theorem publicBatchWrapper86_f5236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 55) = a (.wire 19 79) * a (.virt 3967) := by
  have c18102 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18103 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18104 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_13
  simp only [← c18102, ← c18103, ← c18104] at e_279_13
  have hr := e_279_13
  linear_combination hr

theorem publicBatchWrapper86_f5237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 59) = a (.wire 19 79) * a (.virt 3968) := by
  have c18105 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18106 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18107 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_14
  simp only [← c18105, ← c18106, ← c18107] at e_279_14
  have hr := e_279_14
  linear_combination hr

theorem publicBatchWrapper86_f5238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 63) = a (.wire 19 79) * a (.virt 3969) := by
  have c18108 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18109 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18110 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_279_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_15
  simp only [← c18108, ← c18109, ← c18110] at e_279_15
  have hr := e_279_15
  linear_combination hr

theorem publicBatchWrapper86_f5239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 67) = a (.wire 21 35) * a (.virt 4011) := by
  have c18111 := (publicBatchWrapper86_copies565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18112 := (publicBatchWrapper86_copies566 a h).1
  have c18113 := (publicBatchWrapper86_copies566 a h).2.1
  have e_279_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_16
  simp only [← c18111, ← c18112, ← c18113] at e_279_16
  have hr := e_279_16
  linear_combination hr

theorem publicBatchWrapper86_f5240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 71) = a (.wire 21 35) * a (.virt 4012) := by
  have c18114 := (publicBatchWrapper86_copies566 a h).2.2.1
  have c18115 := (publicBatchWrapper86_copies566 a h).2.2.2.1
  have c18116 := (publicBatchWrapper86_copies566 a h).2.2.2.2.1
  have e_279_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_17
  simp only [← c18114, ← c18115, ← c18116] at e_279_17
  have hr := e_279_17
  linear_combination hr

theorem publicBatchWrapper86_f5241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 75) = a (.wire 21 35) * a (.virt 4013) := by
  have c18117 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.1
  have c18118 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.1
  have c18119 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.1
  have e_279_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_18
  simp only [← c18117, ← c18118, ← c18119] at e_279_18
  have hr := e_279_18
  linear_combination hr

theorem publicBatchWrapper86_f5242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 279 79) = a (.wire 21 35) * a (.virt 4014) := by
  have c18120 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.1
  have c18121 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.1
  have c18122 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_279_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row279 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_279_19
  simp only [← c18120, ← c18121, ← c18122] at e_279_19
  have hr := e_279_19
  linear_combination hr

theorem publicBatchWrapper86_f5243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 3) = a (.wire 21 35) * a (.virt 4016) := by
  have c18123 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18124 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18125 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_0
  simp only [← c18123, ← c18124, ← c18125] at e_280_0
  have hr := e_280_0
  linear_combination hr

theorem publicBatchWrapper86_f5244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 7) = a (.wire 21 35) * a (.virt 4017) := by
  have c18126 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18127 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18128 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_1
  simp only [← c18126, ← c18127, ← c18128] at e_280_1
  have hr := e_280_1
  linear_combination hr

theorem publicBatchWrapper86_f5245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 11) = a (.wire 21 35) * a (.virt 4018) := by
  have c18129 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18130 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18131 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_2
  simp only [← c18129, ← c18130, ← c18131] at e_280_2
  have hr := e_280_2
  linear_combination hr

theorem publicBatchWrapper86_f5246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 15) = a (.wire 21 35) * a (.virt 4019) := by
  have c18132 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18133 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18134 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_3
  simp only [← c18132, ← c18133, ← c18134] at e_280_3
  have hr := e_280_3
  linear_combination hr

theorem publicBatchWrapper86_f5247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 19) = a (.wire 21 35) * a (.virt 4021) := by
  have c18135 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18136 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18137 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_4
  simp only [← c18135, ← c18136, ← c18137] at e_280_4
  have hr := e_280_4
  linear_combination hr

theorem publicBatchWrapper86_f5248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 23) = a (.wire 21 35) * a (.virt 4022) := by
  have c18138 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18139 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18140 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_5
  simp only [← c18138, ← c18139, ← c18140] at e_280_5
  have hr := e_280_5
  linear_combination hr

theorem publicBatchWrapper86_f5249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 27) = a (.wire 21 35) * a (.virt 4023) := by
  have c18141 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18142 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18143 := (publicBatchWrapper86_copies566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_280_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_6
  simp only [← c18141, ← c18142, ← c18143] at e_280_6
  have hr := e_280_6
  linear_combination hr

theorem publicBatchWrapper86_f5250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 31) = a (.wire 21 35) * a (.virt 4024) := by
  have c18144 := (publicBatchWrapper86_copies567 a h).1
  have c18145 := (publicBatchWrapper86_copies567 a h).2.1
  have c18146 := (publicBatchWrapper86_copies567 a h).2.2.1
  have e_280_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_7
  simp only [← c18144, ← c18145, ← c18146] at e_280_7
  have hr := e_280_7
  linear_combination hr

theorem publicBatchWrapper86_f5251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 35) = a (.wire 21 35) * a (.virt 4026) := by
  have c18147 := (publicBatchWrapper86_copies567 a h).2.2.2.1
  have c18148 := (publicBatchWrapper86_copies567 a h).2.2.2.2.1
  have c18149 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.1
  have e_280_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_8
  simp only [← c18147, ← c18148, ← c18149] at e_280_8
  have hr := e_280_8
  linear_combination hr

theorem publicBatchWrapper86_f5252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 39) = a (.wire 21 35) * a (.virt 4027) := by
  have c18150 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.1
  have c18151 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.1
  have c18152 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.1
  have e_280_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_9
  simp only [← c18150, ← c18151, ← c18152] at e_280_9
  have hr := e_280_9
  linear_combination hr

theorem publicBatchWrapper86_f5253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 43) = a (.wire 21 35) * a (.virt 4028) := by
  have c18153 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.1
  have c18154 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18155 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_10
  simp only [← c18153, ← c18154, ← c18155] at e_280_10
  have hr := e_280_10
  linear_combination hr

theorem publicBatchWrapper86_f5254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 47) = a (.wire 21 35) * a (.virt 4029) := by
  have c18156 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18157 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18158 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_11
  simp only [← c18156, ← c18157, ← c18158] at e_280_11
  have hr := e_280_11
  linear_combination hr

theorem publicBatchWrapper86_f5255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 51) = a (.wire 21 35) * a (.virt 4031) := by
  have c18159 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18160 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18161 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_12
  simp only [← c18159, ← c18160, ← c18161] at e_280_12
  have hr := e_280_12
  linear_combination hr

theorem publicBatchWrapper86_f5256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 55) = a (.wire 21 35) * a (.virt 4032) := by
  have c18162 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18163 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18164 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_13
  simp only [← c18162, ← c18163, ← c18164] at e_280_13
  have hr := e_280_13
  linear_combination hr

theorem publicBatchWrapper86_f5257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 59) = a (.wire 21 35) * a (.virt 4033) := by
  have c18165 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18166 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18167 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_14
  simp only [← c18165, ← c18166, ← c18167] at e_280_14
  have hr := e_280_14
  linear_combination hr

theorem publicBatchWrapper86_f5258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 63) = a (.wire 21 35) * a (.virt 4034) := by
  have c18168 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18169 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18170 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_15
  simp only [← c18168, ← c18169, ← c18170] at e_280_15
  have hr := e_280_15
  linear_combination hr

theorem publicBatchWrapper86_f5259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 67) = a (.wire 21 35) * a (.virt 4036) := by
  have c18171 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18172 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18173 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_280_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_16
  simp only [← c18171, ← c18172, ← c18173] at e_280_16
  have hr := e_280_16
  linear_combination hr

theorem publicBatchWrapper86_f5260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 71) = a (.wire 21 35) * a (.virt 4037) := by
  have c18174 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18175 := (publicBatchWrapper86_copies567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18176 := (publicBatchWrapper86_copies568 a h).1
  have e_280_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_17
  simp only [← c18174, ← c18175, ← c18176] at e_280_17
  have hr := e_280_17
  linear_combination hr

theorem publicBatchWrapper86_f5261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 75) = a (.wire 21 35) * a (.virt 4038) := by
  have c18177 := (publicBatchWrapper86_copies568 a h).2.1
  have c18178 := (publicBatchWrapper86_copies568 a h).2.2.1
  have c18179 := (publicBatchWrapper86_copies568 a h).2.2.2.1
  have e_280_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_18
  simp only [← c18177, ← c18178, ← c18179] at e_280_18
  have hr := e_280_18
  linear_combination hr

theorem publicBatchWrapper86_f5262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 280 79) = a (.wire 21 35) * a (.virt 4039) := by
  have c18180 := (publicBatchWrapper86_copies568 a h).2.2.2.2.1
  have c18181 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.1
  have c18182 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.1
  have e_280_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row280 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_280_19
  simp only [← c18180, ← c18181, ← c18182] at e_280_19
  have hr := e_280_19
  linear_combination hr

theorem publicBatchWrapper86_f5263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 3) = a (.wire 21 35) * a (.virt 4041) := by
  have c18183 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.1
  have c18184 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.1
  have c18185 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.1
  have e_281_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_0
  simp only [← c18183, ← c18184, ← c18185] at e_281_0
  have hr := e_281_0
  linear_combination hr

theorem publicBatchWrapper86_f5264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 7) = a (.wire 21 35) * a (.virt 4042) := by
  have c18186 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18187 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18188 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_1
  simp only [← c18186, ← c18187, ← c18188] at e_281_1
  have hr := e_281_1
  linear_combination hr

theorem publicBatchWrapper86_f5265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 11) = a (.wire 21 35) * a (.virt 4043) := by
  have c18189 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18190 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18191 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_2
  simp only [← c18189, ← c18190, ← c18191] at e_281_2
  have hr := e_281_2
  linear_combination hr

theorem publicBatchWrapper86_f5266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 15) = a (.wire 21 35) * a (.virt 4044) := by
  have c18192 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18193 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18194 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_3
  simp only [← c18192, ← c18193, ← c18194] at e_281_3
  have hr := e_281_3
  linear_combination hr

theorem publicBatchWrapper86_f5267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 19) = a (.wire 21 35) * a (.virt 4046) := by
  have c18195 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18196 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18197 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_4
  simp only [← c18195, ← c18196, ← c18197] at e_281_4
  have hr := e_281_4
  linear_combination hr

theorem publicBatchWrapper86_f5268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 23) = a (.wire 21 35) * a (.virt 4047) := by
  have c18198 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18199 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18200 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_5
  simp only [← c18198, ← c18199, ← c18200] at e_281_5
  have hr := e_281_5
  linear_combination hr

theorem publicBatchWrapper86_f5269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 27) = a (.wire 21 35) * a (.virt 4048) := by
  have c18201 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18202 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18203 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_6
  simp only [← c18201, ← c18202, ← c18203] at e_281_6
  have hr := e_281_6
  linear_combination hr

theorem publicBatchWrapper86_f5270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 31) = a (.wire 21 35) * a (.virt 4049) := by
  have c18204 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18205 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18206 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_7
  simp only [← c18204, ← c18205, ← c18206] at e_281_7
  have hr := e_281_7
  linear_combination hr

theorem publicBatchWrapper86_f5271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 35) = a (.wire 21 35) * a (.virt 4051) := by
  have c18207 := (publicBatchWrapper86_copies568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18208 := (publicBatchWrapper86_copies569 a h).1
  have c18209 := (publicBatchWrapper86_copies569 a h).2.1
  have e_281_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_8
  simp only [← c18207, ← c18208, ← c18209] at e_281_8
  have hr := e_281_8
  linear_combination hr

theorem publicBatchWrapper86_f5272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 39) = a (.wire 21 35) * a (.virt 4052) := by
  have c18210 := (publicBatchWrapper86_copies569 a h).2.2.1
  have c18211 := (publicBatchWrapper86_copies569 a h).2.2.2.1
  have c18212 := (publicBatchWrapper86_copies569 a h).2.2.2.2.1
  have e_281_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_9
  simp only [← c18210, ← c18211, ← c18212] at e_281_9
  have hr := e_281_9
  linear_combination hr

theorem publicBatchWrapper86_f5273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 43) = a (.wire 21 35) * a (.virt 4053) := by
  have c18213 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.1
  have c18214 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.1
  have c18215 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.1
  have e_281_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_10
  simp only [← c18213, ← c18214, ← c18215] at e_281_10
  have hr := e_281_10
  linear_combination hr

theorem publicBatchWrapper86_f5274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 47) = a (.wire 21 35) * a (.virt 4054) := by
  have c18216 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.1
  have c18217 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.1
  have c18218 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_281_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_11
  simp only [← c18216, ← c18217, ← c18218] at e_281_11
  have hr := e_281_11
  linear_combination hr

theorem publicBatchWrapper86_f5275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 51) = a (.wire 21 35) * a (.virt 4056) := by
  have c18219 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18220 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18221 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_12
  simp only [← c18219, ← c18220, ← c18221] at e_281_12
  have hr := e_281_12
  linear_combination hr

theorem publicBatchWrapper86_f5276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 55) = a (.wire 21 35) * a (.virt 4057) := by
  have c18222 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18223 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18224 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_13
  simp only [← c18222, ← c18223, ← c18224] at e_281_13
  have hr := e_281_13
  linear_combination hr

theorem publicBatchWrapper86_f5277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 59) = a (.wire 21 35) * a (.virt 4058) := by
  have c18225 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18226 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18227 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_14
  simp only [← c18225, ← c18226, ← c18227] at e_281_14
  have hr := e_281_14
  linear_combination hr

theorem publicBatchWrapper86_f5278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 63) = a (.wire 21 35) * a (.virt 4059) := by
  have c18228 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18229 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18230 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_15
  simp only [← c18228, ← c18229, ← c18230] at e_281_15
  have hr := e_281_15
  linear_combination hr

theorem publicBatchWrapper86_f5279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 67) = a (.wire 21 35) * a (.virt 4061) := by
  have c18231 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18232 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18233 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_16
  simp only [← c18231, ← c18232, ← c18233] at e_281_16
  have hr := e_281_16
  linear_combination hr

theorem publicBatchWrapper86_f5280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 71) = a (.wire 21 35) * a (.virt 4062) := by
  have c18234 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18235 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18236 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_281_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_17
  simp only [← c18234, ← c18235, ← c18236] at e_281_17
  have hr := e_281_17
  linear_combination hr

theorem publicBatchWrapper86_f5281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 75) = a (.wire 21 35) * a (.virt 4063) := by
  have c18237 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18238 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18239 := (publicBatchWrapper86_copies569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_281_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_18
  simp only [← c18237, ← c18238, ← c18239] at e_281_18
  have hr := e_281_18
  linear_combination hr

theorem publicBatchWrapper86_f5282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 281 79) = a (.wire 21 35) * a (.virt 4064) := by
  have c18240 := (publicBatchWrapper86_copies570 a h).1
  have c18241 := (publicBatchWrapper86_copies570 a h).2.1
  have c18242 := (publicBatchWrapper86_copies570 a h).2.2.1
  have e_281_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row281 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_281_19
  simp only [← c18240, ← c18241, ← c18242] at e_281_19
  have hr := e_281_19
  linear_combination hr

theorem publicBatchWrapper86_f5283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 3) = a (.wire 21 35) * a (.virt 4066) := by
  have c18243 := (publicBatchWrapper86_copies570 a h).2.2.2.1
  have c18244 := (publicBatchWrapper86_copies570 a h).2.2.2.2.1
  have c18245 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.1
  have e_282_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_0
  simp only [← c18243, ← c18244, ← c18245] at e_282_0
  have hr := e_282_0
  linear_combination hr

theorem publicBatchWrapper86_f5284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 7) = a (.wire 21 35) * a (.virt 4067) := by
  have c18246 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.1
  have c18247 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.1
  have c18248 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.1
  have e_282_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_1
  simp only [← c18246, ← c18247, ← c18248] at e_282_1
  have hr := e_282_1
  linear_combination hr

theorem publicBatchWrapper86_f5285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 11) = a (.wire 21 35) * a (.virt 4068) := by
  have c18249 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.1
  have c18250 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18251 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_2
  simp only [← c18249, ← c18250, ← c18251] at e_282_2
  have hr := e_282_2
  linear_combination hr

theorem publicBatchWrapper86_f5286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 15) = a (.wire 21 35) * a (.virt 4069) := by
  have c18252 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18253 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18254 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_3
  simp only [← c18252, ← c18253, ← c18254] at e_282_3
  have hr := e_282_3
  linear_combination hr

theorem publicBatchWrapper86_f5287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 19) = a (.wire 21 35) * a (.virt 4071) := by
  have c18255 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18256 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18257 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_4
  simp only [← c18255, ← c18256, ← c18257] at e_282_4
  have hr := e_282_4
  linear_combination hr

theorem publicBatchWrapper86_f5288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 23) = a (.wire 21 35) * a (.virt 4072) := by
  have c18258 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18259 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18260 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_5
  simp only [← c18258, ← c18259, ← c18260] at e_282_5
  have hr := e_282_5
  linear_combination hr

theorem publicBatchWrapper86_f5289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 27) = a (.wire 21 35) * a (.virt 4073) := by
  have c18261 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18262 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18263 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_6
  simp only [← c18261, ← c18262, ← c18263] at e_282_6
  have hr := e_282_6
  linear_combination hr

theorem publicBatchWrapper86_f5290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 31) = a (.wire 21 35) * a (.virt 4074) := by
  have c18264 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18265 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18266 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_7
  simp only [← c18264, ← c18265, ← c18266] at e_282_7
  have hr := e_282_7
  linear_combination hr

theorem publicBatchWrapper86_f5291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 35) = a (.wire 21 35) * a (.virt 4076) := by
  have c18267 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18268 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18269 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_8
  simp only [← c18267, ← c18268, ← c18269] at e_282_8
  have hr := e_282_8
  linear_combination hr

theorem publicBatchWrapper86_f5292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 39) = a (.wire 21 35) * a (.virt 4077) := by
  have c18270 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18271 := (publicBatchWrapper86_copies570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18272 := (publicBatchWrapper86_copies571 a h).1
  have e_282_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_9
  simp only [← c18270, ← c18271, ← c18272] at e_282_9
  have hr := e_282_9
  linear_combination hr

theorem publicBatchWrapper86_f5293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 43) = a (.wire 21 35) * a (.virt 4078) := by
  have c18273 := (publicBatchWrapper86_copies571 a h).2.1
  have c18274 := (publicBatchWrapper86_copies571 a h).2.2.1
  have c18275 := (publicBatchWrapper86_copies571 a h).2.2.2.1
  have e_282_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_10
  simp only [← c18273, ← c18274, ← c18275] at e_282_10
  have hr := e_282_10
  linear_combination hr

theorem publicBatchWrapper86_f5294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 47) = a (.wire 21 35) * a (.virt 4079) := by
  have c18276 := (publicBatchWrapper86_copies571 a h).2.2.2.2.1
  have c18277 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.1
  have c18278 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.1
  have e_282_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_11
  simp only [← c18276, ← c18277, ← c18278] at e_282_11
  have hr := e_282_11
  linear_combination hr

theorem publicBatchWrapper86_f5295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 51) = a (.wire 21 35) * a (.virt 4081) := by
  have c18279 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.1
  have c18280 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.1
  have c18281 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.1
  have e_282_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_12
  simp only [← c18279, ← c18280, ← c18281] at e_282_12
  have hr := e_282_12
  linear_combination hr

theorem publicBatchWrapper86_f5296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 55) = a (.wire 21 35) * a (.virt 4082) := by
  have c18282 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18283 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18284 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_13
  simp only [← c18282, ← c18283, ← c18284] at e_282_13
  have hr := e_282_13
  linear_combination hr

theorem publicBatchWrapper86_f5297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 59) = a (.wire 21 35) * a (.virt 4083) := by
  have c18285 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18286 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18287 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_14
  simp only [← c18285, ← c18286, ← c18287] at e_282_14
  have hr := e_282_14
  linear_combination hr

theorem publicBatchWrapper86_f5298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 63) = a (.wire 21 35) * a (.virt 4084) := by
  have c18288 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18289 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18290 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_15
  simp only [← c18288, ← c18289, ← c18290] at e_282_15
  have hr := e_282_15
  linear_combination hr

theorem publicBatchWrapper86_f5299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 67) = a (.wire 21 35) * a (.virt 4086) := by
  have c18291 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18292 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18293 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_16
  simp only [← c18291, ← c18292, ← c18293] at e_282_16
  have hr := e_282_16
  linear_combination hr

theorem publicBatchWrapper86_f5300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 71) = a (.wire 21 35) * a (.virt 4087) := by
  have c18294 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18295 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18296 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_17
  simp only [← c18294, ← c18295, ← c18296] at e_282_17
  have hr := e_282_17
  linear_combination hr

theorem publicBatchWrapper86_f5301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 75) = a (.wire 21 35) * a (.virt 4088) := by
  have c18297 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18298 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18299 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_18
  simp only [← c18297, ← c18298, ← c18299] at e_282_18
  have hr := e_282_18
  linear_combination hr

theorem publicBatchWrapper86_f5302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 282 79) = a (.wire 21 35) * a (.virt 4089) := by
  have c18300 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18301 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18302 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_282_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row282 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_282_19
  simp only [← c18300, ← c18301, ← c18302] at e_282_19
  have hr := e_282_19
  linear_combination hr

theorem publicBatchWrapper86_f5303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 3) = a (.wire 21 35) * a (.virt 4091) := by
  have c18303 := (publicBatchWrapper86_copies571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18304 := (publicBatchWrapper86_copies572 a h).1
  have c18305 := (publicBatchWrapper86_copies572 a h).2.1
  have e_283_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_0
  simp only [← c18303, ← c18304, ← c18305] at e_283_0
  have hr := e_283_0
  linear_combination hr

theorem publicBatchWrapper86_f5304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 7) = a (.wire 21 35) * a (.virt 4092) := by
  have c18306 := (publicBatchWrapper86_copies572 a h).2.2.1
  have c18307 := (publicBatchWrapper86_copies572 a h).2.2.2.1
  have c18308 := (publicBatchWrapper86_copies572 a h).2.2.2.2.1
  have e_283_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_1
  simp only [← c18306, ← c18307, ← c18308] at e_283_1
  have hr := e_283_1
  linear_combination hr

theorem publicBatchWrapper86_f5305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 11) = a (.wire 21 35) * a (.virt 4093) := by
  have c18309 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.1
  have c18310 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.1
  have c18311 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.1
  have e_283_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_2
  simp only [← c18309, ← c18310, ← c18311] at e_283_2
  have hr := e_283_2
  linear_combination hr

theorem publicBatchWrapper86_f5306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 15) = a (.wire 21 35) * a (.virt 4094) := by
  have c18312 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.1
  have c18313 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.1
  have c18314 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_283_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_3
  simp only [← c18312, ← c18313, ← c18314] at e_283_3
  have hr := e_283_3
  linear_combination hr

theorem publicBatchWrapper86_f5307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 19) = a (.wire 21 35) * a (.virt 4096) := by
  have c18315 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18316 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18317 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_4
  simp only [← c18315, ← c18316, ← c18317] at e_283_4
  have hr := e_283_4
  linear_combination hr

theorem publicBatchWrapper86_f5308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 23) = a (.wire 21 35) * a (.virt 4097) := by
  have c18318 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18319 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18320 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_5
  simp only [← c18318, ← c18319, ← c18320] at e_283_5
  have hr := e_283_5
  linear_combination hr

theorem publicBatchWrapper86_f5309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 27) = a (.wire 21 35) * a (.virt 4098) := by
  have c18321 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18322 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18323 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_6
  simp only [← c18321, ← c18322, ← c18323] at e_283_6
  have hr := e_283_6
  linear_combination hr

theorem publicBatchWrapper86_f5310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 31) = a (.wire 21 35) * a (.virt 4099) := by
  have c18324 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18325 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18326 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_7
  simp only [← c18324, ← c18325, ← c18326] at e_283_7
  have hr := e_283_7
  linear_combination hr

theorem publicBatchWrapper86_f5311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 35) = a (.wire 21 35) * a (.virt 4101) := by
  have c18327 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18328 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18329 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_8
  simp only [← c18327, ← c18328, ← c18329] at e_283_8
  have hr := e_283_8
  linear_combination hr

theorem publicBatchWrapper86_f5312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 39) = a (.wire 21 35) * a (.virt 4102) := by
  have c18330 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18331 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18332 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_9
  simp only [← c18330, ← c18331, ← c18332] at e_283_9
  have hr := e_283_9
  linear_combination hr

theorem publicBatchWrapper86_f5313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 43) = a (.wire 21 35) * a (.virt 4103) := by
  have c18333 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18334 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18335 := (publicBatchWrapper86_copies572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_283_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_10
  simp only [← c18333, ← c18334, ← c18335] at e_283_10
  have hr := e_283_10
  linear_combination hr

theorem publicBatchWrapper86_f5314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 47) = a (.wire 21 35) * a (.virt 4104) := by
  have c18336 := (publicBatchWrapper86_copies573 a h).1
  have c18337 := (publicBatchWrapper86_copies573 a h).2.1
  have c18338 := (publicBatchWrapper86_copies573 a h).2.2.1
  have e_283_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_11
  simp only [← c18336, ← c18337, ← c18338] at e_283_11
  have hr := e_283_11
  linear_combination hr

theorem publicBatchWrapper86_f5315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 51) = a (.wire 21 35) * a (.virt 4106) := by
  have c18339 := (publicBatchWrapper86_copies573 a h).2.2.2.1
  have c18340 := (publicBatchWrapper86_copies573 a h).2.2.2.2.1
  have c18341 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.1
  have e_283_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_12
  simp only [← c18339, ← c18340, ← c18341] at e_283_12
  have hr := e_283_12
  linear_combination hr

theorem publicBatchWrapper86_f5316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 55) = a (.wire 21 35) * a (.virt 4107) := by
  have c18342 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.1
  have c18343 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.1
  have c18344 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.1
  have e_283_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_13
  simp only [← c18342, ← c18343, ← c18344] at e_283_13
  have hr := e_283_13
  linear_combination hr

theorem publicBatchWrapper86_f5317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 59) = a (.wire 21 35) * a (.virt 4108) := by
  have c18345 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.1
  have c18346 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18347 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_14
  simp only [← c18345, ← c18346, ← c18347] at e_283_14
  have hr := e_283_14
  linear_combination hr

theorem publicBatchWrapper86_f5318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 63) = a (.wire 21 35) * a (.virt 4109) := by
  have c18348 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18349 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18350 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_15
  simp only [← c18348, ← c18349, ← c18350] at e_283_15
  have hr := e_283_15
  linear_combination hr

theorem publicBatchWrapper86_f5319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 67) = a (.wire 21 35) * a (.virt 4111) := by
  have c18351 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18352 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18353 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_16
  simp only [← c18351, ← c18352, ← c18353] at e_283_16
  have hr := e_283_16
  linear_combination hr

theorem publicBatchWrapper86_f5320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 71) = a (.wire 21 35) * a (.virt 4112) := by
  have c18354 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18355 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18356 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_17
  simp only [← c18354, ← c18355, ← c18356] at e_283_17
  have hr := e_283_17
  linear_combination hr

theorem publicBatchWrapper86_f5321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 75) = a (.wire 21 35) * a (.virt 4113) := by
  have c18357 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18358 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18359 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_18
  simp only [← c18357, ← c18358, ← c18359] at e_283_18
  have hr := e_283_18
  linear_combination hr

theorem publicBatchWrapper86_f5322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 283 79) = a (.wire 21 35) * a (.virt 4114) := by
  have c18360 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18361 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18362 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_283_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row283 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_283_19
  simp only [← c18360, ← c18361, ← c18362] at e_283_19
  have hr := e_283_19
  linear_combination hr

theorem publicBatchWrapper86_f5323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 3) = a (.wire 21 35) * a (.virt 4116) := by
  have c18363 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18364 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18365 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_0
  simp only [← c18363, ← c18364, ← c18365] at e_284_0
  have hr := e_284_0
  linear_combination hr

theorem publicBatchWrapper86_f5324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 7) = a (.wire 21 35) * a (.virt 4117) := by
  have c18366 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18367 := (publicBatchWrapper86_copies573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18368 := (publicBatchWrapper86_copies574 a h).1
  have e_284_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_1
  simp only [← c18366, ← c18367, ← c18368] at e_284_1
  have hr := e_284_1
  linear_combination hr

theorem publicBatchWrapper86_f5325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 11) = a (.wire 21 35) * a (.virt 4118) := by
  have c18369 := (publicBatchWrapper86_copies574 a h).2.1
  have c18370 := (publicBatchWrapper86_copies574 a h).2.2.1
  have c18371 := (publicBatchWrapper86_copies574 a h).2.2.2.1
  have e_284_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_2
  simp only [← c18369, ← c18370, ← c18371] at e_284_2
  have hr := e_284_2
  linear_combination hr

theorem publicBatchWrapper86_f5326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 15) = a (.wire 21 35) * a (.virt 4119) := by
  have c18372 := (publicBatchWrapper86_copies574 a h).2.2.2.2.1
  have c18373 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.1
  have c18374 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.1
  have e_284_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_3
  simp only [← c18372, ← c18373, ← c18374] at e_284_3
  have hr := e_284_3
  linear_combination hr

theorem publicBatchWrapper86_f5327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 19) = a (.wire 21 35) * a (.virt 4121) := by
  have c18375 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.1
  have c18376 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.1
  have c18377 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.1
  have e_284_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_4
  simp only [← c18375, ← c18376, ← c18377] at e_284_4
  have hr := e_284_4
  linear_combination hr

theorem publicBatchWrapper86_f5328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 23) = a (.wire 21 35) * a (.virt 4122) := by
  have c18378 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18379 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18380 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_5
  simp only [← c18378, ← c18379, ← c18380] at e_284_5
  have hr := e_284_5
  linear_combination hr

theorem publicBatchWrapper86_f5329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 27) = a (.wire 21 35) * a (.virt 4123) := by
  have c18381 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18382 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18383 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_6
  simp only [← c18381, ← c18382, ← c18383] at e_284_6
  have hr := e_284_6
  linear_combination hr

theorem publicBatchWrapper86_f5330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 31) = a (.wire 21 35) * a (.virt 4124) := by
  have c18384 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18385 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18386 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_7
  simp only [← c18384, ← c18385, ← c18386] at e_284_7
  have hr := e_284_7
  linear_combination hr

theorem publicBatchWrapper86_f5331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 35) = a (.wire 21 35) * a (.virt 4126) := by
  have c18387 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18388 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18389 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_8
  simp only [← c18387, ← c18388, ← c18389] at e_284_8
  have hr := e_284_8
  linear_combination hr

theorem publicBatchWrapper86_f5332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 39) = a (.wire 21 35) * a (.virt 4127) := by
  have c18390 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18391 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18392 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_9
  simp only [← c18390, ← c18391, ← c18392] at e_284_9
  have hr := e_284_9
  linear_combination hr

theorem publicBatchWrapper86_f5333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 43) = a (.wire 21 35) * a (.virt 4128) := by
  have c18393 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18394 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18395 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_10
  simp only [← c18393, ← c18394, ← c18395] at e_284_10
  have hr := e_284_10
  linear_combination hr

theorem publicBatchWrapper86_f5334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 47) = a (.wire 21 35) * a (.virt 4129) := by
  have c18396 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18397 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18398 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_11
  simp only [← c18396, ← c18397, ← c18398] at e_284_11
  have hr := e_284_11
  linear_combination hr

theorem publicBatchWrapper86_f5335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 51) = a (.wire 21 35) * a (.virt 4131) := by
  have c18399 := (publicBatchWrapper86_copies574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18400 := (publicBatchWrapper86_copies575 a h).1
  have c18401 := (publicBatchWrapper86_copies575 a h).2.1
  have e_284_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_12
  simp only [← c18399, ← c18400, ← c18401] at e_284_12
  have hr := e_284_12
  linear_combination hr

theorem publicBatchWrapper86_f5336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 55) = a (.wire 21 35) * a (.virt 4132) := by
  have c18402 := (publicBatchWrapper86_copies575 a h).2.2.1
  have c18403 := (publicBatchWrapper86_copies575 a h).2.2.2.1
  have c18404 := (publicBatchWrapper86_copies575 a h).2.2.2.2.1
  have e_284_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_13
  simp only [← c18402, ← c18403, ← c18404] at e_284_13
  have hr := e_284_13
  linear_combination hr

theorem publicBatchWrapper86_f5337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 59) = a (.wire 21 35) * a (.virt 4133) := by
  have c18405 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.1
  have c18406 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.1
  have c18407 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.1
  have e_284_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_14
  simp only [← c18405, ← c18406, ← c18407] at e_284_14
  have hr := e_284_14
  linear_combination hr

theorem publicBatchWrapper86_f5338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 63) = a (.wire 21 35) * a (.virt 4134) := by
  have c18408 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.1
  have c18409 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.1
  have c18410 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_284_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_15
  simp only [← c18408, ← c18409, ← c18410] at e_284_15
  have hr := e_284_15
  linear_combination hr

theorem publicBatchWrapper86_f5339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 67) = a (.wire 21 35) * a (.virt 4136) := by
  have c18411 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18412 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18413 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_16
  simp only [← c18411, ← c18412, ← c18413] at e_284_16
  have hr := e_284_16
  linear_combination hr

theorem publicBatchWrapper86_f5340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 71) = a (.wire 21 35) * a (.virt 4137) := by
  have c18414 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18415 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18416 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_17
  simp only [← c18414, ← c18415, ← c18416] at e_284_17
  have hr := e_284_17
  linear_combination hr

theorem publicBatchWrapper86_f5341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 75) = a (.wire 21 35) * a (.virt 4138) := by
  have c18417 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18418 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18419 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_18
  simp only [← c18417, ← c18418, ← c18419] at e_284_18
  have hr := e_284_18
  linear_combination hr

theorem publicBatchWrapper86_f5342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 284 79) = a (.wire 21 35) * a (.virt 4139) := by
  have c18420 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18421 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18422 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_284_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row284 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_284_19
  simp only [← c18420, ← c18421, ← c18422] at e_284_19
  have hr := e_284_19
  linear_combination hr

theorem publicBatchWrapper86_f5343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 3) = a (.wire 21 35) * a (.virt 4141) := by
  have c18423 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18424 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18425 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_0
  simp only [← c18423, ← c18424, ← c18425] at e_285_0
  have hr := e_285_0
  linear_combination hr

theorem publicBatchWrapper86_f5344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 7) = a (.wire 21 35) * a (.virt 4142) := by
  have c18426 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18427 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18428 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_1
  simp only [← c18426, ← c18427, ← c18428] at e_285_1
  have hr := e_285_1
  linear_combination hr

theorem publicBatchWrapper86_f5345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 11) = a (.wire 21 35) * a (.virt 4143) := by
  have c18429 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18430 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18431 := (publicBatchWrapper86_copies575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_285_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_2
  simp only [← c18429, ← c18430, ← c18431] at e_285_2
  have hr := e_285_2
  linear_combination hr

theorem publicBatchWrapper86_f5346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 15) = a (.wire 21 35) * a (.virt 4144) := by
  have c18432 := (publicBatchWrapper86_copies576 a h).1
  have c18433 := (publicBatchWrapper86_copies576 a h).2.1
  have c18434 := (publicBatchWrapper86_copies576 a h).2.2.1
  have e_285_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_3
  simp only [← c18432, ← c18433, ← c18434] at e_285_3
  have hr := e_285_3
  linear_combination hr

theorem publicBatchWrapper86_f5347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 19) = a (.wire 21 35) * a (.virt 4146) := by
  have c18435 := (publicBatchWrapper86_copies576 a h).2.2.2.1
  have c18436 := (publicBatchWrapper86_copies576 a h).2.2.2.2.1
  have c18437 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.1
  have e_285_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_4
  simp only [← c18435, ← c18436, ← c18437] at e_285_4
  have hr := e_285_4
  linear_combination hr

theorem publicBatchWrapper86_f5348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 23) = a (.wire 21 35) * a (.virt 4147) := by
  have c18438 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.1
  have c18439 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.1
  have c18440 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.1
  have e_285_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_5
  simp only [← c18438, ← c18439, ← c18440] at e_285_5
  have hr := e_285_5
  linear_combination hr

theorem publicBatchWrapper86_f5349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 27) = a (.wire 21 35) * a (.virt 4148) := by
  have c18441 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.1
  have c18442 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18443 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_6
  simp only [← c18441, ← c18442, ← c18443] at e_285_6
  have hr := e_285_6
  linear_combination hr

theorem publicBatchWrapper86_f5350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 31) = a (.wire 21 35) * a (.virt 4149) := by
  have c18444 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18445 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18446 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_7
  simp only [← c18444, ← c18445, ← c18446] at e_285_7
  have hr := e_285_7
  linear_combination hr

theorem publicBatchWrapper86_f5351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 35) = a (.wire 21 35) * a (.virt 4151) := by
  have c18447 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18448 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18449 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_8
  simp only [← c18447, ← c18448, ← c18449] at e_285_8
  have hr := e_285_8
  linear_combination hr

theorem publicBatchWrapper86_f5352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 39) = a (.wire 21 35) * a (.virt 4152) := by
  have c18450 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18451 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18452 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_9
  simp only [← c18450, ← c18451, ← c18452] at e_285_9
  have hr := e_285_9
  linear_combination hr

theorem publicBatchWrapper86_f5353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 43) = a (.wire 21 35) * a (.virt 4153) := by
  have c18453 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18454 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18455 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_10
  simp only [← c18453, ← c18454, ← c18455] at e_285_10
  have hr := e_285_10
  linear_combination hr

theorem publicBatchWrapper86_f5354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 47) = a (.wire 21 35) * a (.virt 4154) := by
  have c18456 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18457 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18458 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_11
  simp only [← c18456, ← c18457, ← c18458] at e_285_11
  have hr := e_285_11
  linear_combination hr

theorem publicBatchWrapper86_f5355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 51) = a (.wire 21 35) * a (.virt 4156) := by
  have c18459 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18460 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18461 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_12
  simp only [← c18459, ← c18460, ← c18461] at e_285_12
  have hr := e_285_12
  linear_combination hr

theorem publicBatchWrapper86_f5356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 55) = a (.wire 21 35) * a (.virt 4157) := by
  have c18462 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18463 := (publicBatchWrapper86_copies576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18464 := (publicBatchWrapper86_copies577 a h).1
  have e_285_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_13
  simp only [← c18462, ← c18463, ← c18464] at e_285_13
  have hr := e_285_13
  linear_combination hr

theorem publicBatchWrapper86_f5357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 59) = a (.wire 21 35) * a (.virt 4158) := by
  have c18465 := (publicBatchWrapper86_copies577 a h).2.1
  have c18466 := (publicBatchWrapper86_copies577 a h).2.2.1
  have c18467 := (publicBatchWrapper86_copies577 a h).2.2.2.1
  have e_285_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_14
  simp only [← c18465, ← c18466, ← c18467] at e_285_14
  have hr := e_285_14
  linear_combination hr

theorem publicBatchWrapper86_f5358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 63) = a (.wire 21 35) * a (.virt 4159) := by
  have c18468 := (publicBatchWrapper86_copies577 a h).2.2.2.2.1
  have c18469 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.1
  have c18470 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.1
  have e_285_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_15
  simp only [← c18468, ← c18469, ← c18470] at e_285_15
  have hr := e_285_15
  linear_combination hr

theorem publicBatchWrapper86_f5359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 67) = a (.wire 21 35) * a (.virt 4161) := by
  have c18471 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.1
  have c18472 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.1
  have c18473 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.1
  have e_285_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_16
  simp only [← c18471, ← c18472, ← c18473] at e_285_16
  have hr := e_285_16
  linear_combination hr

theorem publicBatchWrapper86_f5360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 71) = a (.wire 21 35) * a (.virt 4162) := by
  have c18474 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18475 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18476 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_17
  simp only [← c18474, ← c18475, ← c18476] at e_285_17
  have hr := e_285_17
  linear_combination hr

theorem publicBatchWrapper86_f5361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 75) = a (.wire 21 35) * a (.virt 4163) := by
  have c18477 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18478 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18479 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_18
  simp only [← c18477, ← c18478, ← c18479] at e_285_18
  have hr := e_285_18
  linear_combination hr

theorem publicBatchWrapper86_f5362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 285 79) = a (.wire 21 35) * a (.virt 4164) := by
  have c18480 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18481 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18482 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_285_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row285 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_285_19
  simp only [← c18480, ← c18481, ← c18482] at e_285_19
  have hr := e_285_19
  linear_combination hr

theorem publicBatchWrapper86_f5363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 3) = a (.wire 21 35) * a (.virt 4166) := by
  have c18483 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18484 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18485 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_0
  simp only [← c18483, ← c18484, ← c18485] at e_286_0
  have hr := e_286_0
  linear_combination hr

theorem publicBatchWrapper86_f5364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 7) = a (.wire 21 35) * a (.virt 4167) := by
  have c18486 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18487 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18488 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_1
  simp only [← c18486, ← c18487, ← c18488] at e_286_1
  have hr := e_286_1
  linear_combination hr

theorem publicBatchWrapper86_f5365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 11) = a (.wire 21 35) * a (.virt 4168) := by
  have c18489 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18490 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18491 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_2
  simp only [← c18489, ← c18490, ← c18491] at e_286_2
  have hr := e_286_2
  linear_combination hr

theorem publicBatchWrapper86_f5366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 15) = a (.wire 21 35) * a (.virt 4169) := by
  have c18492 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18493 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18494 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_3
  simp only [← c18492, ← c18493, ← c18494] at e_286_3
  have hr := e_286_3
  linear_combination hr

theorem publicBatchWrapper86_f5367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 19) = a (.wire 21 71) * a (.virt 4211) := by
  have c18495 := (publicBatchWrapper86_copies577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18496 := (publicBatchWrapper86_copies578 a h).1
  have c18497 := (publicBatchWrapper86_copies578 a h).2.1
  have e_286_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_4
  simp only [← c18495, ← c18496, ← c18497] at e_286_4
  have hr := e_286_4
  linear_combination hr

theorem publicBatchWrapper86_f5368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 23) = a (.wire 21 71) * a (.virt 4212) := by
  have c18498 := (publicBatchWrapper86_copies578 a h).2.2.1
  have c18499 := (publicBatchWrapper86_copies578 a h).2.2.2.1
  have c18500 := (publicBatchWrapper86_copies578 a h).2.2.2.2.1
  have e_286_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_5
  simp only [← c18498, ← c18499, ← c18500] at e_286_5
  have hr := e_286_5
  linear_combination hr

theorem publicBatchWrapper86_f5369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 27) = a (.wire 21 71) * a (.virt 4213) := by
  have c18501 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.1
  have c18502 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.1
  have c18503 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.1
  have e_286_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_6
  simp only [← c18501, ← c18502, ← c18503] at e_286_6
  have hr := e_286_6
  linear_combination hr

theorem publicBatchWrapper86_f5370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 31) = a (.wire 21 71) * a (.virt 4214) := by
  have c18504 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.1
  have c18505 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.1
  have c18506 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_286_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_7
  simp only [← c18504, ← c18505, ← c18506] at e_286_7
  have hr := e_286_7
  linear_combination hr

theorem publicBatchWrapper86_f5371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 35) = a (.wire 21 71) * a (.virt 4216) := by
  have c18507 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18508 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18509 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_8
  simp only [← c18507, ← c18508, ← c18509] at e_286_8
  have hr := e_286_8
  linear_combination hr

theorem publicBatchWrapper86_f5372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 39) = a (.wire 21 71) * a (.virt 4217) := by
  have c18510 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18511 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18512 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_9
  simp only [← c18510, ← c18511, ← c18512] at e_286_9
  have hr := e_286_9
  linear_combination hr

theorem publicBatchWrapper86_f5373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 43) = a (.wire 21 71) * a (.virt 4218) := by
  have c18513 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18514 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18515 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_10
  simp only [← c18513, ← c18514, ← c18515] at e_286_10
  have hr := e_286_10
  linear_combination hr

theorem publicBatchWrapper86_f5374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 47) = a (.wire 21 71) * a (.virt 4219) := by
  have c18516 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18517 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18518 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_11
  simp only [← c18516, ← c18517, ← c18518] at e_286_11
  have hr := e_286_11
  linear_combination hr

theorem publicBatchWrapper86_f5375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 51) = a (.wire 21 71) * a (.virt 4221) := by
  have c18519 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18520 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18521 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_12
  simp only [← c18519, ← c18520, ← c18521] at e_286_12
  have hr := e_286_12
  linear_combination hr

theorem publicBatchWrapper86_f5376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 55) = a (.wire 21 71) * a (.virt 4222) := by
  have c18522 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18523 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18524 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_13
  simp only [← c18522, ← c18523, ← c18524] at e_286_13
  have hr := e_286_13
  linear_combination hr

theorem publicBatchWrapper86_f5377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 59) = a (.wire 21 71) * a (.virt 4223) := by
  have c18525 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18526 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18527 := (publicBatchWrapper86_copies578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_286_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_14
  simp only [← c18525, ← c18526, ← c18527] at e_286_14
  have hr := e_286_14
  linear_combination hr

theorem publicBatchWrapper86_f5378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 63) = a (.wire 21 71) * a (.virt 4224) := by
  have c18528 := (publicBatchWrapper86_copies579 a h).1
  have c18529 := (publicBatchWrapper86_copies579 a h).2.1
  have c18530 := (publicBatchWrapper86_copies579 a h).2.2.1
  have e_286_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_15
  simp only [← c18528, ← c18529, ← c18530] at e_286_15
  have hr := e_286_15
  linear_combination hr

theorem publicBatchWrapper86_f5379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 67) = a (.wire 21 71) * a (.virt 4226) := by
  have c18531 := (publicBatchWrapper86_copies579 a h).2.2.2.1
  have c18532 := (publicBatchWrapper86_copies579 a h).2.2.2.2.1
  have c18533 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.1
  have e_286_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_16
  simp only [← c18531, ← c18532, ← c18533] at e_286_16
  have hr := e_286_16
  linear_combination hr

theorem publicBatchWrapper86_f5380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 71) = a (.wire 21 71) * a (.virt 4227) := by
  have c18534 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.1
  have c18535 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.1
  have c18536 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.1
  have e_286_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_17
  simp only [← c18534, ← c18535, ← c18536] at e_286_17
  have hr := e_286_17
  linear_combination hr

theorem publicBatchWrapper86_f5381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 75) = a (.wire 21 71) * a (.virt 4228) := by
  have c18537 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.1
  have c18538 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18539 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_18
  simp only [← c18537, ← c18538, ← c18539] at e_286_18
  have hr := e_286_18
  linear_combination hr

theorem publicBatchWrapper86_f5382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 286 79) = a (.wire 21 71) * a (.virt 4229) := by
  have c18540 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18541 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18542 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_286_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row286 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_286_19
  simp only [← c18540, ← c18541, ← c18542] at e_286_19
  have hr := e_286_19
  linear_combination hr

theorem publicBatchWrapper86_f5383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 3) = a (.wire 21 71) * a (.virt 4231) := by
  have c18543 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18544 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18545 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_0
  simp only [← c18543, ← c18544, ← c18545] at e_287_0
  have hr := e_287_0
  linear_combination hr

theorem publicBatchWrapper86_f5384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 7) = a (.wire 21 71) * a (.virt 4232) := by
  have c18546 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18547 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18548 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_1
  simp only [← c18546, ← c18547, ← c18548] at e_287_1
  have hr := e_287_1
  linear_combination hr

theorem publicBatchWrapper86_f5385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 11) = a (.wire 21 71) * a (.virt 4233) := by
  have c18549 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18550 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18551 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_2
  simp only [← c18549, ← c18550, ← c18551] at e_287_2
  have hr := e_287_2
  linear_combination hr

theorem publicBatchWrapper86_f5386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 15) = a (.wire 21 71) * a (.virt 4234) := by
  have c18552 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18553 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18554 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_3
  simp only [← c18552, ← c18553, ← c18554] at e_287_3
  have hr := e_287_3
  linear_combination hr

theorem publicBatchWrapper86_f5387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 19) = a (.wire 21 71) * a (.virt 4236) := by
  have c18555 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18556 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18557 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_4
  simp only [← c18555, ← c18556, ← c18557] at e_287_4
  have hr := e_287_4
  linear_combination hr

theorem publicBatchWrapper86_f5388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 23) = a (.wire 21 71) * a (.virt 4237) := by
  have c18558 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18559 := (publicBatchWrapper86_copies579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18560 := (publicBatchWrapper86_copies580 a h).1
  have e_287_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_5
  simp only [← c18558, ← c18559, ← c18560] at e_287_5
  have hr := e_287_5
  linear_combination hr

theorem publicBatchWrapper86_f5389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 27) = a (.wire 21 71) * a (.virt 4238) := by
  have c18561 := (publicBatchWrapper86_copies580 a h).2.1
  have c18562 := (publicBatchWrapper86_copies580 a h).2.2.1
  have c18563 := (publicBatchWrapper86_copies580 a h).2.2.2.1
  have e_287_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_6
  simp only [← c18561, ← c18562, ← c18563] at e_287_6
  have hr := e_287_6
  linear_combination hr

theorem publicBatchWrapper86_f5390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 31) = a (.wire 21 71) * a (.virt 4239) := by
  have c18564 := (publicBatchWrapper86_copies580 a h).2.2.2.2.1
  have c18565 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.1
  have c18566 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.1
  have e_287_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_7
  simp only [← c18564, ← c18565, ← c18566] at e_287_7
  have hr := e_287_7
  linear_combination hr

theorem publicBatchWrapper86_f5391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 35) = a (.wire 21 71) * a (.virt 4241) := by
  have c18567 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.1
  have c18568 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.1
  have c18569 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.1
  have e_287_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_8
  simp only [← c18567, ← c18568, ← c18569] at e_287_8
  have hr := e_287_8
  linear_combination hr

theorem publicBatchWrapper86_f5392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 39) = a (.wire 21 71) * a (.virt 4242) := by
  have c18570 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18571 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18572 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_9
  simp only [← c18570, ← c18571, ← c18572] at e_287_9
  have hr := e_287_9
  linear_combination hr

theorem publicBatchWrapper86_f5393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 43) = a (.wire 21 71) * a (.virt 4243) := by
  have c18573 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18574 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18575 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_10
  simp only [← c18573, ← c18574, ← c18575] at e_287_10
  have hr := e_287_10
  linear_combination hr

theorem publicBatchWrapper86_f5394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 47) = a (.wire 21 71) * a (.virt 4244) := by
  have c18576 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18577 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18578 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_11
  simp only [← c18576, ← c18577, ← c18578] at e_287_11
  have hr := e_287_11
  linear_combination hr

theorem publicBatchWrapper86_f5395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 51) = a (.wire 21 71) * a (.virt 4246) := by
  have c18579 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18580 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18581 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_12
  simp only [← c18579, ← c18580, ← c18581] at e_287_12
  have hr := e_287_12
  linear_combination hr

theorem publicBatchWrapper86_f5396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 55) = a (.wire 21 71) * a (.virt 4247) := by
  have c18582 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18583 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18584 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_13
  simp only [← c18582, ← c18583, ← c18584] at e_287_13
  have hr := e_287_13
  linear_combination hr

theorem publicBatchWrapper86_f5397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 59) = a (.wire 21 71) * a (.virt 4248) := by
  have c18585 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18586 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18587 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_14
  simp only [← c18585, ← c18586, ← c18587] at e_287_14
  have hr := e_287_14
  linear_combination hr

theorem publicBatchWrapper86_f5398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 63) = a (.wire 21 71) * a (.virt 4249) := by
  have c18588 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18589 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18590 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_287_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_15
  simp only [← c18588, ← c18589, ← c18590] at e_287_15
  have hr := e_287_15
  linear_combination hr

theorem publicBatchWrapper86_f5399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 67) = a (.wire 21 71) * a (.virt 4251) := by
  have c18591 := (publicBatchWrapper86_copies580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18592 := (publicBatchWrapper86_copies581 a h).1
  have c18593 := (publicBatchWrapper86_copies581 a h).2.1
  have e_287_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_16
  simp only [← c18591, ← c18592, ← c18593] at e_287_16
  have hr := e_287_16
  linear_combination hr

theorem publicBatchWrapper86_f5400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 71) = a (.wire 21 71) * a (.virt 4252) := by
  have c18594 := (publicBatchWrapper86_copies581 a h).2.2.1
  have c18595 := (publicBatchWrapper86_copies581 a h).2.2.2.1
  have c18596 := (publicBatchWrapper86_copies581 a h).2.2.2.2.1
  have e_287_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_17
  simp only [← c18594, ← c18595, ← c18596] at e_287_17
  have hr := e_287_17
  linear_combination hr

theorem publicBatchWrapper86_f5401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 75) = a (.wire 21 71) * a (.virt 4253) := by
  have c18597 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.1
  have c18598 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.1
  have c18599 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.1
  have e_287_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_18
  simp only [← c18597, ← c18598, ← c18599] at e_287_18
  have hr := e_287_18
  linear_combination hr

theorem publicBatchWrapper86_f5402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 287 79) = a (.wire 21 71) * a (.virt 4254) := by
  have c18600 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.1
  have c18601 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.1
  have c18602 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_287_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row287 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_287_19
  simp only [← c18600, ← c18601, ← c18602] at e_287_19
  have hr := e_287_19
  linear_combination hr

theorem publicBatchWrapper86_f5403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 3) = a (.wire 21 71) * a (.virt 4256) := by
  have c18603 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18604 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18605 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_0
  simp only [← c18603, ← c18604, ← c18605] at e_288_0
  have hr := e_288_0
  linear_combination hr

theorem publicBatchWrapper86_f5404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 7) = a (.wire 21 71) * a (.virt 4257) := by
  have c18606 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18607 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18608 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_1
  simp only [← c18606, ← c18607, ← c18608] at e_288_1
  have hr := e_288_1
  linear_combination hr

theorem publicBatchWrapper86_f5405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 11) = a (.wire 21 71) * a (.virt 4258) := by
  have c18609 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18610 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18611 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_2
  simp only [← c18609, ← c18610, ← c18611] at e_288_2
  have hr := e_288_2
  linear_combination hr

theorem publicBatchWrapper86_f5406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 15) = a (.wire 21 71) * a (.virt 4259) := by
  have c18612 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18613 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18614 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_3
  simp only [← c18612, ← c18613, ← c18614] at e_288_3
  have hr := e_288_3
  linear_combination hr

theorem publicBatchWrapper86_f5407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 19) = a (.wire 21 71) * a (.virt 4261) := by
  have c18615 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18616 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18617 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_4
  simp only [← c18615, ← c18616, ← c18617] at e_288_4
  have hr := e_288_4
  linear_combination hr

theorem publicBatchWrapper86_f5408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 23) = a (.wire 21 71) * a (.virt 4262) := by
  have c18618 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18619 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18620 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_5
  simp only [← c18618, ← c18619, ← c18620] at e_288_5
  have hr := e_288_5
  linear_combination hr

theorem publicBatchWrapper86_f5409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 27) = a (.wire 21 71) * a (.virt 4263) := by
  have c18621 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18622 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18623 := (publicBatchWrapper86_copies581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_288_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_6
  simp only [← c18621, ← c18622, ← c18623] at e_288_6
  have hr := e_288_6
  linear_combination hr

theorem publicBatchWrapper86_f5410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 31) = a (.wire 21 71) * a (.virt 4264) := by
  have c18624 := (publicBatchWrapper86_copies582 a h).1
  have c18625 := (publicBatchWrapper86_copies582 a h).2.1
  have c18626 := (publicBatchWrapper86_copies582 a h).2.2.1
  have e_288_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_7
  simp only [← c18624, ← c18625, ← c18626] at e_288_7
  have hr := e_288_7
  linear_combination hr

theorem publicBatchWrapper86_f5411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 35) = a (.wire 21 71) * a (.virt 4266) := by
  have c18627 := (publicBatchWrapper86_copies582 a h).2.2.2.1
  have c18628 := (publicBatchWrapper86_copies582 a h).2.2.2.2.1
  have c18629 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.1
  have e_288_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_8
  simp only [← c18627, ← c18628, ← c18629] at e_288_8
  have hr := e_288_8
  linear_combination hr

theorem publicBatchWrapper86_f5412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 39) = a (.wire 21 71) * a (.virt 4267) := by
  have c18630 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.1
  have c18631 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.1
  have c18632 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.1
  have e_288_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_9
  simp only [← c18630, ← c18631, ← c18632] at e_288_9
  have hr := e_288_9
  linear_combination hr

theorem publicBatchWrapper86_f5413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 43) = a (.wire 21 71) * a (.virt 4268) := by
  have c18633 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.1
  have c18634 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18635 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_10
  simp only [← c18633, ← c18634, ← c18635] at e_288_10
  have hr := e_288_10
  linear_combination hr

theorem publicBatchWrapper86_f5414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 47) = a (.wire 21 71) * a (.virt 4269) := by
  have c18636 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18637 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18638 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_11
  simp only [← c18636, ← c18637, ← c18638] at e_288_11
  have hr := e_288_11
  linear_combination hr

theorem publicBatchWrapper86_f5415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 51) = a (.wire 21 71) * a (.virt 4271) := by
  have c18639 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18640 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18641 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_12
  simp only [← c18639, ← c18640, ← c18641] at e_288_12
  have hr := e_288_12
  linear_combination hr

theorem publicBatchWrapper86_f5416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 55) = a (.wire 21 71) * a (.virt 4272) := by
  have c18642 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18643 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18644 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_13
  simp only [← c18642, ← c18643, ← c18644] at e_288_13
  have hr := e_288_13
  linear_combination hr

theorem publicBatchWrapper86_f5417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 59) = a (.wire 21 71) * a (.virt 4273) := by
  have c18645 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18646 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18647 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_14
  simp only [← c18645, ← c18646, ← c18647] at e_288_14
  have hr := e_288_14
  linear_combination hr

theorem publicBatchWrapper86_f5418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 63) = a (.wire 21 71) * a (.virt 4274) := by
  have c18648 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18649 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18650 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_15
  simp only [← c18648, ← c18649, ← c18650] at e_288_15
  have hr := e_288_15
  linear_combination hr

theorem publicBatchWrapper86_f5419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 67) = a (.wire 21 71) * a (.virt 4276) := by
  have c18651 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18652 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18653 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_288_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_16
  simp only [← c18651, ← c18652, ← c18653] at e_288_16
  have hr := e_288_16
  linear_combination hr

theorem publicBatchWrapper86_f5420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 71) = a (.wire 21 71) * a (.virt 4277) := by
  have c18654 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18655 := (publicBatchWrapper86_copies582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18656 := (publicBatchWrapper86_copies583 a h).1
  have e_288_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_17
  simp only [← c18654, ← c18655, ← c18656] at e_288_17
  have hr := e_288_17
  linear_combination hr

theorem publicBatchWrapper86_f5421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 75) = a (.wire 21 71) * a (.virt 4278) := by
  have c18657 := (publicBatchWrapper86_copies583 a h).2.1
  have c18658 := (publicBatchWrapper86_copies583 a h).2.2.1
  have c18659 := (publicBatchWrapper86_copies583 a h).2.2.2.1
  have e_288_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_18
  simp only [← c18657, ← c18658, ← c18659] at e_288_18
  have hr := e_288_18
  linear_combination hr

theorem publicBatchWrapper86_f5422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 288 79) = a (.wire 21 71) * a (.virt 4279) := by
  have c18660 := (publicBatchWrapper86_copies583 a h).2.2.2.2.1
  have c18661 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.1
  have c18662 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.1
  have e_288_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row288 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_288_19
  simp only [← c18660, ← c18661, ← c18662] at e_288_19
  have hr := e_288_19
  linear_combination hr

theorem publicBatchWrapper86_f5423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 3) = a (.wire 21 71) * a (.virt 4281) := by
  have c18663 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.1
  have c18664 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.1
  have c18665 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.1
  have e_289_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_0
  simp only [← c18663, ← c18664, ← c18665] at e_289_0
  have hr := e_289_0
  linear_combination hr

theorem publicBatchWrapper86_f5424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 7) = a (.wire 21 71) * a (.virt 4282) := by
  have c18666 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18667 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18668 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_1
  simp only [← c18666, ← c18667, ← c18668] at e_289_1
  have hr := e_289_1
  linear_combination hr

theorem publicBatchWrapper86_f5425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 11) = a (.wire 21 71) * a (.virt 4283) := by
  have c18669 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18670 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18671 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_2
  simp only [← c18669, ← c18670, ← c18671] at e_289_2
  have hr := e_289_2
  linear_combination hr

theorem publicBatchWrapper86_f5426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 15) = a (.wire 21 71) * a (.virt 4284) := by
  have c18672 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18673 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18674 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_3
  simp only [← c18672, ← c18673, ← c18674] at e_289_3
  have hr := e_289_3
  linear_combination hr

theorem publicBatchWrapper86_f5427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 19) = a (.wire 21 71) * a (.virt 4286) := by
  have c18675 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18676 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18677 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_4
  simp only [← c18675, ← c18676, ← c18677] at e_289_4
  have hr := e_289_4
  linear_combination hr

theorem publicBatchWrapper86_f5428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 23) = a (.wire 21 71) * a (.virt 4287) := by
  have c18678 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18679 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18680 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_5
  simp only [← c18678, ← c18679, ← c18680] at e_289_5
  have hr := e_289_5
  linear_combination hr

theorem publicBatchWrapper86_f5429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 27) = a (.wire 21 71) * a (.virt 4288) := by
  have c18681 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18682 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18683 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_6
  simp only [← c18681, ← c18682, ← c18683] at e_289_6
  have hr := e_289_6
  linear_combination hr

theorem publicBatchWrapper86_f5430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 31) = a (.wire 21 71) * a (.virt 4289) := by
  have c18684 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18685 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18686 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_7
  simp only [← c18684, ← c18685, ← c18686] at e_289_7
  have hr := e_289_7
  linear_combination hr

theorem publicBatchWrapper86_f5431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 35) = a (.wire 21 71) * a (.virt 4291) := by
  have c18687 := (publicBatchWrapper86_copies583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18688 := (publicBatchWrapper86_copies584 a h).1
  have c18689 := (publicBatchWrapper86_copies584 a h).2.1
  have e_289_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_8
  simp only [← c18687, ← c18688, ← c18689] at e_289_8
  have hr := e_289_8
  linear_combination hr

theorem publicBatchWrapper86_f5432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 39) = a (.wire 21 71) * a (.virt 4292) := by
  have c18690 := (publicBatchWrapper86_copies584 a h).2.2.1
  have c18691 := (publicBatchWrapper86_copies584 a h).2.2.2.1
  have c18692 := (publicBatchWrapper86_copies584 a h).2.2.2.2.1
  have e_289_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_9
  simp only [← c18690, ← c18691, ← c18692] at e_289_9
  have hr := e_289_9
  linear_combination hr

theorem publicBatchWrapper86_f5433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 43) = a (.wire 21 71) * a (.virt 4293) := by
  have c18693 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.1
  have c18694 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.1
  have c18695 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.1
  have e_289_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_10
  simp only [← c18693, ← c18694, ← c18695] at e_289_10
  have hr := e_289_10
  linear_combination hr

theorem publicBatchWrapper86_f5434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 47) = a (.wire 21 71) * a (.virt 4294) := by
  have c18696 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.1
  have c18697 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.1
  have c18698 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_289_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_11
  simp only [← c18696, ← c18697, ← c18698] at e_289_11
  have hr := e_289_11
  linear_combination hr

theorem publicBatchWrapper86_f5435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 51) = a (.wire 21 71) * a (.virt 4296) := by
  have c18699 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18700 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18701 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_12
  simp only [← c18699, ← c18700, ← c18701] at e_289_12
  have hr := e_289_12
  linear_combination hr

theorem publicBatchWrapper86_f5436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 55) = a (.wire 21 71) * a (.virt 4297) := by
  have c18702 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18703 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18704 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_13
  simp only [← c18702, ← c18703, ← c18704] at e_289_13
  have hr := e_289_13
  linear_combination hr

theorem publicBatchWrapper86_f5437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 59) = a (.wire 21 71) * a (.virt 4298) := by
  have c18705 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18706 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18707 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_14
  simp only [← c18705, ← c18706, ← c18707] at e_289_14
  have hr := e_289_14
  linear_combination hr

theorem publicBatchWrapper86_f5438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 63) = a (.wire 21 71) * a (.virt 4299) := by
  have c18708 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18709 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18710 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_15
  simp only [← c18708, ← c18709, ← c18710] at e_289_15
  have hr := e_289_15
  linear_combination hr

theorem publicBatchWrapper86_f5439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 67) = a (.wire 21 71) * a (.virt 4301) := by
  have c18711 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18712 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18713 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_16
  simp only [← c18711, ← c18712, ← c18713] at e_289_16
  have hr := e_289_16
  linear_combination hr

theorem publicBatchWrapper86_f5440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 71) = a (.wire 21 71) * a (.virt 4302) := by
  have c18714 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18715 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18716 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_289_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_17
  simp only [← c18714, ← c18715, ← c18716] at e_289_17
  have hr := e_289_17
  linear_combination hr

theorem publicBatchWrapper86_f5441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 75) = a (.wire 21 71) * a (.virt 4303) := by
  have c18717 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18718 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18719 := (publicBatchWrapper86_copies584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_289_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_18
  simp only [← c18717, ← c18718, ← c18719] at e_289_18
  have hr := e_289_18
  linear_combination hr

theorem publicBatchWrapper86_f5442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 289 79) = a (.wire 21 71) * a (.virt 4304) := by
  have c18720 := (publicBatchWrapper86_copies585 a h).1
  have c18721 := (publicBatchWrapper86_copies585 a h).2.1
  have c18722 := (publicBatchWrapper86_copies585 a h).2.2.1
  have e_289_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row289 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_289_19
  simp only [← c18720, ← c18721, ← c18722] at e_289_19
  have hr := e_289_19
  linear_combination hr

theorem publicBatchWrapper86_f5443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 3) = a (.wire 21 71) * a (.virt 4306) := by
  have c18723 := (publicBatchWrapper86_copies585 a h).2.2.2.1
  have c18724 := (publicBatchWrapper86_copies585 a h).2.2.2.2.1
  have c18725 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.1
  have e_290_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_0
  simp only [← c18723, ← c18724, ← c18725] at e_290_0
  have hr := e_290_0
  linear_combination hr

theorem publicBatchWrapper86_f5444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 7) = a (.wire 21 71) * a (.virt 4307) := by
  have c18726 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.1
  have c18727 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.1
  have c18728 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.1
  have e_290_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_1
  simp only [← c18726, ← c18727, ← c18728] at e_290_1
  have hr := e_290_1
  linear_combination hr

theorem publicBatchWrapper86_f5445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 11) = a (.wire 21 71) * a (.virt 4308) := by
  have c18729 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.1
  have c18730 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18731 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_2
  simp only [← c18729, ← c18730, ← c18731] at e_290_2
  have hr := e_290_2
  linear_combination hr

theorem publicBatchWrapper86_f5446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 15) = a (.wire 21 71) * a (.virt 4309) := by
  have c18732 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18733 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18734 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_3
  simp only [← c18732, ← c18733, ← c18734] at e_290_3
  have hr := e_290_3
  linear_combination hr

theorem publicBatchWrapper86_f5447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 19) = a (.wire 21 71) * a (.virt 4311) := by
  have c18735 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18736 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18737 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_4
  simp only [← c18735, ← c18736, ← c18737] at e_290_4
  have hr := e_290_4
  linear_combination hr

theorem publicBatchWrapper86_f5448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 23) = a (.wire 21 71) * a (.virt 4312) := by
  have c18738 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18739 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18740 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_5
  simp only [← c18738, ← c18739, ← c18740] at e_290_5
  have hr := e_290_5
  linear_combination hr

theorem publicBatchWrapper86_f5449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 27) = a (.wire 21 71) * a (.virt 4313) := by
  have c18741 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18742 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18743 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_6
  simp only [← c18741, ← c18742, ← c18743] at e_290_6
  have hr := e_290_6
  linear_combination hr

theorem publicBatchWrapper86_f5450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 31) = a (.wire 21 71) * a (.virt 4314) := by
  have c18744 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18745 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18746 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_7
  simp only [← c18744, ← c18745, ← c18746] at e_290_7
  have hr := e_290_7
  linear_combination hr

theorem publicBatchWrapper86_f5451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 35) = a (.wire 21 71) * a (.virt 4316) := by
  have c18747 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18748 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18749 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_8
  simp only [← c18747, ← c18748, ← c18749] at e_290_8
  have hr := e_290_8
  linear_combination hr

theorem publicBatchWrapper86_f5452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 39) = a (.wire 21 71) * a (.virt 4317) := by
  have c18750 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18751 := (publicBatchWrapper86_copies585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18752 := (publicBatchWrapper86_copies586 a h).1
  have e_290_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_9
  simp only [← c18750, ← c18751, ← c18752] at e_290_9
  have hr := e_290_9
  linear_combination hr

theorem publicBatchWrapper86_f5453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 43) = a (.wire 21 71) * a (.virt 4318) := by
  have c18753 := (publicBatchWrapper86_copies586 a h).2.1
  have c18754 := (publicBatchWrapper86_copies586 a h).2.2.1
  have c18755 := (publicBatchWrapper86_copies586 a h).2.2.2.1
  have e_290_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_10
  simp only [← c18753, ← c18754, ← c18755] at e_290_10
  have hr := e_290_10
  linear_combination hr

theorem publicBatchWrapper86_f5454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 47) = a (.wire 21 71) * a (.virt 4319) := by
  have c18756 := (publicBatchWrapper86_copies586 a h).2.2.2.2.1
  have c18757 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.1
  have c18758 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.1
  have e_290_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_11
  simp only [← c18756, ← c18757, ← c18758] at e_290_11
  have hr := e_290_11
  linear_combination hr

theorem publicBatchWrapper86_f5455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 51) = a (.wire 21 71) * a (.virt 4321) := by
  have c18759 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.1
  have c18760 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.1
  have c18761 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.1
  have e_290_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_12
  simp only [← c18759, ← c18760, ← c18761] at e_290_12
  have hr := e_290_12
  linear_combination hr

theorem publicBatchWrapper86_f5456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 55) = a (.wire 21 71) * a (.virt 4322) := by
  have c18762 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18763 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18764 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_13
  simp only [← c18762, ← c18763, ← c18764] at e_290_13
  have hr := e_290_13
  linear_combination hr

theorem publicBatchWrapper86_f5457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 59) = a (.wire 21 71) * a (.virt 4323) := by
  have c18765 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18766 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18767 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_14
  simp only [← c18765, ← c18766, ← c18767] at e_290_14
  have hr := e_290_14
  linear_combination hr

theorem publicBatchWrapper86_f5458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 63) = a (.wire 21 71) * a (.virt 4324) := by
  have c18768 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18769 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18770 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_15
  simp only [← c18768, ← c18769, ← c18770] at e_290_15
  have hr := e_290_15
  linear_combination hr

theorem publicBatchWrapper86_f5459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 67) = a (.wire 21 71) * a (.virt 4326) := by
  have c18771 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18772 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18773 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_16
  simp only [← c18771, ← c18772, ← c18773] at e_290_16
  have hr := e_290_16
  linear_combination hr

theorem publicBatchWrapper86_f5460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 71) = a (.wire 21 71) * a (.virt 4327) := by
  have c18774 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18775 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18776 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_17
  simp only [← c18774, ← c18775, ← c18776] at e_290_17
  have hr := e_290_17
  linear_combination hr

theorem publicBatchWrapper86_f5461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 75) = a (.wire 21 71) * a (.virt 4328) := by
  have c18777 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18778 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18779 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_18
  simp only [← c18777, ← c18778, ← c18779] at e_290_18
  have hr := e_290_18
  linear_combination hr

theorem publicBatchWrapper86_f5462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 290 79) = a (.wire 21 71) * a (.virt 4329) := by
  have c18780 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18781 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18782 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_290_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row290 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_290_19
  simp only [← c18780, ← c18781, ← c18782] at e_290_19
  have hr := e_290_19
  linear_combination hr

theorem publicBatchWrapper86_f5463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 3) = a (.wire 21 71) * a (.virt 4331) := by
  have c18783 := (publicBatchWrapper86_copies586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18784 := (publicBatchWrapper86_copies587 a h).1
  have c18785 := (publicBatchWrapper86_copies587 a h).2.1
  have e_291_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_0
  simp only [← c18783, ← c18784, ← c18785] at e_291_0
  have hr := e_291_0
  linear_combination hr

theorem publicBatchWrapper86_f5464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 7) = a (.wire 21 71) * a (.virt 4332) := by
  have c18786 := (publicBatchWrapper86_copies587 a h).2.2.1
  have c18787 := (publicBatchWrapper86_copies587 a h).2.2.2.1
  have c18788 := (publicBatchWrapper86_copies587 a h).2.2.2.2.1
  have e_291_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_1
  simp only [← c18786, ← c18787, ← c18788] at e_291_1
  have hr := e_291_1
  linear_combination hr

theorem publicBatchWrapper86_f5465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 11) = a (.wire 21 71) * a (.virt 4333) := by
  have c18789 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.1
  have c18790 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.1
  have c18791 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.1
  have e_291_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_2
  simp only [← c18789, ← c18790, ← c18791] at e_291_2
  have hr := e_291_2
  linear_combination hr

theorem publicBatchWrapper86_f5466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 15) = a (.wire 21 71) * a (.virt 4334) := by
  have c18792 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.1
  have c18793 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.1
  have c18794 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_291_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_3
  simp only [← c18792, ← c18793, ← c18794] at e_291_3
  have hr := e_291_3
  linear_combination hr

theorem publicBatchWrapper86_f5467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 19) = a (.wire 21 71) * a (.virt 4336) := by
  have c18795 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18796 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18797 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_4
  simp only [← c18795, ← c18796, ← c18797] at e_291_4
  have hr := e_291_4
  linear_combination hr

theorem publicBatchWrapper86_f5468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 23) = a (.wire 21 71) * a (.virt 4337) := by
  have c18798 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18799 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18800 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_5
  simp only [← c18798, ← c18799, ← c18800] at e_291_5
  have hr := e_291_5
  linear_combination hr

theorem publicBatchWrapper86_f5469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 27) = a (.wire 21 71) * a (.virt 4338) := by
  have c18801 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18802 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18803 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_6
  simp only [← c18801, ← c18802, ← c18803] at e_291_6
  have hr := e_291_6
  linear_combination hr

theorem publicBatchWrapper86_f5470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 31) = a (.wire 21 71) * a (.virt 4339) := by
  have c18804 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18805 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18806 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_7
  simp only [← c18804, ← c18805, ← c18806] at e_291_7
  have hr := e_291_7
  linear_combination hr

theorem publicBatchWrapper86_f5471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 35) = a (.wire 21 71) * a (.virt 4341) := by
  have c18807 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18808 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18809 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_8
  simp only [← c18807, ← c18808, ← c18809] at e_291_8
  have hr := e_291_8
  linear_combination hr

theorem publicBatchWrapper86_f5472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 39) = a (.wire 21 71) * a (.virt 4342) := by
  have c18810 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18811 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18812 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_9
  simp only [← c18810, ← c18811, ← c18812] at e_291_9
  have hr := e_291_9
  linear_combination hr

theorem publicBatchWrapper86_f5473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 43) = a (.wire 21 71) * a (.virt 4343) := by
  have c18813 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18814 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18815 := (publicBatchWrapper86_copies587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_291_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_10
  simp only [← c18813, ← c18814, ← c18815] at e_291_10
  have hr := e_291_10
  linear_combination hr

theorem publicBatchWrapper86_f5474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 47) = a (.wire 21 71) * a (.virt 4344) := by
  have c18816 := (publicBatchWrapper86_copies588 a h).1
  have c18817 := (publicBatchWrapper86_copies588 a h).2.1
  have c18818 := (publicBatchWrapper86_copies588 a h).2.2.1
  have e_291_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_11
  simp only [← c18816, ← c18817, ← c18818] at e_291_11
  have hr := e_291_11
  linear_combination hr

theorem publicBatchWrapper86_f5475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 51) = a (.wire 21 71) * a (.virt 4346) := by
  have c18819 := (publicBatchWrapper86_copies588 a h).2.2.2.1
  have c18820 := (publicBatchWrapper86_copies588 a h).2.2.2.2.1
  have c18821 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.1
  have e_291_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_12
  simp only [← c18819, ← c18820, ← c18821] at e_291_12
  have hr := e_291_12
  linear_combination hr

theorem publicBatchWrapper86_f5476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 55) = a (.wire 21 71) * a (.virt 4347) := by
  have c18822 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.1
  have c18823 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.1
  have c18824 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.1
  have e_291_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_13
  simp only [← c18822, ← c18823, ← c18824] at e_291_13
  have hr := e_291_13
  linear_combination hr

theorem publicBatchWrapper86_f5477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 59) = a (.wire 21 71) * a (.virt 4348) := by
  have c18825 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.1
  have c18826 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18827 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_14
  simp only [← c18825, ← c18826, ← c18827] at e_291_14
  have hr := e_291_14
  linear_combination hr

theorem publicBatchWrapper86_f5478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 63) = a (.wire 21 71) * a (.virt 4349) := by
  have c18828 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18829 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18830 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_15
  simp only [← c18828, ← c18829, ← c18830] at e_291_15
  have hr := e_291_15
  linear_combination hr

theorem publicBatchWrapper86_f5479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 67) = a (.wire 21 71) * a (.virt 4351) := by
  have c18831 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18832 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18833 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_16
  simp only [← c18831, ← c18832, ← c18833] at e_291_16
  have hr := e_291_16
  linear_combination hr

theorem publicBatchWrapper86_f5480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 71) = a (.wire 21 71) * a (.virt 4352) := by
  have c18834 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18835 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18836 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_17
  simp only [← c18834, ← c18835, ← c18836] at e_291_17
  have hr := e_291_17
  linear_combination hr

theorem publicBatchWrapper86_f5481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 75) = a (.wire 21 71) * a (.virt 4353) := by
  have c18837 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18838 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18839 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_18
  simp only [← c18837, ← c18838, ← c18839] at e_291_18
  have hr := e_291_18
  linear_combination hr

theorem publicBatchWrapper86_f5482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 291 79) = a (.wire 21 71) * a (.virt 4354) := by
  have c18840 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18841 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18842 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_291_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row291 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_291_19
  simp only [← c18840, ← c18841, ← c18842] at e_291_19
  have hr := e_291_19
  linear_combination hr

theorem publicBatchWrapper86_f5483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 3) = a (.wire 21 71) * a (.virt 4356) := by
  have c18843 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18844 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18845 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_0
  simp only [← c18843, ← c18844, ← c18845] at e_292_0
  have hr := e_292_0
  linear_combination hr

theorem publicBatchWrapper86_f5484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 7) = a (.wire 21 71) * a (.virt 4357) := by
  have c18846 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18847 := (publicBatchWrapper86_copies588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18848 := (publicBatchWrapper86_copies589 a h).1
  have e_292_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_1
  simp only [← c18846, ← c18847, ← c18848] at e_292_1
  have hr := e_292_1
  linear_combination hr

theorem publicBatchWrapper86_f5485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 11) = a (.wire 21 71) * a (.virt 4358) := by
  have c18849 := (publicBatchWrapper86_copies589 a h).2.1
  have c18850 := (publicBatchWrapper86_copies589 a h).2.2.1
  have c18851 := (publicBatchWrapper86_copies589 a h).2.2.2.1
  have e_292_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_2
  simp only [← c18849, ← c18850, ← c18851] at e_292_2
  have hr := e_292_2
  linear_combination hr

theorem publicBatchWrapper86_f5486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 15) = a (.wire 21 71) * a (.virt 4359) := by
  have c18852 := (publicBatchWrapper86_copies589 a h).2.2.2.2.1
  have c18853 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.1
  have c18854 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.1
  have e_292_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_3
  simp only [← c18852, ← c18853, ← c18854] at e_292_3
  have hr := e_292_3
  linear_combination hr

theorem publicBatchWrapper86_f5487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 19) = a (.wire 21 71) * a (.virt 4361) := by
  have c18855 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.1
  have c18856 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.1
  have c18857 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.1
  have e_292_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_4
  simp only [← c18855, ← c18856, ← c18857] at e_292_4
  have hr := e_292_4
  linear_combination hr

theorem publicBatchWrapper86_f5488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 23) = a (.wire 21 71) * a (.virt 4362) := by
  have c18858 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18859 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18860 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_5
  simp only [← c18858, ← c18859, ← c18860] at e_292_5
  have hr := e_292_5
  linear_combination hr

theorem publicBatchWrapper86_f5489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 27) = a (.wire 21 71) * a (.virt 4363) := by
  have c18861 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18862 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18863 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_6
  simp only [← c18861, ← c18862, ← c18863] at e_292_6
  have hr := e_292_6
  linear_combination hr

theorem publicBatchWrapper86_f5490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 31) = a (.wire 21 71) * a (.virt 4364) := by
  have c18864 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18865 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18866 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_7
  simp only [← c18864, ← c18865, ← c18866] at e_292_7
  have hr := e_292_7
  linear_combination hr

theorem publicBatchWrapper86_f5491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 35) = a (.wire 21 71) * a (.virt 4366) := by
  have c18867 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18868 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18869 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_8
  simp only [← c18867, ← c18868, ← c18869] at e_292_8
  have hr := e_292_8
  linear_combination hr

theorem publicBatchWrapper86_f5492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 39) = a (.wire 21 71) * a (.virt 4367) := by
  have c18870 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18871 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18872 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_9
  simp only [← c18870, ← c18871, ← c18872] at e_292_9
  have hr := e_292_9
  linear_combination hr

theorem publicBatchWrapper86_f5493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 43) = a (.wire 21 71) * a (.virt 4368) := by
  have c18873 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18874 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18875 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_10
  simp only [← c18873, ← c18874, ← c18875] at e_292_10
  have hr := e_292_10
  linear_combination hr

theorem publicBatchWrapper86_f5494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 47) = a (.wire 21 71) * a (.virt 4369) := by
  have c18876 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18877 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18878 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_11
  simp only [← c18876, ← c18877, ← c18878] at e_292_11
  have hr := e_292_11
  linear_combination hr

theorem publicBatchWrapper86_f5495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 51) = a (.wire 23 27) * a (.virt 4411) := by
  have c18879 := (publicBatchWrapper86_copies589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18880 := (publicBatchWrapper86_copies590 a h).1
  have c18881 := (publicBatchWrapper86_copies590 a h).2.1
  have e_292_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_12
  simp only [← c18879, ← c18880, ← c18881] at e_292_12
  have hr := e_292_12
  linear_combination hr

theorem publicBatchWrapper86_f5496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 55) = a (.wire 23 27) * a (.virt 4412) := by
  have c18882 := (publicBatchWrapper86_copies590 a h).2.2.1
  have c18883 := (publicBatchWrapper86_copies590 a h).2.2.2.1
  have c18884 := (publicBatchWrapper86_copies590 a h).2.2.2.2.1
  have e_292_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_13
  simp only [← c18882, ← c18883, ← c18884] at e_292_13
  have hr := e_292_13
  linear_combination hr

theorem publicBatchWrapper86_f5497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 59) = a (.wire 23 27) * a (.virt 4413) := by
  have c18885 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.1
  have c18886 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.1
  have c18887 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.1
  have e_292_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_14
  simp only [← c18885, ← c18886, ← c18887] at e_292_14
  have hr := e_292_14
  linear_combination hr

theorem publicBatchWrapper86_f5498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 63) = a (.wire 23 27) * a (.virt 4414) := by
  have c18888 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.1
  have c18889 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.1
  have c18890 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_292_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_15
  simp only [← c18888, ← c18889, ← c18890] at e_292_15
  have hr := e_292_15
  linear_combination hr

theorem publicBatchWrapper86_f5499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 67) = a (.wire 23 27) * a (.virt 4416) := by
  have c18891 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18892 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18893 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_16
  simp only [← c18891, ← c18892, ← c18893] at e_292_16
  have hr := e_292_16
  linear_combination hr

theorem publicBatchWrapper86_f5500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 71) = a (.wire 23 27) * a (.virt 4417) := by
  have c18894 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18895 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18896 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_17
  simp only [← c18894, ← c18895, ← c18896] at e_292_17
  have hr := e_292_17
  linear_combination hr

theorem publicBatchWrapper86_f5501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 75) = a (.wire 23 27) * a (.virt 4418) := by
  have c18897 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18898 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18899 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_18
  simp only [← c18897, ← c18898, ← c18899] at e_292_18
  have hr := e_292_18
  linear_combination hr

theorem publicBatchWrapper86_f5502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 292 79) = a (.wire 23 27) * a (.virt 4419) := by
  have c18900 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18901 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18902 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_292_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row292 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_292_19
  simp only [← c18900, ← c18901, ← c18902] at e_292_19
  have hr := e_292_19
  linear_combination hr

theorem publicBatchWrapper86_f5503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 3) = a (.wire 23 27) * a (.virt 4421) := by
  have c18903 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18904 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18905 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_0
  simp only [← c18903, ← c18904, ← c18905] at e_293_0
  have hr := e_293_0
  linear_combination hr

theorem publicBatchWrapper86_f5504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 7) = a (.wire 23 27) * a (.virt 4422) := by
  have c18906 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18907 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18908 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_1
  simp only [← c18906, ← c18907, ← c18908] at e_293_1
  have hr := e_293_1
  linear_combination hr

theorem publicBatchWrapper86_f5505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 11) = a (.wire 23 27) * a (.virt 4423) := by
  have c18909 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18910 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18911 := (publicBatchWrapper86_copies590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_293_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_2
  simp only [← c18909, ← c18910, ← c18911] at e_293_2
  have hr := e_293_2
  linear_combination hr

theorem publicBatchWrapper86_f5506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 15) = a (.wire 23 27) * a (.virt 4424) := by
  have c18912 := (publicBatchWrapper86_copies591 a h).1
  have c18913 := (publicBatchWrapper86_copies591 a h).2.1
  have c18914 := (publicBatchWrapper86_copies591 a h).2.2.1
  have e_293_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_3
  simp only [← c18912, ← c18913, ← c18914] at e_293_3
  have hr := e_293_3
  linear_combination hr

theorem publicBatchWrapper86_f5507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 19) = a (.wire 23 27) * a (.virt 4426) := by
  have c18915 := (publicBatchWrapper86_copies591 a h).2.2.2.1
  have c18916 := (publicBatchWrapper86_copies591 a h).2.2.2.2.1
  have c18917 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.1
  have e_293_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_4
  simp only [← c18915, ← c18916, ← c18917] at e_293_4
  have hr := e_293_4
  linear_combination hr

theorem publicBatchWrapper86_f5508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 23) = a (.wire 23 27) * a (.virt 4427) := by
  have c18918 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.1
  have c18919 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.1
  have c18920 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.1
  have e_293_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_5
  simp only [← c18918, ← c18919, ← c18920] at e_293_5
  have hr := e_293_5
  linear_combination hr

theorem publicBatchWrapper86_f5509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 27) = a (.wire 23 27) * a (.virt 4428) := by
  have c18921 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.1
  have c18922 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18923 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_6
  simp only [← c18921, ← c18922, ← c18923] at e_293_6
  have hr := e_293_6
  linear_combination hr

theorem publicBatchWrapper86_f5510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 31) = a (.wire 23 27) * a (.virt 4429) := by
  have c18924 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18925 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18926 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_7
  simp only [← c18924, ← c18925, ← c18926] at e_293_7
  have hr := e_293_7
  linear_combination hr

theorem publicBatchWrapper86_f5511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 35) = a (.wire 23 27) * a (.virt 4431) := by
  have c18927 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18928 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18929 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_8
  simp only [← c18927, ← c18928, ← c18929] at e_293_8
  have hr := e_293_8
  linear_combination hr

theorem publicBatchWrapper86_f5512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 39) = a (.wire 23 27) * a (.virt 4432) := by
  have c18930 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18931 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18932 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_9
  simp only [← c18930, ← c18931, ← c18932] at e_293_9
  have hr := e_293_9
  linear_combination hr

theorem publicBatchWrapper86_f5513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 43) = a (.wire 23 27) * a (.virt 4433) := by
  have c18933 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18934 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18935 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_10
  simp only [← c18933, ← c18934, ← c18935] at e_293_10
  have hr := e_293_10
  linear_combination hr

theorem publicBatchWrapper86_f5514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 47) = a (.wire 23 27) * a (.virt 4434) := by
  have c18936 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18937 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18938 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_11
  simp only [← c18936, ← c18937, ← c18938] at e_293_11
  have hr := e_293_11
  linear_combination hr

theorem publicBatchWrapper86_f5515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 51) = a (.wire 23 27) * a (.virt 4436) := by
  have c18939 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18940 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18941 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_12
  simp only [← c18939, ← c18940, ← c18941] at e_293_12
  have hr := e_293_12
  linear_combination hr

theorem publicBatchWrapper86_f5516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 55) = a (.wire 23 27) * a (.virt 4437) := by
  have c18942 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18943 := (publicBatchWrapper86_copies591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18944 := (publicBatchWrapper86_copies592 a h).1
  have e_293_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_13
  simp only [← c18942, ← c18943, ← c18944] at e_293_13
  have hr := e_293_13
  linear_combination hr

theorem publicBatchWrapper86_f5517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 59) = a (.wire 23 27) * a (.virt 4438) := by
  have c18945 := (publicBatchWrapper86_copies592 a h).2.1
  have c18946 := (publicBatchWrapper86_copies592 a h).2.2.1
  have c18947 := (publicBatchWrapper86_copies592 a h).2.2.2.1
  have e_293_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_14
  simp only [← c18945, ← c18946, ← c18947] at e_293_14
  have hr := e_293_14
  linear_combination hr

theorem publicBatchWrapper86_f5518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 63) = a (.wire 23 27) * a (.virt 4439) := by
  have c18948 := (publicBatchWrapper86_copies592 a h).2.2.2.2.1
  have c18949 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.1
  have c18950 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.1
  have e_293_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_15
  simp only [← c18948, ← c18949, ← c18950] at e_293_15
  have hr := e_293_15
  linear_combination hr

theorem publicBatchWrapper86_f5519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 67) = a (.wire 23 27) * a (.virt 4441) := by
  have c18951 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.1
  have c18952 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.1
  have c18953 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.1
  have e_293_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_16
  simp only [← c18951, ← c18952, ← c18953] at e_293_16
  have hr := e_293_16
  linear_combination hr

theorem publicBatchWrapper86_f5520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 71) = a (.wire 23 27) * a (.virt 4442) := by
  have c18954 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.1
  have c18955 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18956 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_17
  simp only [← c18954, ← c18955, ← c18956] at e_293_17
  have hr := e_293_17
  linear_combination hr

theorem publicBatchWrapper86_f5521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 75) = a (.wire 23 27) * a (.virt 4443) := by
  have c18957 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18958 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18959 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_18
  simp only [← c18957, ← c18958, ← c18959] at e_293_18
  have hr := e_293_18
  linear_combination hr

theorem publicBatchWrapper86_f5522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 293 79) = a (.wire 23 27) * a (.virt 4444) := by
  have c18960 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18961 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18962 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_293_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row293 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_293_19
  simp only [← c18960, ← c18961, ← c18962] at e_293_19
  have hr := e_293_19
  linear_combination hr

theorem publicBatchWrapper86_f5523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 3) = a (.wire 23 27) * a (.virt 4446) := by
  have c18963 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18964 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18965 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_0
  simp only [← c18963, ← c18964, ← c18965] at e_294_0
  have hr := e_294_0
  linear_combination hr

theorem publicBatchWrapper86_f5524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 7) = a (.wire 23 27) * a (.virt 4447) := by
  have c18966 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18967 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18968 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_1
  simp only [← c18966, ← c18967, ← c18968] at e_294_1
  have hr := e_294_1
  linear_combination hr

theorem publicBatchWrapper86_f5525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 11) = a (.wire 23 27) * a (.virt 4448) := by
  have c18969 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18970 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18971 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_2
  simp only [← c18969, ← c18970, ← c18971] at e_294_2
  have hr := e_294_2
  linear_combination hr

theorem publicBatchWrapper86_f5526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 15) = a (.wire 23 27) * a (.virt 4449) := by
  have c18972 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18973 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18974 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_3
  simp only [← c18972, ← c18973, ← c18974] at e_294_3
  have hr := e_294_3
  linear_combination hr

theorem publicBatchWrapper86_f5527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 19) = a (.wire 23 27) * a (.virt 4451) := by
  have c18975 := (publicBatchWrapper86_copies592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c18976 := (publicBatchWrapper86_copies593 a h).1
  have c18977 := (publicBatchWrapper86_copies593 a h).2.1
  have e_294_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_4
  simp only [← c18975, ← c18976, ← c18977] at e_294_4
  have hr := e_294_4
  linear_combination hr

theorem publicBatchWrapper86_f5528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 23) = a (.wire 23 27) * a (.virt 4452) := by
  have c18978 := (publicBatchWrapper86_copies593 a h).2.2.1
  have c18979 := (publicBatchWrapper86_copies593 a h).2.2.2.1
  have c18980 := (publicBatchWrapper86_copies593 a h).2.2.2.2.1
  have e_294_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_5
  simp only [← c18978, ← c18979, ← c18980] at e_294_5
  have hr := e_294_5
  linear_combination hr

theorem publicBatchWrapper86_f5529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 27) = a (.wire 23 27) * a (.virt 4453) := by
  have c18981 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.1
  have c18982 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.1
  have c18983 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.1
  have e_294_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_6
  simp only [← c18981, ← c18982, ← c18983] at e_294_6
  have hr := e_294_6
  linear_combination hr

theorem publicBatchWrapper86_f5530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 31) = a (.wire 23 27) * a (.virt 4454) := by
  have c18984 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.1
  have c18985 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.1
  have c18986 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_294_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_7
  simp only [← c18984, ← c18985, ← c18986] at e_294_7
  have hr := e_294_7
  linear_combination hr

theorem publicBatchWrapper86_f5531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 35) = a (.wire 23 27) * a (.virt 4456) := by
  have c18987 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c18988 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18989 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_8
  simp only [← c18987, ← c18988, ← c18989] at e_294_8
  have hr := e_294_8
  linear_combination hr

theorem publicBatchWrapper86_f5532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 39) = a (.wire 23 27) * a (.virt 4457) := by
  have c18990 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18991 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18992 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_9
  simp only [← c18990, ← c18991, ← c18992] at e_294_9
  have hr := e_294_9
  linear_combination hr

theorem publicBatchWrapper86_f5533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 43) = a (.wire 23 27) * a (.virt 4458) := by
  have c18993 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18994 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18995 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_10
  simp only [← c18993, ← c18994, ← c18995] at e_294_10
  have hr := e_294_10
  linear_combination hr

theorem publicBatchWrapper86_f5534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 47) = a (.wire 23 27) * a (.virt 4459) := by
  have c18996 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18997 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c18998 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_11
  simp only [← c18996, ← c18997, ← c18998] at e_294_11
  have hr := e_294_11
  linear_combination hr

theorem publicBatchWrapper86_f5535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 51) = a (.wire 23 27) * a (.virt 4461) := by
  have c18999 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19000 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19001 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_12
  simp only [← c18999, ← c19000, ← c19001] at e_294_12
  have hr := e_294_12
  linear_combination hr

theorem publicBatchWrapper86_f5536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 55) = a (.wire 23 27) * a (.virt 4462) := by
  have c19002 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19003 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19004 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_13
  simp only [← c19002, ← c19003, ← c19004] at e_294_13
  have hr := e_294_13
  linear_combination hr

theorem publicBatchWrapper86_f5537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 59) = a (.wire 23 27) * a (.virt 4463) := by
  have c19005 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19006 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19007 := (publicBatchWrapper86_copies593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_294_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_14
  simp only [← c19005, ← c19006, ← c19007] at e_294_14
  have hr := e_294_14
  linear_combination hr

theorem publicBatchWrapper86_f5538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 63) = a (.wire 23 27) * a (.virt 4464) := by
  have c19008 := (publicBatchWrapper86_copies594 a h).1
  have c19009 := (publicBatchWrapper86_copies594 a h).2.1
  have c19010 := (publicBatchWrapper86_copies594 a h).2.2.1
  have e_294_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_15
  simp only [← c19008, ← c19009, ← c19010] at e_294_15
  have hr := e_294_15
  linear_combination hr

theorem publicBatchWrapper86_f5539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 67) = a (.wire 23 27) * a (.virt 4466) := by
  have c19011 := (publicBatchWrapper86_copies594 a h).2.2.2.1
  have c19012 := (publicBatchWrapper86_copies594 a h).2.2.2.2.1
  have c19013 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.1
  have e_294_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_16
  simp only [← c19011, ← c19012, ← c19013] at e_294_16
  have hr := e_294_16
  linear_combination hr

theorem publicBatchWrapper86_f5540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 71) = a (.wire 23 27) * a (.virt 4467) := by
  have c19014 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.1
  have c19015 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.1
  have c19016 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.1
  have e_294_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_17
  simp only [← c19014, ← c19015, ← c19016] at e_294_17
  have hr := e_294_17
  linear_combination hr

theorem publicBatchWrapper86_f5541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 75) = a (.wire 23 27) * a (.virt 4468) := by
  have c19017 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.1
  have c19018 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19019 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_18
  simp only [← c19017, ← c19018, ← c19019] at e_294_18
  have hr := e_294_18
  linear_combination hr

theorem publicBatchWrapper86_f5542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 294 79) = a (.wire 23 27) * a (.virt 4469) := by
  have c19020 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19021 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19022 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_294_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row294 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_294_19
  simp only [← c19020, ← c19021, ← c19022] at e_294_19
  have hr := e_294_19
  linear_combination hr

theorem publicBatchWrapper86_f5543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 3) = a (.wire 23 27) * a (.virt 4471) := by
  have c19023 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19024 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19025 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_0
  simp only [← c19023, ← c19024, ← c19025] at e_295_0
  have hr := e_295_0
  linear_combination hr

theorem publicBatchWrapper86_f5544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 7) = a (.wire 23 27) * a (.virt 4472) := by
  have c19026 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19027 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19028 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_1
  simp only [← c19026, ← c19027, ← c19028] at e_295_1
  have hr := e_295_1
  linear_combination hr

theorem publicBatchWrapper86_f5545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 11) = a (.wire 23 27) * a (.virt 4473) := by
  have c19029 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19030 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19031 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_2
  simp only [← c19029, ← c19030, ← c19031] at e_295_2
  have hr := e_295_2
  linear_combination hr

theorem publicBatchWrapper86_f5546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 15) = a (.wire 23 27) * a (.virt 4474) := by
  have c19032 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19033 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19034 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_3
  simp only [← c19032, ← c19033, ← c19034] at e_295_3
  have hr := e_295_3
  linear_combination hr

theorem publicBatchWrapper86_f5547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 19) = a (.wire 23 27) * a (.virt 4476) := by
  have c19035 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19036 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19037 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_4
  simp only [← c19035, ← c19036, ← c19037] at e_295_4
  have hr := e_295_4
  linear_combination hr

theorem publicBatchWrapper86_f5548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 23) = a (.wire 23 27) * a (.virt 4477) := by
  have c19038 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19039 := (publicBatchWrapper86_copies594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19040 := (publicBatchWrapper86_copies595 a h).1
  have e_295_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_5
  simp only [← c19038, ← c19039, ← c19040] at e_295_5
  have hr := e_295_5
  linear_combination hr

theorem publicBatchWrapper86_f5549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 27) = a (.wire 23 27) * a (.virt 4478) := by
  have c19041 := (publicBatchWrapper86_copies595 a h).2.1
  have c19042 := (publicBatchWrapper86_copies595 a h).2.2.1
  have c19043 := (publicBatchWrapper86_copies595 a h).2.2.2.1
  have e_295_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_6
  simp only [← c19041, ← c19042, ← c19043] at e_295_6
  have hr := e_295_6
  linear_combination hr

theorem publicBatchWrapper86_f5550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 31) = a (.wire 23 27) * a (.virt 4479) := by
  have c19044 := (publicBatchWrapper86_copies595 a h).2.2.2.2.1
  have c19045 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.1
  have c19046 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.1
  have e_295_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_7
  simp only [← c19044, ← c19045, ← c19046] at e_295_7
  have hr := e_295_7
  linear_combination hr

theorem publicBatchWrapper86_f5551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 35) = a (.wire 23 27) * a (.virt 4481) := by
  have c19047 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.1
  have c19048 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.1
  have c19049 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.1
  have e_295_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_8
  simp only [← c19047, ← c19048, ← c19049] at e_295_8
  have hr := e_295_8
  linear_combination hr

theorem publicBatchWrapper86_f5552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 39) = a (.wire 23 27) * a (.virt 4482) := by
  have c19050 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19051 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19052 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_9
  simp only [← c19050, ← c19051, ← c19052] at e_295_9
  have hr := e_295_9
  linear_combination hr

theorem publicBatchWrapper86_f5553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 43) = a (.wire 23 27) * a (.virt 4483) := by
  have c19053 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19054 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19055 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_10
  simp only [← c19053, ← c19054, ← c19055] at e_295_10
  have hr := e_295_10
  linear_combination hr

theorem publicBatchWrapper86_f5554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 47) = a (.wire 23 27) * a (.virt 4484) := by
  have c19056 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19057 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19058 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_11
  simp only [← c19056, ← c19057, ← c19058] at e_295_11
  have hr := e_295_11
  linear_combination hr

theorem publicBatchWrapper86_f5555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 51) = a (.wire 23 27) * a (.virt 4486) := by
  have c19059 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19060 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19061 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_12
  simp only [← c19059, ← c19060, ← c19061] at e_295_12
  have hr := e_295_12
  linear_combination hr

theorem publicBatchWrapper86_f5556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 55) = a (.wire 23 27) * a (.virt 4487) := by
  have c19062 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19063 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19064 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_13
  simp only [← c19062, ← c19063, ← c19064] at e_295_13
  have hr := e_295_13
  linear_combination hr

theorem publicBatchWrapper86_f5557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 59) = a (.wire 23 27) * a (.virt 4488) := by
  have c19065 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19066 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19067 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_14
  simp only [← c19065, ← c19066, ← c19067] at e_295_14
  have hr := e_295_14
  linear_combination hr

theorem publicBatchWrapper86_f5558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 63) = a (.wire 23 27) * a (.virt 4489) := by
  have c19068 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19069 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19070 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_295_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_15
  simp only [← c19068, ← c19069, ← c19070] at e_295_15
  have hr := e_295_15
  linear_combination hr

theorem publicBatchWrapper86_f5559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 67) = a (.wire 23 27) * a (.virt 4491) := by
  have c19071 := (publicBatchWrapper86_copies595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19072 := (publicBatchWrapper86_copies596 a h).1
  have c19073 := (publicBatchWrapper86_copies596 a h).2.1
  have e_295_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_16
  simp only [← c19071, ← c19072, ← c19073] at e_295_16
  have hr := e_295_16
  linear_combination hr

theorem publicBatchWrapper86_f5560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 71) = a (.wire 23 27) * a (.virt 4492) := by
  have c19074 := (publicBatchWrapper86_copies596 a h).2.2.1
  have c19075 := (publicBatchWrapper86_copies596 a h).2.2.2.1
  have c19076 := (publicBatchWrapper86_copies596 a h).2.2.2.2.1
  have e_295_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_17
  simp only [← c19074, ← c19075, ← c19076] at e_295_17
  have hr := e_295_17
  linear_combination hr

theorem publicBatchWrapper86_f5561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 75) = a (.wire 23 27) * a (.virt 4493) := by
  have c19077 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.1
  have c19078 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.1
  have c19079 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.1
  have e_295_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_18
  simp only [← c19077, ← c19078, ← c19079] at e_295_18
  have hr := e_295_18
  linear_combination hr

theorem publicBatchWrapper86_f5562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 295 79) = a (.wire 23 27) * a (.virt 4494) := by
  have c19080 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.1
  have c19081 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.1
  have c19082 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_295_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row295 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_295_19
  simp only [← c19080, ← c19081, ← c19082] at e_295_19
  have hr := e_295_19
  linear_combination hr

theorem publicBatchWrapper86_f5563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 3) = a (.wire 23 27) * a (.virt 4496) := by
  have c19083 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19084 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19085 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_0
  simp only [← c19083, ← c19084, ← c19085] at e_296_0
  have hr := e_296_0
  linear_combination hr

theorem publicBatchWrapper86_f5564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 7) = a (.wire 23 27) * a (.virt 4497) := by
  have c19086 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19087 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19088 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_1
  simp only [← c19086, ← c19087, ← c19088] at e_296_1
  have hr := e_296_1
  linear_combination hr

theorem publicBatchWrapper86_f5565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 11) = a (.wire 23 27) * a (.virt 4498) := by
  have c19089 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19090 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19091 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_2
  simp only [← c19089, ← c19090, ← c19091] at e_296_2
  have hr := e_296_2
  linear_combination hr

theorem publicBatchWrapper86_f5566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 15) = a (.wire 23 27) * a (.virt 4499) := by
  have c19092 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19093 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19094 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_3
  simp only [← c19092, ← c19093, ← c19094] at e_296_3
  have hr := e_296_3
  linear_combination hr

theorem publicBatchWrapper86_f5567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 19) = a (.wire 23 27) * a (.virt 4501) := by
  have c19095 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19096 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19097 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_4
  simp only [← c19095, ← c19096, ← c19097] at e_296_4
  have hr := e_296_4
  linear_combination hr

theorem publicBatchWrapper86_f5568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 23) = a (.wire 23 27) * a (.virt 4502) := by
  have c19098 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19099 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19100 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_5
  simp only [← c19098, ← c19099, ← c19100] at e_296_5
  have hr := e_296_5
  linear_combination hr

theorem publicBatchWrapper86_f5569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 27) = a (.wire 23 27) * a (.virt 4503) := by
  have c19101 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19102 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19103 := (publicBatchWrapper86_copies596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_296_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_6
  simp only [← c19101, ← c19102, ← c19103] at e_296_6
  have hr := e_296_6
  linear_combination hr

theorem publicBatchWrapper86_f5570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 31) = a (.wire 23 27) * a (.virt 4504) := by
  have c19104 := (publicBatchWrapper86_copies597 a h).1
  have c19105 := (publicBatchWrapper86_copies597 a h).2.1
  have c19106 := (publicBatchWrapper86_copies597 a h).2.2.1
  have e_296_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_7
  simp only [← c19104, ← c19105, ← c19106] at e_296_7
  have hr := e_296_7
  linear_combination hr

theorem publicBatchWrapper86_f5571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 35) = a (.wire 23 27) * a (.virt 4506) := by
  have c19107 := (publicBatchWrapper86_copies597 a h).2.2.2.1
  have c19108 := (publicBatchWrapper86_copies597 a h).2.2.2.2.1
  have c19109 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.1
  have e_296_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_8
  simp only [← c19107, ← c19108, ← c19109] at e_296_8
  have hr := e_296_8
  linear_combination hr

theorem publicBatchWrapper86_f5572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 39) = a (.wire 23 27) * a (.virt 4507) := by
  have c19110 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.1
  have c19111 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.1
  have c19112 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.1
  have e_296_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_9
  simp only [← c19110, ← c19111, ← c19112] at e_296_9
  have hr := e_296_9
  linear_combination hr

theorem publicBatchWrapper86_f5573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 43) = a (.wire 23 27) * a (.virt 4508) := by
  have c19113 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.1
  have c19114 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19115 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_10
  simp only [← c19113, ← c19114, ← c19115] at e_296_10
  have hr := e_296_10
  linear_combination hr

theorem publicBatchWrapper86_f5574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 47) = a (.wire 23 27) * a (.virt 4509) := by
  have c19116 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19117 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19118 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_11
  simp only [← c19116, ← c19117, ← c19118] at e_296_11
  have hr := e_296_11
  linear_combination hr

theorem publicBatchWrapper86_f5575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 51) = a (.wire 23 27) * a (.virt 4511) := by
  have c19119 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19120 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19121 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_12
  simp only [← c19119, ← c19120, ← c19121] at e_296_12
  have hr := e_296_12
  linear_combination hr

theorem publicBatchWrapper86_f5576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 55) = a (.wire 23 27) * a (.virt 4512) := by
  have c19122 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19123 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19124 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_13
  simp only [← c19122, ← c19123, ← c19124] at e_296_13
  have hr := e_296_13
  linear_combination hr

theorem publicBatchWrapper86_f5577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 59) = a (.wire 23 27) * a (.virt 4513) := by
  have c19125 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19126 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19127 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_14
  simp only [← c19125, ← c19126, ← c19127] at e_296_14
  have hr := e_296_14
  linear_combination hr

theorem publicBatchWrapper86_f5578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 63) = a (.wire 23 27) * a (.virt 4514) := by
  have c19128 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19129 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19130 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_15
  simp only [← c19128, ← c19129, ← c19130] at e_296_15
  have hr := e_296_15
  linear_combination hr

theorem publicBatchWrapper86_f5579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 67) = a (.wire 23 27) * a (.virt 4516) := by
  have c19131 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19132 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19133 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_296_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_16
  simp only [← c19131, ← c19132, ← c19133] at e_296_16
  have hr := e_296_16
  linear_combination hr

theorem publicBatchWrapper86_f5580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 71) = a (.wire 23 27) * a (.virt 4517) := by
  have c19134 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19135 := (publicBatchWrapper86_copies597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19136 := (publicBatchWrapper86_copies598 a h).1
  have e_296_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_17
  simp only [← c19134, ← c19135, ← c19136] at e_296_17
  have hr := e_296_17
  linear_combination hr

theorem publicBatchWrapper86_f5581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 75) = a (.wire 23 27) * a (.virt 4518) := by
  have c19137 := (publicBatchWrapper86_copies598 a h).2.1
  have c19138 := (publicBatchWrapper86_copies598 a h).2.2.1
  have c19139 := (publicBatchWrapper86_copies598 a h).2.2.2.1
  have e_296_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_18
  simp only [← c19137, ← c19138, ← c19139] at e_296_18
  have hr := e_296_18
  linear_combination hr

theorem publicBatchWrapper86_f5582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 296 79) = a (.wire 23 27) * a (.virt 4519) := by
  have c19140 := (publicBatchWrapper86_copies598 a h).2.2.2.2.1
  have c19141 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.1
  have c19142 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.1
  have e_296_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row296 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_296_19
  simp only [← c19140, ← c19141, ← c19142] at e_296_19
  have hr := e_296_19
  linear_combination hr

theorem publicBatchWrapper86_f5583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 3) = a (.wire 23 27) * a (.virt 4521) := by
  have c19143 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.1
  have c19144 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.1
  have c19145 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.1
  have e_297_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_0
  simp only [← c19143, ← c19144, ← c19145] at e_297_0
  have hr := e_297_0
  linear_combination hr

theorem publicBatchWrapper86_f5584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 7) = a (.wire 23 27) * a (.virt 4522) := by
  have c19146 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19147 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19148 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_1
  simp only [← c19146, ← c19147, ← c19148] at e_297_1
  have hr := e_297_1
  linear_combination hr

theorem publicBatchWrapper86_f5585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 11) = a (.wire 23 27) * a (.virt 4523) := by
  have c19149 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19150 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19151 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_2
  simp only [← c19149, ← c19150, ← c19151] at e_297_2
  have hr := e_297_2
  linear_combination hr

theorem publicBatchWrapper86_f5586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 15) = a (.wire 23 27) * a (.virt 4524) := by
  have c19152 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19153 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19154 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_3
  simp only [← c19152, ← c19153, ← c19154] at e_297_3
  have hr := e_297_3
  linear_combination hr

theorem publicBatchWrapper86_f5587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 19) = a (.wire 23 27) * a (.virt 4526) := by
  have c19155 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19156 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19157 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_4
  simp only [← c19155, ← c19156, ← c19157] at e_297_4
  have hr := e_297_4
  linear_combination hr

theorem publicBatchWrapper86_f5588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 23) = a (.wire 23 27) * a (.virt 4527) := by
  have c19158 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19159 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19160 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_5
  simp only [← c19158, ← c19159, ← c19160] at e_297_5
  have hr := e_297_5
  linear_combination hr

theorem publicBatchWrapper86_f5589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 27) = a (.wire 23 27) * a (.virt 4528) := by
  have c19161 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19162 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19163 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_6
  simp only [← c19161, ← c19162, ← c19163] at e_297_6
  have hr := e_297_6
  linear_combination hr

theorem publicBatchWrapper86_f5590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 31) = a (.wire 23 27) * a (.virt 4529) := by
  have c19164 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19165 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19166 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_7
  simp only [← c19164, ← c19165, ← c19166] at e_297_7
  have hr := e_297_7
  linear_combination hr

theorem publicBatchWrapper86_f5591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 35) = a (.wire 23 27) * a (.virt 4531) := by
  have c19167 := (publicBatchWrapper86_copies598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19168 := (publicBatchWrapper86_copies599 a h).1
  have c19169 := (publicBatchWrapper86_copies599 a h).2.1
  have e_297_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_8
  simp only [← c19167, ← c19168, ← c19169] at e_297_8
  have hr := e_297_8
  linear_combination hr

theorem publicBatchWrapper86_f5592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 39) = a (.wire 23 27) * a (.virt 4532) := by
  have c19170 := (publicBatchWrapper86_copies599 a h).2.2.1
  have c19171 := (publicBatchWrapper86_copies599 a h).2.2.2.1
  have c19172 := (publicBatchWrapper86_copies599 a h).2.2.2.2.1
  have e_297_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_9
  simp only [← c19170, ← c19171, ← c19172] at e_297_9
  have hr := e_297_9
  linear_combination hr

theorem publicBatchWrapper86_f5593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 43) = a (.wire 23 27) * a (.virt 4533) := by
  have c19173 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.1
  have c19174 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.1
  have c19175 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.1
  have e_297_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_10
  simp only [← c19173, ← c19174, ← c19175] at e_297_10
  have hr := e_297_10
  linear_combination hr

theorem publicBatchWrapper86_f5594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 47) = a (.wire 23 27) * a (.virt 4534) := by
  have c19176 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.1
  have c19177 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.1
  have c19178 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_297_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_11
  simp only [← c19176, ← c19177, ← c19178] at e_297_11
  have hr := e_297_11
  linear_combination hr

theorem publicBatchWrapper86_f5595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 51) = a (.wire 23 27) * a (.virt 4536) := by
  have c19179 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19180 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19181 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_12
  simp only [← c19179, ← c19180, ← c19181] at e_297_12
  have hr := e_297_12
  linear_combination hr

theorem publicBatchWrapper86_f5596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 55) = a (.wire 23 27) * a (.virt 4537) := by
  have c19182 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19183 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19184 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_13
  simp only [← c19182, ← c19183, ← c19184] at e_297_13
  have hr := e_297_13
  linear_combination hr

theorem publicBatchWrapper86_f5597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 59) = a (.wire 23 27) * a (.virt 4538) := by
  have c19185 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19186 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19187 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_14
  simp only [← c19185, ← c19186, ← c19187] at e_297_14
  have hr := e_297_14
  linear_combination hr

theorem publicBatchWrapper86_f5598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 63) = a (.wire 23 27) * a (.virt 4539) := by
  have c19188 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19189 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19190 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_15
  simp only [← c19188, ← c19189, ← c19190] at e_297_15
  have hr := e_297_15
  linear_combination hr

theorem publicBatchWrapper86_f5599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 67) = a (.wire 23 27) * a (.virt 4541) := by
  have c19191 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19192 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19193 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_16
  simp only [← c19191, ← c19192, ← c19193] at e_297_16
  have hr := e_297_16
  linear_combination hr

theorem publicBatchWrapper86_f5600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 71) = a (.wire 23 27) * a (.virt 4542) := by
  have c19194 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19195 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19196 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_297_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_17
  simp only [← c19194, ← c19195, ← c19196] at e_297_17
  have hr := e_297_17
  linear_combination hr

theorem publicBatchWrapper86_f5601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 75) = a (.wire 23 27) * a (.virt 4543) := by
  have c19197 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19198 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19199 := (publicBatchWrapper86_copies599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_297_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_18
  simp only [← c19197, ← c19198, ← c19199] at e_297_18
  have hr := e_297_18
  linear_combination hr

theorem publicBatchWrapper86_f5602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 297 79) = a (.wire 23 27) * a (.virt 4544) := by
  have c19200 := (publicBatchWrapper86_copies600 a h).1
  have c19201 := (publicBatchWrapper86_copies600 a h).2.1
  have c19202 := (publicBatchWrapper86_copies600 a h).2.2.1
  have e_297_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row297 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_297_19
  simp only [← c19200, ← c19201, ← c19202] at e_297_19
  have hr := e_297_19
  linear_combination hr

theorem publicBatchWrapper86_f5603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 3) = a (.wire 23 27) * a (.virt 4546) := by
  have c19203 := (publicBatchWrapper86_copies600 a h).2.2.2.1
  have c19204 := (publicBatchWrapper86_copies600 a h).2.2.2.2.1
  have c19205 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.1
  have e_298_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_0
  simp only [← c19203, ← c19204, ← c19205] at e_298_0
  have hr := e_298_0
  linear_combination hr

theorem publicBatchWrapper86_f5604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 7) = a (.wire 23 27) * a (.virt 4547) := by
  have c19206 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.1
  have c19207 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.1
  have c19208 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.1
  have e_298_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_1
  simp only [← c19206, ← c19207, ← c19208] at e_298_1
  have hr := e_298_1
  linear_combination hr

theorem publicBatchWrapper86_f5605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 11) = a (.wire 23 27) * a (.virt 4548) := by
  have c19209 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.1
  have c19210 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19211 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_2
  simp only [← c19209, ← c19210, ← c19211] at e_298_2
  have hr := e_298_2
  linear_combination hr

theorem publicBatchWrapper86_f5606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 15) = a (.wire 23 27) * a (.virt 4549) := by
  have c19212 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19213 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19214 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_3
  simp only [← c19212, ← c19213, ← c19214] at e_298_3
  have hr := e_298_3
  linear_combination hr

theorem publicBatchWrapper86_f5607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 19) = a (.wire 23 27) * a (.virt 4551) := by
  have c19215 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19216 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19217 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_4
  simp only [← c19215, ← c19216, ← c19217] at e_298_4
  have hr := e_298_4
  linear_combination hr

theorem publicBatchWrapper86_f5608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 23) = a (.wire 23 27) * a (.virt 4552) := by
  have c19218 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19219 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19220 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_5
  simp only [← c19218, ← c19219, ← c19220] at e_298_5
  have hr := e_298_5
  linear_combination hr

theorem publicBatchWrapper86_f5609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 27) = a (.wire 23 27) * a (.virt 4553) := by
  have c19221 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19222 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19223 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_6
  simp only [← c19221, ← c19222, ← c19223] at e_298_6
  have hr := e_298_6
  linear_combination hr

theorem publicBatchWrapper86_f5610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 31) = a (.wire 23 27) * a (.virt 4554) := by
  have c19224 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19225 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19226 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_7
  simp only [← c19224, ← c19225, ← c19226] at e_298_7
  have hr := e_298_7
  linear_combination hr

theorem publicBatchWrapper86_f5611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 35) = a (.wire 23 27) * a (.virt 4556) := by
  have c19227 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19228 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19229 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_8
  simp only [← c19227, ← c19228, ← c19229] at e_298_8
  have hr := e_298_8
  linear_combination hr

theorem publicBatchWrapper86_f5612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 39) = a (.wire 23 27) * a (.virt 4557) := by
  have c19230 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19231 := (publicBatchWrapper86_copies600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19232 := (publicBatchWrapper86_copies601 a h).1
  have e_298_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_9
  simp only [← c19230, ← c19231, ← c19232] at e_298_9
  have hr := e_298_9
  linear_combination hr

theorem publicBatchWrapper86_f5613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 43) = a (.wire 23 27) * a (.virt 4558) := by
  have c19233 := (publicBatchWrapper86_copies601 a h).2.1
  have c19234 := (publicBatchWrapper86_copies601 a h).2.2.1
  have c19235 := (publicBatchWrapper86_copies601 a h).2.2.2.1
  have e_298_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_10
  simp only [← c19233, ← c19234, ← c19235] at e_298_10
  have hr := e_298_10
  linear_combination hr

theorem publicBatchWrapper86_f5614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 47) = a (.wire 23 27) * a (.virt 4559) := by
  have c19236 := (publicBatchWrapper86_copies601 a h).2.2.2.2.1
  have c19237 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.1
  have c19238 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.1
  have e_298_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_11
  simp only [← c19236, ← c19237, ← c19238] at e_298_11
  have hr := e_298_11
  linear_combination hr

theorem publicBatchWrapper86_f5615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 51) = a (.wire 23 27) * a (.virt 4561) := by
  have c19239 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.1
  have c19240 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.1
  have c19241 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.1
  have e_298_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_12
  simp only [← c19239, ← c19240, ← c19241] at e_298_12
  have hr := e_298_12
  linear_combination hr

theorem publicBatchWrapper86_f5616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 55) = a (.wire 23 27) * a (.virt 4562) := by
  have c19242 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19243 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19244 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_13
  simp only [← c19242, ← c19243, ← c19244] at e_298_13
  have hr := e_298_13
  linear_combination hr

theorem publicBatchWrapper86_f5617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 59) = a (.wire 23 27) * a (.virt 4563) := by
  have c19245 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19246 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19247 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_14
  simp only [← c19245, ← c19246, ← c19247] at e_298_14
  have hr := e_298_14
  linear_combination hr

theorem publicBatchWrapper86_f5618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 63) = a (.wire 23 27) * a (.virt 4564) := by
  have c19248 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19249 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19250 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_15
  simp only [← c19248, ← c19249, ← c19250] at e_298_15
  have hr := e_298_15
  linear_combination hr

theorem publicBatchWrapper86_f5619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 67) = a (.wire 23 27) * a (.virt 4566) := by
  have c19251 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19252 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19253 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_16
  simp only [← c19251, ← c19252, ← c19253] at e_298_16
  have hr := e_298_16
  linear_combination hr

theorem publicBatchWrapper86_f5620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 71) = a (.wire 23 27) * a (.virt 4567) := by
  have c19254 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19255 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19256 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_17
  simp only [← c19254, ← c19255, ← c19256] at e_298_17
  have hr := e_298_17
  linear_combination hr

theorem publicBatchWrapper86_f5621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 75) = a (.wire 23 27) * a (.virt 4568) := by
  have c19257 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19258 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19259 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_18
  simp only [← c19257, ← c19258, ← c19259] at e_298_18
  have hr := e_298_18
  linear_combination hr

theorem publicBatchWrapper86_f5622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 298 79) = a (.wire 23 27) * a (.virt 4569) := by
  have c19260 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19261 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19262 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_298_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row298 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_298_19
  simp only [← c19260, ← c19261, ← c19262] at e_298_19
  have hr := e_298_19
  linear_combination hr

theorem publicBatchWrapper86_f5623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 3) = a (.wire 23 63) * a (.virt 4611) := by
  have c19263 := (publicBatchWrapper86_copies601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19264 := (publicBatchWrapper86_copies602 a h).1
  have c19265 := (publicBatchWrapper86_copies602 a h).2.1
  have e_299_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_0
  simp only [← c19263, ← c19264, ← c19265] at e_299_0
  have hr := e_299_0
  linear_combination hr

theorem publicBatchWrapper86_f5624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 7) = a (.wire 23 63) * a (.virt 4612) := by
  have c19266 := (publicBatchWrapper86_copies602 a h).2.2.1
  have c19267 := (publicBatchWrapper86_copies602 a h).2.2.2.1
  have c19268 := (publicBatchWrapper86_copies602 a h).2.2.2.2.1
  have e_299_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_1
  simp only [← c19266, ← c19267, ← c19268] at e_299_1
  have hr := e_299_1
  linear_combination hr

theorem publicBatchWrapper86_f5625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 11) = a (.wire 23 63) * a (.virt 4613) := by
  have c19269 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.1
  have c19270 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.1
  have c19271 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.1
  have e_299_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_2
  simp only [← c19269, ← c19270, ← c19271] at e_299_2
  have hr := e_299_2
  linear_combination hr

theorem publicBatchWrapper86_f5626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 15) = a (.wire 23 63) * a (.virt 4614) := by
  have c19272 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.1
  have c19273 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.1
  have c19274 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_299_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_3
  simp only [← c19272, ← c19273, ← c19274] at e_299_3
  have hr := e_299_3
  linear_combination hr

theorem publicBatchWrapper86_f5627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 19) = a (.wire 23 63) * a (.virt 4616) := by
  have c19275 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19276 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19277 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_4
  simp only [← c19275, ← c19276, ← c19277] at e_299_4
  have hr := e_299_4
  linear_combination hr

theorem publicBatchWrapper86_f5628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 23) = a (.wire 23 63) * a (.virt 4617) := by
  have c19278 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19279 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19280 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_5
  simp only [← c19278, ← c19279, ← c19280] at e_299_5
  have hr := e_299_5
  linear_combination hr

theorem publicBatchWrapper86_f5629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 27) = a (.wire 23 63) * a (.virt 4618) := by
  have c19281 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19282 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19283 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_6
  simp only [← c19281, ← c19282, ← c19283] at e_299_6
  have hr := e_299_6
  linear_combination hr

theorem publicBatchWrapper86_f5630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 31) = a (.wire 23 63) * a (.virt 4619) := by
  have c19284 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19285 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19286 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_7
  simp only [← c19284, ← c19285, ← c19286] at e_299_7
  have hr := e_299_7
  linear_combination hr

theorem publicBatchWrapper86_f5631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 35) = a (.wire 23 63) * a (.virt 4621) := by
  have c19287 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19288 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19289 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_8
  simp only [← c19287, ← c19288, ← c19289] at e_299_8
  have hr := e_299_8
  linear_combination hr

theorem publicBatchWrapper86_f5632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 39) = a (.wire 23 63) * a (.virt 4622) := by
  have c19290 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19291 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19292 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_9
  simp only [← c19290, ← c19291, ← c19292] at e_299_9
  have hr := e_299_9
  linear_combination hr

theorem publicBatchWrapper86_f5633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 43) = a (.wire 23 63) * a (.virt 4623) := by
  have c19293 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19294 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19295 := (publicBatchWrapper86_copies602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_299_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_10
  simp only [← c19293, ← c19294, ← c19295] at e_299_10
  have hr := e_299_10
  linear_combination hr

theorem publicBatchWrapper86_f5634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 47) = a (.wire 23 63) * a (.virt 4624) := by
  have c19296 := (publicBatchWrapper86_copies603 a h).1
  have c19297 := (publicBatchWrapper86_copies603 a h).2.1
  have c19298 := (publicBatchWrapper86_copies603 a h).2.2.1
  have e_299_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_11
  simp only [← c19296, ← c19297, ← c19298] at e_299_11
  have hr := e_299_11
  linear_combination hr

theorem publicBatchWrapper86_f5635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 51) = a (.wire 23 63) * a (.virt 4626) := by
  have c19299 := (publicBatchWrapper86_copies603 a h).2.2.2.1
  have c19300 := (publicBatchWrapper86_copies603 a h).2.2.2.2.1
  have c19301 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.1
  have e_299_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_12
  simp only [← c19299, ← c19300, ← c19301] at e_299_12
  have hr := e_299_12
  linear_combination hr

theorem publicBatchWrapper86_f5636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 55) = a (.wire 23 63) * a (.virt 4627) := by
  have c19302 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.1
  have c19303 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.1
  have c19304 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.1
  have e_299_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_13
  simp only [← c19302, ← c19303, ← c19304] at e_299_13
  have hr := e_299_13
  linear_combination hr

theorem publicBatchWrapper86_f5637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 59) = a (.wire 23 63) * a (.virt 4628) := by
  have c19305 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.1
  have c19306 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19307 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_14
  simp only [← c19305, ← c19306, ← c19307] at e_299_14
  have hr := e_299_14
  linear_combination hr

theorem publicBatchWrapper86_f5638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 63) = a (.wire 23 63) * a (.virt 4629) := by
  have c19308 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19309 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19310 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_15
  simp only [← c19308, ← c19309, ← c19310] at e_299_15
  have hr := e_299_15
  linear_combination hr

theorem publicBatchWrapper86_f5639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 67) = a (.wire 23 63) * a (.virt 4631) := by
  have c19311 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19312 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19313 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_16
  simp only [← c19311, ← c19312, ← c19313] at e_299_16
  have hr := e_299_16
  linear_combination hr

theorem publicBatchWrapper86_f5640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 71) = a (.wire 23 63) * a (.virt 4632) := by
  have c19314 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19315 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19316 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_17
  simp only [← c19314, ← c19315, ← c19316] at e_299_17
  have hr := e_299_17
  linear_combination hr

theorem publicBatchWrapper86_f5641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 75) = a (.wire 23 63) * a (.virt 4633) := by
  have c19317 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19318 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19319 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_18
  simp only [← c19317, ← c19318, ← c19319] at e_299_18
  have hr := e_299_18
  linear_combination hr

theorem publicBatchWrapper86_f5642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 299 79) = a (.wire 23 63) * a (.virt 4634) := by
  have c19320 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19321 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19322 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_299_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row299 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_299_19
  simp only [← c19320, ← c19321, ← c19322] at e_299_19
  have hr := e_299_19
  linear_combination hr

theorem publicBatchWrapper86_f5643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 3) = a (.wire 23 63) * a (.virt 4636) := by
  have c19323 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19324 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19325 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_0
  simp only [← c19323, ← c19324, ← c19325] at e_300_0
  have hr := e_300_0
  linear_combination hr

theorem publicBatchWrapper86_f5644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 7) = a (.wire 23 63) * a (.virt 4637) := by
  have c19326 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19327 := (publicBatchWrapper86_copies603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19328 := (publicBatchWrapper86_copies604 a h).1
  have e_300_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_1
  simp only [← c19326, ← c19327, ← c19328] at e_300_1
  have hr := e_300_1
  linear_combination hr

theorem publicBatchWrapper86_f5645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 11) = a (.wire 23 63) * a (.virt 4638) := by
  have c19329 := (publicBatchWrapper86_copies604 a h).2.1
  have c19330 := (publicBatchWrapper86_copies604 a h).2.2.1
  have c19331 := (publicBatchWrapper86_copies604 a h).2.2.2.1
  have e_300_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_2
  simp only [← c19329, ← c19330, ← c19331] at e_300_2
  have hr := e_300_2
  linear_combination hr

theorem publicBatchWrapper86_f5646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 15) = a (.wire 23 63) * a (.virt 4639) := by
  have c19332 := (publicBatchWrapper86_copies604 a h).2.2.2.2.1
  have c19333 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.1
  have c19334 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.1
  have e_300_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_3
  simp only [← c19332, ← c19333, ← c19334] at e_300_3
  have hr := e_300_3
  linear_combination hr

theorem publicBatchWrapper86_f5647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 19) = a (.wire 23 63) * a (.virt 4641) := by
  have c19335 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.1
  have c19336 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.1
  have c19337 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.1
  have e_300_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_4
  simp only [← c19335, ← c19336, ← c19337] at e_300_4
  have hr := e_300_4
  linear_combination hr

theorem publicBatchWrapper86_f5648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 23) = a (.wire 23 63) * a (.virt 4642) := by
  have c19338 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19339 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19340 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_5
  simp only [← c19338, ← c19339, ← c19340] at e_300_5
  have hr := e_300_5
  linear_combination hr

theorem publicBatchWrapper86_f5649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 27) = a (.wire 23 63) * a (.virt 4643) := by
  have c19341 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19342 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19343 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_6
  simp only [← c19341, ← c19342, ← c19343] at e_300_6
  have hr := e_300_6
  linear_combination hr

theorem publicBatchWrapper86_f5650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 31) = a (.wire 23 63) * a (.virt 4644) := by
  have c19344 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19345 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19346 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_7
  simp only [← c19344, ← c19345, ← c19346] at e_300_7
  have hr := e_300_7
  linear_combination hr

theorem publicBatchWrapper86_f5651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 35) = a (.wire 23 63) * a (.virt 4646) := by
  have c19347 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19348 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19349 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_8
  simp only [← c19347, ← c19348, ← c19349] at e_300_8
  have hr := e_300_8
  linear_combination hr

theorem publicBatchWrapper86_f5652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 39) = a (.wire 23 63) * a (.virt 4647) := by
  have c19350 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19351 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19352 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_9
  simp only [← c19350, ← c19351, ← c19352] at e_300_9
  have hr := e_300_9
  linear_combination hr

theorem publicBatchWrapper86_f5653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 43) = a (.wire 23 63) * a (.virt 4648) := by
  have c19353 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19354 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19355 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_10
  simp only [← c19353, ← c19354, ← c19355] at e_300_10
  have hr := e_300_10
  linear_combination hr

theorem publicBatchWrapper86_f5654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 47) = a (.wire 23 63) * a (.virt 4649) := by
  have c19356 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19357 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19358 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_11
  simp only [← c19356, ← c19357, ← c19358] at e_300_11
  have hr := e_300_11
  linear_combination hr

theorem publicBatchWrapper86_f5655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 51) = a (.wire 23 63) * a (.virt 4651) := by
  have c19359 := (publicBatchWrapper86_copies604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19360 := (publicBatchWrapper86_copies605 a h).1
  have c19361 := (publicBatchWrapper86_copies605 a h).2.1
  have e_300_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_12
  simp only [← c19359, ← c19360, ← c19361] at e_300_12
  have hr := e_300_12
  linear_combination hr

theorem publicBatchWrapper86_f5656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 55) = a (.wire 23 63) * a (.virt 4652) := by
  have c19362 := (publicBatchWrapper86_copies605 a h).2.2.1
  have c19363 := (publicBatchWrapper86_copies605 a h).2.2.2.1
  have c19364 := (publicBatchWrapper86_copies605 a h).2.2.2.2.1
  have e_300_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_13
  simp only [← c19362, ← c19363, ← c19364] at e_300_13
  have hr := e_300_13
  linear_combination hr

theorem publicBatchWrapper86_f5657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 59) = a (.wire 23 63) * a (.virt 4653) := by
  have c19365 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.1
  have c19366 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.1
  have c19367 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.1
  have e_300_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_14
  simp only [← c19365, ← c19366, ← c19367] at e_300_14
  have hr := e_300_14
  linear_combination hr

theorem publicBatchWrapper86_f5658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 63) = a (.wire 23 63) * a (.virt 4654) := by
  have c19368 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.1
  have c19369 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.1
  have c19370 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_300_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_15
  simp only [← c19368, ← c19369, ← c19370] at e_300_15
  have hr := e_300_15
  linear_combination hr

theorem publicBatchWrapper86_f5659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 67) = a (.wire 23 63) * a (.virt 4656) := by
  have c19371 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19372 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19373 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_16
  simp only [← c19371, ← c19372, ← c19373] at e_300_16
  have hr := e_300_16
  linear_combination hr

theorem publicBatchWrapper86_f5660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 71) = a (.wire 23 63) * a (.virt 4657) := by
  have c19374 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19375 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19376 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_17
  simp only [← c19374, ← c19375, ← c19376] at e_300_17
  have hr := e_300_17
  linear_combination hr

theorem publicBatchWrapper86_f5661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 75) = a (.wire 23 63) * a (.virt 4658) := by
  have c19377 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19378 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19379 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_18
  simp only [← c19377, ← c19378, ← c19379] at e_300_18
  have hr := e_300_18
  linear_combination hr

theorem publicBatchWrapper86_f5662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 300 79) = a (.wire 23 63) * a (.virt 4659) := by
  have c19380 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19381 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19382 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_300_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row300 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_300_19
  simp only [← c19380, ← c19381, ← c19382] at e_300_19
  have hr := e_300_19
  linear_combination hr

theorem publicBatchWrapper86_f5663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 3) = a (.wire 23 63) * a (.virt 4661) := by
  have c19383 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19384 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19385 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_0
  simp only [← c19383, ← c19384, ← c19385] at e_301_0
  have hr := e_301_0
  linear_combination hr

theorem publicBatchWrapper86_f5664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 7) = a (.wire 23 63) * a (.virt 4662) := by
  have c19386 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19387 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19388 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_1
  simp only [← c19386, ← c19387, ← c19388] at e_301_1
  have hr := e_301_1
  linear_combination hr

theorem publicBatchWrapper86_f5665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 11) = a (.wire 23 63) * a (.virt 4663) := by
  have c19389 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19390 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19391 := (publicBatchWrapper86_copies605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_301_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_2
  simp only [← c19389, ← c19390, ← c19391] at e_301_2
  have hr := e_301_2
  linear_combination hr

theorem publicBatchWrapper86_f5666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 15) = a (.wire 23 63) * a (.virt 4664) := by
  have c19392 := (publicBatchWrapper86_copies606 a h).1
  have c19393 := (publicBatchWrapper86_copies606 a h).2.1
  have c19394 := (publicBatchWrapper86_copies606 a h).2.2.1
  have e_301_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_3
  simp only [← c19392, ← c19393, ← c19394] at e_301_3
  have hr := e_301_3
  linear_combination hr

theorem publicBatchWrapper86_f5667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 19) = a (.wire 23 63) * a (.virt 4666) := by
  have c19395 := (publicBatchWrapper86_copies606 a h).2.2.2.1
  have c19396 := (publicBatchWrapper86_copies606 a h).2.2.2.2.1
  have c19397 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.1
  have e_301_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_4
  simp only [← c19395, ← c19396, ← c19397] at e_301_4
  have hr := e_301_4
  linear_combination hr

theorem publicBatchWrapper86_f5668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 23) = a (.wire 23 63) * a (.virt 4667) := by
  have c19398 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.1
  have c19399 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.1
  have c19400 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.1
  have e_301_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_5
  simp only [← c19398, ← c19399, ← c19400] at e_301_5
  have hr := e_301_5
  linear_combination hr

theorem publicBatchWrapper86_f5669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 27) = a (.wire 23 63) * a (.virt 4668) := by
  have c19401 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.1
  have c19402 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19403 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_6
  simp only [← c19401, ← c19402, ← c19403] at e_301_6
  have hr := e_301_6
  linear_combination hr

theorem publicBatchWrapper86_f5670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 31) = a (.wire 23 63) * a (.virt 4669) := by
  have c19404 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19405 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19406 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_7
  simp only [← c19404, ← c19405, ← c19406] at e_301_7
  have hr := e_301_7
  linear_combination hr

theorem publicBatchWrapper86_f5671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 35) = a (.wire 23 63) * a (.virt 4671) := by
  have c19407 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19408 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19409 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_8
  simp only [← c19407, ← c19408, ← c19409] at e_301_8
  have hr := e_301_8
  linear_combination hr

theorem publicBatchWrapper86_f5672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 39) = a (.wire 23 63) * a (.virt 4672) := by
  have c19410 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19411 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19412 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_9
  simp only [← c19410, ← c19411, ← c19412] at e_301_9
  have hr := e_301_9
  linear_combination hr

theorem publicBatchWrapper86_f5673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 43) = a (.wire 23 63) * a (.virt 4673) := by
  have c19413 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19414 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19415 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_10
  simp only [← c19413, ← c19414, ← c19415] at e_301_10
  have hr := e_301_10
  linear_combination hr

theorem publicBatchWrapper86_f5674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 47) = a (.wire 23 63) * a (.virt 4674) := by
  have c19416 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19417 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19418 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_11
  simp only [← c19416, ← c19417, ← c19418] at e_301_11
  have hr := e_301_11
  linear_combination hr

theorem publicBatchWrapper86_f5675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 51) = a (.wire 23 63) * a (.virt 4676) := by
  have c19419 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19420 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19421 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_12
  simp only [← c19419, ← c19420, ← c19421] at e_301_12
  have hr := e_301_12
  linear_combination hr

theorem publicBatchWrapper86_f5676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 55) = a (.wire 23 63) * a (.virt 4677) := by
  have c19422 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19423 := (publicBatchWrapper86_copies606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19424 := (publicBatchWrapper86_copies607 a h).1
  have e_301_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_13
  simp only [← c19422, ← c19423, ← c19424] at e_301_13
  have hr := e_301_13
  linear_combination hr

theorem publicBatchWrapper86_f5677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 59) = a (.wire 23 63) * a (.virt 4678) := by
  have c19425 := (publicBatchWrapper86_copies607 a h).2.1
  have c19426 := (publicBatchWrapper86_copies607 a h).2.2.1
  have c19427 := (publicBatchWrapper86_copies607 a h).2.2.2.1
  have e_301_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_14
  simp only [← c19425, ← c19426, ← c19427] at e_301_14
  have hr := e_301_14
  linear_combination hr

theorem publicBatchWrapper86_f5678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 63) = a (.wire 23 63) * a (.virt 4679) := by
  have c19428 := (publicBatchWrapper86_copies607 a h).2.2.2.2.1
  have c19429 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.1
  have c19430 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.1
  have e_301_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_15
  simp only [← c19428, ← c19429, ← c19430] at e_301_15
  have hr := e_301_15
  linear_combination hr

theorem publicBatchWrapper86_f5679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 67) = a (.wire 23 63) * a (.virt 4681) := by
  have c19431 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.1
  have c19432 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.1
  have c19433 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.1
  have e_301_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_16
  simp only [← c19431, ← c19432, ← c19433] at e_301_16
  have hr := e_301_16
  linear_combination hr

theorem publicBatchWrapper86_f5680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 71) = a (.wire 23 63) * a (.virt 4682) := by
  have c19434 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19435 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19436 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_17
  simp only [← c19434, ← c19435, ← c19436] at e_301_17
  have hr := e_301_17
  linear_combination hr

theorem publicBatchWrapper86_f5681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 75) = a (.wire 23 63) * a (.virt 4683) := by
  have c19437 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19438 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19439 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_18
  simp only [← c19437, ← c19438, ← c19439] at e_301_18
  have hr := e_301_18
  linear_combination hr

theorem publicBatchWrapper86_f5682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 301 79) = a (.wire 23 63) * a (.virt 4684) := by
  have c19440 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19441 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19442 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_301_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row301 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_301_19
  simp only [← c19440, ← c19441, ← c19442] at e_301_19
  have hr := e_301_19
  linear_combination hr

theorem publicBatchWrapper86_f5683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 3) = a (.wire 23 63) * a (.virt 4686) := by
  have c19443 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19444 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19445 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_0
  simp only [← c19443, ← c19444, ← c19445] at e_302_0
  have hr := e_302_0
  linear_combination hr

theorem publicBatchWrapper86_f5684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 7) = a (.wire 23 63) * a (.virt 4687) := by
  have c19446 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19447 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19448 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_1
  simp only [← c19446, ← c19447, ← c19448] at e_302_1
  have hr := e_302_1
  linear_combination hr

theorem publicBatchWrapper86_f5685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 11) = a (.wire 23 63) * a (.virt 4688) := by
  have c19449 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19450 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19451 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_2
  simp only [← c19449, ← c19450, ← c19451] at e_302_2
  have hr := e_302_2
  linear_combination hr

theorem publicBatchWrapper86_f5686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 15) = a (.wire 23 63) * a (.virt 4689) := by
  have c19452 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19453 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19454 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_3
  simp only [← c19452, ← c19453, ← c19454] at e_302_3
  have hr := e_302_3
  linear_combination hr

theorem publicBatchWrapper86_f5687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 19) = a (.wire 23 63) * a (.virt 4691) := by
  have c19455 := (publicBatchWrapper86_copies607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19456 := (publicBatchWrapper86_copies608 a h).1
  have c19457 := (publicBatchWrapper86_copies608 a h).2.1
  have e_302_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_4
  simp only [← c19455, ← c19456, ← c19457] at e_302_4
  have hr := e_302_4
  linear_combination hr

theorem publicBatchWrapper86_f5688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 23) = a (.wire 23 63) * a (.virt 4692) := by
  have c19458 := (publicBatchWrapper86_copies608 a h).2.2.1
  have c19459 := (publicBatchWrapper86_copies608 a h).2.2.2.1
  have c19460 := (publicBatchWrapper86_copies608 a h).2.2.2.2.1
  have e_302_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_5
  simp only [← c19458, ← c19459, ← c19460] at e_302_5
  have hr := e_302_5
  linear_combination hr

theorem publicBatchWrapper86_f5689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 27) = a (.wire 23 63) * a (.virt 4693) := by
  have c19461 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.1
  have c19462 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.1
  have c19463 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.1
  have e_302_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_6
  simp only [← c19461, ← c19462, ← c19463] at e_302_6
  have hr := e_302_6
  linear_combination hr

theorem publicBatchWrapper86_f5690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 31) = a (.wire 23 63) * a (.virt 4694) := by
  have c19464 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.1
  have c19465 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.1
  have c19466 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_302_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_7
  simp only [← c19464, ← c19465, ← c19466] at e_302_7
  have hr := e_302_7
  linear_combination hr

theorem publicBatchWrapper86_f5691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 35) = a (.wire 23 63) * a (.virt 4696) := by
  have c19467 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19468 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19469 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_8
  simp only [← c19467, ← c19468, ← c19469] at e_302_8
  have hr := e_302_8
  linear_combination hr

theorem publicBatchWrapper86_f5692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 39) = a (.wire 23 63) * a (.virt 4697) := by
  have c19470 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19471 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19472 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_9
  simp only [← c19470, ← c19471, ← c19472] at e_302_9
  have hr := e_302_9
  linear_combination hr

theorem publicBatchWrapper86_f5693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 43) = a (.wire 23 63) * a (.virt 4698) := by
  have c19473 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19474 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19475 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_10
  simp only [← c19473, ← c19474, ← c19475] at e_302_10
  have hr := e_302_10
  linear_combination hr

theorem publicBatchWrapper86_f5694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 47) = a (.wire 23 63) * a (.virt 4699) := by
  have c19476 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19477 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19478 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_11
  simp only [← c19476, ← c19477, ← c19478] at e_302_11
  have hr := e_302_11
  linear_combination hr

theorem publicBatchWrapper86_f5695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 51) = a (.wire 23 63) * a (.virt 4701) := by
  have c19479 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19480 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19481 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_12
  simp only [← c19479, ← c19480, ← c19481] at e_302_12
  have hr := e_302_12
  linear_combination hr

theorem publicBatchWrapper86_f5696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 55) = a (.wire 23 63) * a (.virt 4702) := by
  have c19482 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19483 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19484 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_13
  simp only [← c19482, ← c19483, ← c19484] at e_302_13
  have hr := e_302_13
  linear_combination hr

theorem publicBatchWrapper86_f5697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 59) = a (.wire 23 63) * a (.virt 4703) := by
  have c19485 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19486 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19487 := (publicBatchWrapper86_copies608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_302_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_14
  simp only [← c19485, ← c19486, ← c19487] at e_302_14
  have hr := e_302_14
  linear_combination hr

theorem publicBatchWrapper86_f5698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 63) = a (.wire 23 63) * a (.virt 4704) := by
  have c19488 := (publicBatchWrapper86_copies609 a h).1
  have c19489 := (publicBatchWrapper86_copies609 a h).2.1
  have c19490 := (publicBatchWrapper86_copies609 a h).2.2.1
  have e_302_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_15
  simp only [← c19488, ← c19489, ← c19490] at e_302_15
  have hr := e_302_15
  linear_combination hr

theorem publicBatchWrapper86_f5699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 67) = a (.wire 23 63) * a (.virt 4706) := by
  have c19491 := (publicBatchWrapper86_copies609 a h).2.2.2.1
  have c19492 := (publicBatchWrapper86_copies609 a h).2.2.2.2.1
  have c19493 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.1
  have e_302_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_16
  simp only [← c19491, ← c19492, ← c19493] at e_302_16
  have hr := e_302_16
  linear_combination hr

theorem publicBatchWrapper86_f5700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 71) = a (.wire 23 63) * a (.virt 4707) := by
  have c19494 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.1
  have c19495 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.1
  have c19496 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.1
  have e_302_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_17
  simp only [← c19494, ← c19495, ← c19496] at e_302_17
  have hr := e_302_17
  linear_combination hr

theorem publicBatchWrapper86_f5701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 75) = a (.wire 23 63) * a (.virt 4708) := by
  have c19497 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.1
  have c19498 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19499 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_18
  simp only [← c19497, ← c19498, ← c19499] at e_302_18
  have hr := e_302_18
  linear_combination hr

theorem publicBatchWrapper86_f5702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 302 79) = a (.wire 23 63) * a (.virt 4709) := by
  have c19500 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19501 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19502 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_302_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row302 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_302_19
  simp only [← c19500, ← c19501, ← c19502] at e_302_19
  have hr := e_302_19
  linear_combination hr

theorem publicBatchWrapper86_f5703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 3) = a (.wire 23 63) * a (.virt 4711) := by
  have c19503 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19504 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19505 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_0
  simp only [← c19503, ← c19504, ← c19505] at e_303_0
  have hr := e_303_0
  linear_combination hr

theorem publicBatchWrapper86_f5704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 7) = a (.wire 23 63) * a (.virt 4712) := by
  have c19506 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19507 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19508 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_1
  simp only [← c19506, ← c19507, ← c19508] at e_303_1
  have hr := e_303_1
  linear_combination hr

theorem publicBatchWrapper86_f5705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 11) = a (.wire 23 63) * a (.virt 4713) := by
  have c19509 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19510 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19511 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_2
  simp only [← c19509, ← c19510, ← c19511] at e_303_2
  have hr := e_303_2
  linear_combination hr

theorem publicBatchWrapper86_f5706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 15) = a (.wire 23 63) * a (.virt 4714) := by
  have c19512 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19513 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19514 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_3
  simp only [← c19512, ← c19513, ← c19514] at e_303_3
  have hr := e_303_3
  linear_combination hr

theorem publicBatchWrapper86_f5707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 19) = a (.wire 23 63) * a (.virt 4716) := by
  have c19515 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19516 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19517 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_4
  simp only [← c19515, ← c19516, ← c19517] at e_303_4
  have hr := e_303_4
  linear_combination hr

theorem publicBatchWrapper86_f5708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 23) = a (.wire 23 63) * a (.virt 4717) := by
  have c19518 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19519 := (publicBatchWrapper86_copies609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19520 := (publicBatchWrapper86_copies610 a h).1
  have e_303_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_5
  simp only [← c19518, ← c19519, ← c19520] at e_303_5
  have hr := e_303_5
  linear_combination hr

theorem publicBatchWrapper86_f5709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 27) = a (.wire 23 63) * a (.virt 4718) := by
  have c19521 := (publicBatchWrapper86_copies610 a h).2.1
  have c19522 := (publicBatchWrapper86_copies610 a h).2.2.1
  have c19523 := (publicBatchWrapper86_copies610 a h).2.2.2.1
  have e_303_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_6
  simp only [← c19521, ← c19522, ← c19523] at e_303_6
  have hr := e_303_6
  linear_combination hr

theorem publicBatchWrapper86_f5710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 31) = a (.wire 23 63) * a (.virt 4719) := by
  have c19524 := (publicBatchWrapper86_copies610 a h).2.2.2.2.1
  have c19525 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.1
  have c19526 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.1
  have e_303_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_7
  simp only [← c19524, ← c19525, ← c19526] at e_303_7
  have hr := e_303_7
  linear_combination hr

end Plonky2Spec.Generated
