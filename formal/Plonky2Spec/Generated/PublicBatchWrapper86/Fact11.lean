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

theorem publicBatchWrapper86_f10711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 35) = a (.wire 50 75) * a (.virt 10042) := by
  have c34527 := (publicBatchWrapper86_copies1078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34528 := (publicBatchWrapper86_copies1079 a h).1
  have c34529 := (publicBatchWrapper86_copies1079 a h).2.1
  have e_553_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_8
  simp only [← c34527, ← c34528, ← c34529] at e_553_8
  have hr := e_553_8
  linear_combination hr

theorem publicBatchWrapper86_f10712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 39) = a (.wire 50 75) * a (.virt 10043) := by
  have c34530 := (publicBatchWrapper86_copies1079 a h).2.2.1
  have c34531 := (publicBatchWrapper86_copies1079 a h).2.2.2.1
  have c34532 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.1
  have e_553_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_9
  simp only [← c34530, ← c34531, ← c34532] at e_553_9
  have hr := e_553_9
  linear_combination hr

theorem publicBatchWrapper86_f10713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 43) = a (.wire 50 75) * a (.virt 10044) := by
  have c34533 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.1
  have c34534 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.1
  have c34535 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.1
  have e_553_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_10
  simp only [← c34533, ← c34534, ← c34535] at e_553_10
  have hr := e_553_10
  linear_combination hr

theorem publicBatchWrapper86_f10714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 47) = a (.wire 50 75) * a (.virt 10045) := by
  have c34536 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.1
  have c34537 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.1
  have c34538 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_553_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_11
  simp only [← c34536, ← c34537, ← c34538] at e_553_11
  have hr := e_553_11
  linear_combination hr

theorem publicBatchWrapper86_f10715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 51) = a (.wire 50 75) * a (.virt 10046) := by
  have c34539 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34540 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34541 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_12
  simp only [← c34539, ← c34540, ← c34541] at e_553_12
  have hr := e_553_12
  linear_combination hr

theorem publicBatchWrapper86_f10716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 55) = a (.wire 50 75) * a (.virt 10047) := by
  have c34542 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34543 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34544 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_13
  simp only [← c34542, ← c34543, ← c34544] at e_553_13
  have hr := e_553_13
  linear_combination hr

theorem publicBatchWrapper86_f10717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 59) = a (.wire 50 75) * a (.virt 10048) := by
  have c34545 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34546 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34547 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_14
  simp only [← c34545, ← c34546, ← c34547] at e_553_14
  have hr := e_553_14
  linear_combination hr

theorem publicBatchWrapper86_f10718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 63) = a (.wire 50 75) * a (.virt 10049) := by
  have c34548 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34549 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34550 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_15
  simp only [← c34548, ← c34549, ← c34550] at e_553_15
  have hr := e_553_15
  linear_combination hr

theorem publicBatchWrapper86_f10719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 67) = a (.wire 50 75) * a (.virt 10050) := by
  have c34551 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34552 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34553 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_16
  simp only [← c34551, ← c34552, ← c34553] at e_553_16
  have hr := e_553_16
  linear_combination hr

theorem publicBatchWrapper86_f10720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 71) = a (.wire 50 75) * a (.virt 10051) := by
  have c34554 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34555 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34556 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_553_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_17
  simp only [← c34554, ← c34555, ← c34556] at e_553_17
  have hr := e_553_17
  linear_combination hr

theorem publicBatchWrapper86_f10721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 75) = a (.wire 50 75) * a (.virt 10052) := by
  have c34557 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34558 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34559 := (publicBatchWrapper86_copies1079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_553_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_18
  simp only [← c34557, ← c34558, ← c34559] at e_553_18
  have hr := e_553_18
  linear_combination hr

theorem publicBatchWrapper86_f10722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 553 79) = a (.wire 50 75) * a (.virt 10053) := by
  have c34560 := (publicBatchWrapper86_copies1080 a h).1
  have c34561 := (publicBatchWrapper86_copies1080 a h).2.1
  have c34562 := (publicBatchWrapper86_copies1080 a h).2.2.1
  have e_553_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row553 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_553_19
  simp only [← c34560, ← c34561, ← c34562] at e_553_19
  have hr := e_553_19
  linear_combination hr

theorem publicBatchWrapper86_f10723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 3) = a (.wire 50 75) * a (.virt 10054) := by
  have c34563 := (publicBatchWrapper86_copies1080 a h).2.2.2.1
  have c34564 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.1
  have c34565 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.1
  have e_554_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_0
  simp only [← c34563, ← c34564, ← c34565] at e_554_0
  have hr := e_554_0
  linear_combination hr

theorem publicBatchWrapper86_f10724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 7) = a (.wire 50 75) * a (.virt 10055) := by
  have c34566 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.1
  have c34567 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.1
  have c34568 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.1
  have e_554_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_1
  simp only [← c34566, ← c34567, ← c34568] at e_554_1
  have hr := e_554_1
  linear_combination hr

theorem publicBatchWrapper86_f10725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 11) = a (.wire 50 75) * a (.virt 10056) := by
  have c34569 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.1
  have c34570 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34571 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_2
  simp only [← c34569, ← c34570, ← c34571] at e_554_2
  have hr := e_554_2
  linear_combination hr

theorem publicBatchWrapper86_f10726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 15) = a (.wire 50 75) * a (.virt 10057) := by
  have c34572 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34573 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34574 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_3
  simp only [← c34572, ← c34573, ← c34574] at e_554_3
  have hr := e_554_3
  linear_combination hr

theorem publicBatchWrapper86_f10727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 19) = a (.wire 50 75) * a (.virt 10058) := by
  have c34575 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34576 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34577 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_4
  simp only [← c34575, ← c34576, ← c34577] at e_554_4
  have hr := e_554_4
  linear_combination hr

theorem publicBatchWrapper86_f10728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 23) = a (.wire 50 75) * a (.virt 10059) := by
  have c34578 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34579 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34580 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_5
  simp only [← c34578, ← c34579, ← c34580] at e_554_5
  have hr := e_554_5
  linear_combination hr

theorem publicBatchWrapper86_f10729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 27) = a (.wire 50 75) * a (.virt 10060) := by
  have c34581 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34582 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34583 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_6
  simp only [← c34581, ← c34582, ← c34583] at e_554_6
  have hr := e_554_6
  linear_combination hr

theorem publicBatchWrapper86_f10730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 31) = a (.wire 50 75) * a (.virt 10061) := by
  have c34584 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34585 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34586 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_7
  simp only [← c34584, ← c34585, ← c34586] at e_554_7
  have hr := e_554_7
  linear_combination hr

theorem publicBatchWrapper86_f10731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 35) = a (.wire 50 75) * a (.virt 10062) := by
  have c34587 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34588 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34589 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_8
  simp only [← c34587, ← c34588, ← c34589] at e_554_8
  have hr := e_554_8
  linear_combination hr

theorem publicBatchWrapper86_f10732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 39) = a (.wire 50 75) * a (.virt 10063) := by
  have c34590 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34591 := (publicBatchWrapper86_copies1080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34592 := (publicBatchWrapper86_copies1081 a h).1
  have e_554_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_9
  simp only [← c34590, ← c34591, ← c34592] at e_554_9
  have hr := e_554_9
  linear_combination hr

theorem publicBatchWrapper86_f10733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 43) = a (.wire 50 75) * a (.virt 10064) := by
  have c34593 := (publicBatchWrapper86_copies1081 a h).2.1
  have c34594 := (publicBatchWrapper86_copies1081 a h).2.2.1
  have c34595 := (publicBatchWrapper86_copies1081 a h).2.2.2.1
  have e_554_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_10
  simp only [← c34593, ← c34594, ← c34595] at e_554_10
  have hr := e_554_10
  linear_combination hr

theorem publicBatchWrapper86_f10734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 47) = a (.wire 50 75) * a (.virt 10065) := by
  have c34596 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.1
  have c34597 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.1
  have c34598 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.1
  have e_554_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_11
  simp only [← c34596, ← c34597, ← c34598] at e_554_11
  have hr := e_554_11
  linear_combination hr

theorem publicBatchWrapper86_f10735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 51) = a (.wire 50 75) * a (.virt 10066) := by
  have c34599 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.1
  have c34600 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.1
  have c34601 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.1
  have e_554_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_12
  simp only [← c34599, ← c34600, ← c34601] at e_554_12
  have hr := e_554_12
  linear_combination hr

theorem publicBatchWrapper86_f10736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 55) = a (.wire 50 75) * a (.virt 10067) := by
  have c34602 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34603 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34604 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_13
  simp only [← c34602, ← c34603, ← c34604] at e_554_13
  have hr := e_554_13
  linear_combination hr

theorem publicBatchWrapper86_f10737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 59) = a (.wire 50 75) * a (.virt 10068) := by
  have c34605 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34606 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34607 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_14
  simp only [← c34605, ← c34606, ← c34607] at e_554_14
  have hr := e_554_14
  linear_combination hr

theorem publicBatchWrapper86_f10738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 63) = a (.wire 50 75) * a (.virt 10069) := by
  have c34608 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34609 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34610 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_15
  simp only [← c34608, ← c34609, ← c34610] at e_554_15
  have hr := e_554_15
  linear_combination hr

theorem publicBatchWrapper86_f10739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 67) = a (.wire 50 75) * a (.virt 10070) := by
  have c34611 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34612 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34613 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_16
  simp only [← c34611, ← c34612, ← c34613] at e_554_16
  have hr := e_554_16
  linear_combination hr

theorem publicBatchWrapper86_f10740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 71) = a (.wire 50 75) * a (.virt 10071) := by
  have c34614 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34615 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34616 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_17
  simp only [← c34614, ← c34615, ← c34616] at e_554_17
  have hr := e_554_17
  linear_combination hr

theorem publicBatchWrapper86_f10741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 75) = a (.wire 50 75) * a (.virt 10072) := by
  have c34617 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34618 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34619 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_18
  simp only [← c34617, ← c34618, ← c34619] at e_554_18
  have hr := e_554_18
  linear_combination hr

theorem publicBatchWrapper86_f10742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 554 79) = a (.wire 50 75) * a (.virt 10073) := by
  have c34620 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34621 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34622 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_554_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row554 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_554_19
  simp only [← c34620, ← c34621, ← c34622] at e_554_19
  have hr := e_554_19
  linear_combination hr

theorem publicBatchWrapper86_f10743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 3) = a (.wire 50 75) * a (.virt 10074) := by
  have c34623 := (publicBatchWrapper86_copies1081 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34624 := (publicBatchWrapper86_copies1082 a h).1
  have c34625 := (publicBatchWrapper86_copies1082 a h).2.1
  have e_555_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_0
  simp only [← c34623, ← c34624, ← c34625] at e_555_0
  have hr := e_555_0
  linear_combination hr

theorem publicBatchWrapper86_f10744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 7) = a (.wire 50 75) * a (.virt 10075) := by
  have c34626 := (publicBatchWrapper86_copies1082 a h).2.2.1
  have c34627 := (publicBatchWrapper86_copies1082 a h).2.2.2.1
  have c34628 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.1
  have e_555_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_1
  simp only [← c34626, ← c34627, ← c34628] at e_555_1
  have hr := e_555_1
  linear_combination hr

theorem publicBatchWrapper86_f10745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 11) = a (.wire 50 75) * a (.virt 10076) := by
  have c34629 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.1
  have c34630 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.1
  have c34631 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.1
  have e_555_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_2
  simp only [← c34629, ← c34630, ← c34631] at e_555_2
  have hr := e_555_2
  linear_combination hr

theorem publicBatchWrapper86_f10746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 15) = a (.wire 50 75) * a (.virt 10077) := by
  have c34632 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.1
  have c34633 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.1
  have c34634 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_555_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_3
  simp only [← c34632, ← c34633, ← c34634] at e_555_3
  have hr := e_555_3
  linear_combination hr

theorem publicBatchWrapper86_f10747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 19) = a (.wire 50 75) * a (.virt 10078) := by
  have c34635 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34636 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34637 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_4
  simp only [← c34635, ← c34636, ← c34637] at e_555_4
  have hr := e_555_4
  linear_combination hr

theorem publicBatchWrapper86_f10748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 23) = a (.wire 50 75) * a (.virt 10079) := by
  have c34638 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34639 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34640 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_5
  simp only [← c34638, ← c34639, ← c34640] at e_555_5
  have hr := e_555_5
  linear_combination hr

theorem publicBatchWrapper86_f10749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 27) = a (.wire 50 75) * a (.virt 10080) := by
  have c34641 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34642 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34643 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_6
  simp only [← c34641, ← c34642, ← c34643] at e_555_6
  have hr := e_555_6
  linear_combination hr

theorem publicBatchWrapper86_f10750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 31) = a (.wire 50 75) * a (.virt 10081) := by
  have c34644 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34645 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34646 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_7
  simp only [← c34644, ← c34645, ← c34646] at e_555_7
  have hr := e_555_7
  linear_combination hr

theorem publicBatchWrapper86_f10751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 35) = a (.wire 50 75) * a (.virt 10082) := by
  have c34647 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34648 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34649 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_8
  simp only [← c34647, ← c34648, ← c34649] at e_555_8
  have hr := e_555_8
  linear_combination hr

theorem publicBatchWrapper86_f10752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 39) = a (.wire 50 75) * a (.virt 10083) := by
  have c34650 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34651 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34652 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_9
  simp only [← c34650, ← c34651, ← c34652] at e_555_9
  have hr := e_555_9
  linear_combination hr

theorem publicBatchWrapper86_f10753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 43) = a (.wire 50 75) * a (.virt 10084) := by
  have c34653 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34654 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34655 := (publicBatchWrapper86_copies1082 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_555_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_10
  simp only [← c34653, ← c34654, ← c34655] at e_555_10
  have hr := e_555_10
  linear_combination hr

theorem publicBatchWrapper86_f10754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 47) = a (.wire 50 75) * a (.virt 10085) := by
  have c34656 := (publicBatchWrapper86_copies1083 a h).1
  have c34657 := (publicBatchWrapper86_copies1083 a h).2.1
  have c34658 := (publicBatchWrapper86_copies1083 a h).2.2.1
  have e_555_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_11
  simp only [← c34656, ← c34657, ← c34658] at e_555_11
  have hr := e_555_11
  linear_combination hr

theorem publicBatchWrapper86_f10755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 51) = a (.wire 50 75) * a (.virt 10086) := by
  have c34659 := (publicBatchWrapper86_copies1083 a h).2.2.2.1
  have c34660 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.1
  have c34661 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.1
  have e_555_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_12
  simp only [← c34659, ← c34660, ← c34661] at e_555_12
  have hr := e_555_12
  linear_combination hr

theorem publicBatchWrapper86_f10756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 55) = a (.wire 50 75) * a (.virt 10087) := by
  have c34662 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.1
  have c34663 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.1
  have c34664 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.1
  have e_555_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_13
  simp only [← c34662, ← c34663, ← c34664] at e_555_13
  have hr := e_555_13
  linear_combination hr

theorem publicBatchWrapper86_f10757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 59) = a (.wire 50 75) * a (.virt 10088) := by
  have c34665 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.1
  have c34666 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34667 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_14
  simp only [← c34665, ← c34666, ← c34667] at e_555_14
  have hr := e_555_14
  linear_combination hr

theorem publicBatchWrapper86_f10758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 63) = a (.wire 50 75) * a (.virt 10089) := by
  have c34668 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34669 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34670 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_15
  simp only [← c34668, ← c34669, ← c34670] at e_555_15
  have hr := e_555_15
  linear_combination hr

theorem publicBatchWrapper86_f10759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 67) = a (.wire 50 75) * a (.virt 10090) := by
  have c34671 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34672 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34673 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_16
  simp only [← c34671, ← c34672, ← c34673] at e_555_16
  have hr := e_555_16
  linear_combination hr

theorem publicBatchWrapper86_f10760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 71) = a (.wire 50 75) * a (.virt 10091) := by
  have c34674 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34675 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34676 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_17
  simp only [← c34674, ← c34675, ← c34676] at e_555_17
  have hr := e_555_17
  linear_combination hr

theorem publicBatchWrapper86_f10761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 75) = a (.wire 50 75) * a (.virt 10092) := by
  have c34677 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34678 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34679 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_18
  simp only [← c34677, ← c34678, ← c34679] at e_555_18
  have hr := e_555_18
  linear_combination hr

theorem publicBatchWrapper86_f10762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 555 79) = a (.wire 50 75) * a (.virt 10093) := by
  have c34680 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34681 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34682 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_555_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row555 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_555_19
  simp only [← c34680, ← c34681, ← c34682] at e_555_19
  have hr := e_555_19
  linear_combination hr

theorem publicBatchWrapper86_f10763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 3) = a (.wire 50 75) * a (.virt 10094) := by
  have c34683 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34684 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34685 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_0
  simp only [← c34683, ← c34684, ← c34685] at e_556_0
  have hr := e_556_0
  linear_combination hr

theorem publicBatchWrapper86_f10764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 7) = a (.wire 50 75) * a (.virt 10095) := by
  have c34686 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34687 := (publicBatchWrapper86_copies1083 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34688 := (publicBatchWrapper86_copies1084 a h).1
  have e_556_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_1
  simp only [← c34686, ← c34687, ← c34688] at e_556_1
  have hr := e_556_1
  linear_combination hr

theorem publicBatchWrapper86_f10765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 11) = a (.wire 50 75) * a (.virt 10096) := by
  have c34689 := (publicBatchWrapper86_copies1084 a h).2.1
  have c34690 := (publicBatchWrapper86_copies1084 a h).2.2.1
  have c34691 := (publicBatchWrapper86_copies1084 a h).2.2.2.1
  have e_556_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_2
  simp only [← c34689, ← c34690, ← c34691] at e_556_2
  have hr := e_556_2
  linear_combination hr

theorem publicBatchWrapper86_f10766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 15) = a (.wire 50 75) * a (.virt 10097) := by
  have c34692 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.1
  have c34693 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.1
  have c34694 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.1
  have e_556_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_3
  simp only [← c34692, ← c34693, ← c34694] at e_556_3
  have hr := e_556_3
  linear_combination hr

theorem publicBatchWrapper86_f10767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 19) = a (.wire 50 75) * a (.virt 10098) := by
  have c34695 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.1
  have c34696 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.1
  have c34697 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.1
  have e_556_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_4
  simp only [← c34695, ← c34696, ← c34697] at e_556_4
  have hr := e_556_4
  linear_combination hr

theorem publicBatchWrapper86_f10768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 23) = a (.wire 50 75) * a (.virt 10099) := by
  have c34698 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34699 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34700 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_5
  simp only [← c34698, ← c34699, ← c34700] at e_556_5
  have hr := e_556_5
  linear_combination hr

theorem publicBatchWrapper86_f10769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 27) = a (.wire 50 75) * a (.virt 10100) := by
  have c34701 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34702 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34703 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_6
  simp only [← c34701, ← c34702, ← c34703] at e_556_6
  have hr := e_556_6
  linear_combination hr

theorem publicBatchWrapper86_f10770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 31) = a (.wire 50 75) * a (.virt 10101) := by
  have c34704 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34705 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34706 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_7
  simp only [← c34704, ← c34705, ← c34706] at e_556_7
  have hr := e_556_7
  linear_combination hr

theorem publicBatchWrapper86_f10771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 35) = a (.wire 50 75) * a (.virt 10102) := by
  have c34707 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34708 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34709 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_8
  simp only [← c34707, ← c34708, ← c34709] at e_556_8
  have hr := e_556_8
  linear_combination hr

theorem publicBatchWrapper86_f10772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 39) = a (.wire 50 75) * a (.virt 10103) := by
  have c34710 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34711 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34712 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_9
  simp only [← c34710, ← c34711, ← c34712] at e_556_9
  have hr := e_556_9
  linear_combination hr

theorem publicBatchWrapper86_f10773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 43) = a (.wire 50 75) * a (.virt 10104) := by
  have c34713 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34714 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34715 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_10
  simp only [← c34713, ← c34714, ← c34715] at e_556_10
  have hr := e_556_10
  linear_combination hr

theorem publicBatchWrapper86_f10774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 47) = a (.wire 50 75) * a (.virt 10105) := by
  have c34716 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34717 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34718 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_11
  simp only [← c34716, ← c34717, ← c34718] at e_556_11
  have hr := e_556_11
  linear_combination hr

theorem publicBatchWrapper86_f10775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 51) = a (.wire 50 75) * a (.virt 10106) := by
  have c34719 := (publicBatchWrapper86_copies1084 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34720 := (publicBatchWrapper86_copies1085 a h).1
  have c34721 := (publicBatchWrapper86_copies1085 a h).2.1
  have e_556_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_12
  simp only [← c34719, ← c34720, ← c34721] at e_556_12
  have hr := e_556_12
  linear_combination hr

theorem publicBatchWrapper86_f10776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 55) = a (.wire 50 75) * a (.virt 10107) := by
  have c34722 := (publicBatchWrapper86_copies1085 a h).2.2.1
  have c34723 := (publicBatchWrapper86_copies1085 a h).2.2.2.1
  have c34724 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.1
  have e_556_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_13
  simp only [← c34722, ← c34723, ← c34724] at e_556_13
  have hr := e_556_13
  linear_combination hr

theorem publicBatchWrapper86_f10777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 59) = a (.wire 50 75) * a (.virt 10108) := by
  have c34725 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.1
  have c34726 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.1
  have c34727 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.1
  have e_556_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_14
  simp only [← c34725, ← c34726, ← c34727] at e_556_14
  have hr := e_556_14
  linear_combination hr

theorem publicBatchWrapper86_f10778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 63) = a (.wire 50 75) * a (.virt 10109) := by
  have c34728 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.1
  have c34729 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.1
  have c34730 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_556_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_15
  simp only [← c34728, ← c34729, ← c34730] at e_556_15
  have hr := e_556_15
  linear_combination hr

theorem publicBatchWrapper86_f10779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 67) = a (.wire 50 75) * a (.virt 10110) := by
  have c34731 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34732 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34733 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_16
  simp only [← c34731, ← c34732, ← c34733] at e_556_16
  have hr := e_556_16
  linear_combination hr

theorem publicBatchWrapper86_f10780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 71) = a (.wire 50 75) * a (.virt 10111) := by
  have c34734 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34735 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34736 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_17
  simp only [← c34734, ← c34735, ← c34736] at e_556_17
  have hr := e_556_17
  linear_combination hr

theorem publicBatchWrapper86_f10781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 75) = a (.wire 50 75) * a (.virt 10112) := by
  have c34737 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34738 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34739 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_18
  simp only [← c34737, ← c34738, ← c34739] at e_556_18
  have hr := e_556_18
  linear_combination hr

theorem publicBatchWrapper86_f10782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 556 79) = a (.wire 50 75) * a (.virt 10113) := by
  have c34740 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34741 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34742 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_556_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row556 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_556_19
  simp only [← c34740, ← c34741, ← c34742] at e_556_19
  have hr := e_556_19
  linear_combination hr

theorem publicBatchWrapper86_f10783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 3) = a (.wire 50 75) * a (.virt 10114) := by
  have c34743 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34744 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34745 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_0
  simp only [← c34743, ← c34744, ← c34745] at e_557_0
  have hr := e_557_0
  linear_combination hr

theorem publicBatchWrapper86_f10784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 7) = a (.wire 50 75) * a (.virt 10115) := by
  have c34746 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34747 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34748 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_1
  simp only [← c34746, ← c34747, ← c34748] at e_557_1
  have hr := e_557_1
  linear_combination hr

theorem publicBatchWrapper86_f10785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 11) = a (.wire 50 75) * a (.virt 10116) := by
  have c34749 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34750 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34751 := (publicBatchWrapper86_copies1085 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_557_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_2
  simp only [← c34749, ← c34750, ← c34751] at e_557_2
  have hr := e_557_2
  linear_combination hr

theorem publicBatchWrapper86_f10786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 15) = a (.wire 50 75) * a (.virt 10117) := by
  have c34752 := (publicBatchWrapper86_copies1086 a h).1
  have c34753 := (publicBatchWrapper86_copies1086 a h).2.1
  have c34754 := (publicBatchWrapper86_copies1086 a h).2.2.1
  have e_557_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_3
  simp only [← c34752, ← c34753, ← c34754] at e_557_3
  have hr := e_557_3
  linear_combination hr

theorem publicBatchWrapper86_f10787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 19) = a (.wire 50 75) * a (.virt 10118) := by
  have c34755 := (publicBatchWrapper86_copies1086 a h).2.2.2.1
  have c34756 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.1
  have c34757 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.1
  have e_557_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_4
  simp only [← c34755, ← c34756, ← c34757] at e_557_4
  have hr := e_557_4
  linear_combination hr

theorem publicBatchWrapper86_f10788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 23) = a (.wire 50 75) * a (.virt 10119) := by
  have c34758 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.1
  have c34759 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.1
  have c34760 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.1
  have e_557_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_5
  simp only [← c34758, ← c34759, ← c34760] at e_557_5
  have hr := e_557_5
  linear_combination hr

theorem publicBatchWrapper86_f10789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 27) = a (.wire 50 75) * a (.virt 10120) := by
  have c34761 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.1
  have c34762 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34763 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_6
  simp only [← c34761, ← c34762, ← c34763] at e_557_6
  have hr := e_557_6
  linear_combination hr

theorem publicBatchWrapper86_f10790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 31) = a (.wire 50 75) * a (.virt 10121) := by
  have c34764 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34765 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34766 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_7
  simp only [← c34764, ← c34765, ← c34766] at e_557_7
  have hr := e_557_7
  linear_combination hr

theorem publicBatchWrapper86_f10791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 35) = a (.wire 50 75) * a (.virt 10122) := by
  have c34767 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34768 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34769 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_8
  simp only [← c34767, ← c34768, ← c34769] at e_557_8
  have hr := e_557_8
  linear_combination hr

theorem publicBatchWrapper86_f10792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 39) = a (.wire 50 75) * a (.virt 10123) := by
  have c34770 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34771 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34772 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_9
  simp only [← c34770, ← c34771, ← c34772] at e_557_9
  have hr := e_557_9
  linear_combination hr

theorem publicBatchWrapper86_f10793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 43) = a (.wire 50 75) * a (.virt 10124) := by
  have c34773 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34774 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34775 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_10
  simp only [← c34773, ← c34774, ← c34775] at e_557_10
  have hr := e_557_10
  linear_combination hr

theorem publicBatchWrapper86_f10794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 47) = a (.wire 50 75) * a (.virt 10125) := by
  have c34776 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34777 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34778 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_11
  simp only [← c34776, ← c34777, ← c34778] at e_557_11
  have hr := e_557_11
  linear_combination hr

theorem publicBatchWrapper86_f10795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 51) = a (.wire 50 75) * a (.virt 10126) := by
  have c34779 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34780 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34781 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_12
  simp only [← c34779, ← c34780, ← c34781] at e_557_12
  have hr := e_557_12
  linear_combination hr

theorem publicBatchWrapper86_f10796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 55) = a (.wire 50 75) * a (.virt 10127) := by
  have c34782 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34783 := (publicBatchWrapper86_copies1086 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34784 := (publicBatchWrapper86_copies1087 a h).1
  have e_557_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_13
  simp only [← c34782, ← c34783, ← c34784] at e_557_13
  have hr := e_557_13
  linear_combination hr

theorem publicBatchWrapper86_f10797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 59) = a (.wire 50 75) * a (.virt 10128) := by
  have c34785 := (publicBatchWrapper86_copies1087 a h).2.1
  have c34786 := (publicBatchWrapper86_copies1087 a h).2.2.1
  have c34787 := (publicBatchWrapper86_copies1087 a h).2.2.2.1
  have e_557_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_14
  simp only [← c34785, ← c34786, ← c34787] at e_557_14
  have hr := e_557_14
  linear_combination hr

theorem publicBatchWrapper86_f10798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 63) = a (.wire 50 75) * a (.virt 10129) := by
  have c34788 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.1
  have c34789 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.1
  have c34790 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.1
  have e_557_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_15
  simp only [← c34788, ← c34789, ← c34790] at e_557_15
  have hr := e_557_15
  linear_combination hr

theorem publicBatchWrapper86_f10799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 67) = a (.wire 50 75) * a (.virt 10130) := by
  have c34791 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.1
  have c34792 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.1
  have c34793 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.1
  have e_557_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_16
  simp only [← c34791, ← c34792, ← c34793] at e_557_16
  have hr := e_557_16
  linear_combination hr

theorem publicBatchWrapper86_f10800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 71) = a (.wire 50 75) * a (.virt 10131) := by
  have c34794 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34795 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34796 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_17
  simp only [← c34794, ← c34795, ← c34796] at e_557_17
  have hr := e_557_17
  linear_combination hr

theorem publicBatchWrapper86_f10801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 75) = a (.wire 50 75) * a (.virt 10132) := by
  have c34797 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34798 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34799 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_18
  simp only [← c34797, ← c34798, ← c34799] at e_557_18
  have hr := e_557_18
  linear_combination hr

theorem publicBatchWrapper86_f10802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 557 79) = a (.wire 50 75) * a (.virt 10133) := by
  have c34800 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34801 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34802 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_557_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row557 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_557_19
  simp only [← c34800, ← c34801, ← c34802] at e_557_19
  have hr := e_557_19
  linear_combination hr

theorem publicBatchWrapper86_f10803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 3) = a (.wire 50 75) * a (.virt 10134) := by
  have c34803 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34804 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34805 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_0
  simp only [← c34803, ← c34804, ← c34805] at e_558_0
  have hr := e_558_0
  linear_combination hr

theorem publicBatchWrapper86_f10804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 7) = a (.wire 50 75) * a (.virt 10135) := by
  have c34806 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34807 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34808 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_1
  simp only [← c34806, ← c34807, ← c34808] at e_558_1
  have hr := e_558_1
  linear_combination hr

theorem publicBatchWrapper86_f10805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 11) = a (.wire 50 75) * a (.virt 10136) := by
  have c34809 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34810 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34811 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_2
  simp only [← c34809, ← c34810, ← c34811] at e_558_2
  have hr := e_558_2
  linear_combination hr

theorem publicBatchWrapper86_f10806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 15) = a (.wire 50 75) * a (.virt 10137) := by
  have c34812 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34813 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34814 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_3
  simp only [← c34812, ← c34813, ← c34814] at e_558_3
  have hr := e_558_3
  linear_combination hr

theorem publicBatchWrapper86_f10807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 19) = a (.wire 50 75) * a (.virt 10138) := by
  have c34815 := (publicBatchWrapper86_copies1087 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34816 := (publicBatchWrapper86_copies1088 a h).1
  have c34817 := (publicBatchWrapper86_copies1088 a h).2.1
  have e_558_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_4
  simp only [← c34815, ← c34816, ← c34817] at e_558_4
  have hr := e_558_4
  linear_combination hr

theorem publicBatchWrapper86_f10808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 23) = a (.wire 50 75) * a (.virt 10139) := by
  have c34818 := (publicBatchWrapper86_copies1088 a h).2.2.1
  have c34819 := (publicBatchWrapper86_copies1088 a h).2.2.2.1
  have c34820 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.1
  have e_558_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_5
  simp only [← c34818, ← c34819, ← c34820] at e_558_5
  have hr := e_558_5
  linear_combination hr

theorem publicBatchWrapper86_f10809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 27) = a (.wire 50 75) * a (.virt 10140) := by
  have c34821 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.1
  have c34822 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.1
  have c34823 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.1
  have e_558_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_6
  simp only [← c34821, ← c34822, ← c34823] at e_558_6
  have hr := e_558_6
  linear_combination hr

theorem publicBatchWrapper86_f10810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 31) = a (.wire 50 75) * a (.virt 10141) := by
  have c34824 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.1
  have c34825 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.1
  have c34826 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_558_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_7
  simp only [← c34824, ← c34825, ← c34826] at e_558_7
  have hr := e_558_7
  linear_combination hr

theorem publicBatchWrapper86_f10811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 35) = a (.wire 50 75) * a (.virt 10142) := by
  have c34827 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34828 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34829 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_8
  simp only [← c34827, ← c34828, ← c34829] at e_558_8
  have hr := e_558_8
  linear_combination hr

theorem publicBatchWrapper86_f10812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 39) = a (.wire 50 75) * a (.virt 10143) := by
  have c34830 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34831 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34832 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_9
  simp only [← c34830, ← c34831, ← c34832] at e_558_9
  have hr := e_558_9
  linear_combination hr

theorem publicBatchWrapper86_f10813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 43) = a (.wire 50 75) * a (.virt 10144) := by
  have c34833 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34834 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34835 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_10
  simp only [← c34833, ← c34834, ← c34835] at e_558_10
  have hr := e_558_10
  linear_combination hr

theorem publicBatchWrapper86_f10814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 47) = a (.wire 50 75) * a (.virt 10145) := by
  have c34836 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34837 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34838 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_11
  simp only [← c34836, ← c34837, ← c34838] at e_558_11
  have hr := e_558_11
  linear_combination hr

theorem publicBatchWrapper86_f10815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 51) = a (.wire 50 75) * a (.virt 10146) := by
  have c34839 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34840 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34841 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_12
  simp only [← c34839, ← c34840, ← c34841] at e_558_12
  have hr := e_558_12
  linear_combination hr

theorem publicBatchWrapper86_f10816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 55) = a (.wire 50 75) * a (.virt 10147) := by
  have c34842 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34843 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34844 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_13
  simp only [← c34842, ← c34843, ← c34844] at e_558_13
  have hr := e_558_13
  linear_combination hr

theorem publicBatchWrapper86_f10817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 59) = a (.wire 50 75) * a (.virt 10148) := by
  have c34845 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34846 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34847 := (publicBatchWrapper86_copies1088 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_558_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_14
  simp only [← c34845, ← c34846, ← c34847] at e_558_14
  have hr := e_558_14
  linear_combination hr

theorem publicBatchWrapper86_f10818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 63) = a (.wire 50 75) * a (.virt 10149) := by
  have c34848 := (publicBatchWrapper86_copies1089 a h).1
  have c34849 := (publicBatchWrapper86_copies1089 a h).2.1
  have c34850 := (publicBatchWrapper86_copies1089 a h).2.2.1
  have e_558_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_15
  simp only [← c34848, ← c34849, ← c34850] at e_558_15
  have hr := e_558_15
  linear_combination hr

theorem publicBatchWrapper86_f10819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 67) = a (.wire 50 75) * a (.virt 10150) := by
  have c34851 := (publicBatchWrapper86_copies1089 a h).2.2.2.1
  have c34852 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.1
  have c34853 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.1
  have e_558_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_16
  simp only [← c34851, ← c34852, ← c34853] at e_558_16
  have hr := e_558_16
  linear_combination hr

theorem publicBatchWrapper86_f10820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 71) = a (.wire 50 75) * a (.virt 10151) := by
  have c34854 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.1
  have c34855 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.1
  have c34856 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.1
  have e_558_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_17
  simp only [← c34854, ← c34855, ← c34856] at e_558_17
  have hr := e_558_17
  linear_combination hr

theorem publicBatchWrapper86_f10821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 75) = a (.wire 50 75) * a (.virt 10152) := by
  have c34857 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.1
  have c34858 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34859 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_18
  simp only [← c34857, ← c34858, ← c34859] at e_558_18
  have hr := e_558_18
  linear_combination hr

theorem publicBatchWrapper86_f10822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 558 79) = a (.wire 50 75) * a (.virt 10153) := by
  have c34860 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34861 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34862 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_558_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row558 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_558_19
  simp only [← c34860, ← c34861, ← c34862] at e_558_19
  have hr := e_558_19
  linear_combination hr

theorem publicBatchWrapper86_f10823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 3) = a (.wire 50 75) * a (.virt 10154) := by
  have c34863 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34864 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34865 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_0
  simp only [← c34863, ← c34864, ← c34865] at e_559_0
  have hr := e_559_0
  linear_combination hr

theorem publicBatchWrapper86_f10824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 7) = a (.wire 50 75) * a (.virt 10155) := by
  have c34866 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34867 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34868 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_1
  simp only [← c34866, ← c34867, ← c34868] at e_559_1
  have hr := e_559_1
  linear_combination hr

theorem publicBatchWrapper86_f10825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 11) = a (.wire 50 75) * a (.virt 10156) := by
  have c34869 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34870 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34871 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_2
  simp only [← c34869, ← c34870, ← c34871] at e_559_2
  have hr := e_559_2
  linear_combination hr

theorem publicBatchWrapper86_f10826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 15) = a (.wire 50 75) * a (.virt 10157) := by
  have c34872 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34873 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34874 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_3
  simp only [← c34872, ← c34873, ← c34874] at e_559_3
  have hr := e_559_3
  linear_combination hr

theorem publicBatchWrapper86_f10827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 19) = a (.wire 50 75) * a (.virt 10158) := by
  have c34875 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34876 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34877 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_4
  simp only [← c34875, ← c34876, ← c34877] at e_559_4
  have hr := e_559_4
  linear_combination hr

theorem publicBatchWrapper86_f10828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 23) = a (.wire 50 75) * a (.virt 10159) := by
  have c34878 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34879 := (publicBatchWrapper86_copies1089 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34880 := (publicBatchWrapper86_copies1090 a h).1
  have e_559_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_5
  simp only [← c34878, ← c34879, ← c34880] at e_559_5
  have hr := e_559_5
  linear_combination hr

theorem publicBatchWrapper86_f10829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 27) = a (.wire 50 75) * a (.virt 10160) := by
  have c34881 := (publicBatchWrapper86_copies1090 a h).2.1
  have c34882 := (publicBatchWrapper86_copies1090 a h).2.2.1
  have c34883 := (publicBatchWrapper86_copies1090 a h).2.2.2.1
  have e_559_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_6
  simp only [← c34881, ← c34882, ← c34883] at e_559_6
  have hr := e_559_6
  linear_combination hr

theorem publicBatchWrapper86_f10830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 31) = a (.wire 50 75) * a (.virt 10161) := by
  have c34884 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.1
  have c34885 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.1
  have c34886 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.1
  have e_559_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_7
  simp only [← c34884, ← c34885, ← c34886] at e_559_7
  have hr := e_559_7
  linear_combination hr

theorem publicBatchWrapper86_f10831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 35) = a (.wire 50 75) * a (.virt 10162) := by
  have c34887 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.1
  have c34888 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.1
  have c34889 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.1
  have e_559_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_8
  simp only [← c34887, ← c34888, ← c34889] at e_559_8
  have hr := e_559_8
  linear_combination hr

theorem publicBatchWrapper86_f10832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 39) = a (.wire 50 75) * a (.virt 10163) := by
  have c34890 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34891 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34892 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_9
  simp only [← c34890, ← c34891, ← c34892] at e_559_9
  have hr := e_559_9
  linear_combination hr

theorem publicBatchWrapper86_f10833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 43) = a (.wire 50 75) * a (.virt 10164) := by
  have c34893 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34894 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34895 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_10
  simp only [← c34893, ← c34894, ← c34895] at e_559_10
  have hr := e_559_10
  linear_combination hr

theorem publicBatchWrapper86_f10834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 47) = a (.wire 50 75) * a (.virt 10165) := by
  have c34896 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34897 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34898 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_11
  simp only [← c34896, ← c34897, ← c34898] at e_559_11
  have hr := e_559_11
  linear_combination hr

theorem publicBatchWrapper86_f10835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 51) = a (.wire 50 75) * a (.virt 10166) := by
  have c34899 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34900 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34901 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_12
  simp only [← c34899, ← c34900, ← c34901] at e_559_12
  have hr := e_559_12
  linear_combination hr

theorem publicBatchWrapper86_f10836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 55) = a (.wire 50 75) * a (.virt 10167) := by
  have c34902 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34903 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34904 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_13
  simp only [← c34902, ← c34903, ← c34904] at e_559_13
  have hr := e_559_13
  linear_combination hr

theorem publicBatchWrapper86_f10837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 59) = a (.wire 50 75) * a (.virt 10168) := by
  have c34905 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34906 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34907 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_14
  simp only [← c34905, ← c34906, ← c34907] at e_559_14
  have hr := e_559_14
  linear_combination hr

theorem publicBatchWrapper86_f10838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 63) = a (.wire 50 75) * a (.virt 10169) := by
  have c34908 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34909 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34910 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_559_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_15
  simp only [← c34908, ← c34909, ← c34910] at e_559_15
  have hr := e_559_15
  linear_combination hr

theorem publicBatchWrapper86_f10839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 67) = a (.wire 52 31) * a (.virt 10210) := by
  have c34911 := (publicBatchWrapper86_copies1090 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34912 := (publicBatchWrapper86_copies1091 a h).1
  have c34913 := (publicBatchWrapper86_copies1091 a h).2.1
  have e_559_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_16
  simp only [← c34911, ← c34912, ← c34913] at e_559_16
  have hr := e_559_16
  linear_combination hr

theorem publicBatchWrapper86_f10840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 71) = a (.wire 52 31) * a (.virt 10211) := by
  have c34914 := (publicBatchWrapper86_copies1091 a h).2.2.1
  have c34915 := (publicBatchWrapper86_copies1091 a h).2.2.2.1
  have c34916 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.1
  have e_559_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_17
  simp only [← c34914, ← c34915, ← c34916] at e_559_17
  have hr := e_559_17
  linear_combination hr

theorem publicBatchWrapper86_f10841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 75) = a (.wire 52 31) * a (.virt 10212) := by
  have c34917 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.1
  have c34918 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.1
  have c34919 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.1
  have e_559_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_18
  simp only [← c34917, ← c34918, ← c34919] at e_559_18
  have hr := e_559_18
  linear_combination hr

theorem publicBatchWrapper86_f10842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 559 79) = a (.wire 52 31) * a (.virt 10213) := by
  have c34920 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.1
  have c34921 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.1
  have c34922 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_559_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row559 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_559_19
  simp only [← c34920, ← c34921, ← c34922] at e_559_19
  have hr := e_559_19
  linear_combination hr

theorem publicBatchWrapper86_f10843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 3) = a (.wire 52 31) * a (.virt 10214) := by
  have c34923 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34924 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34925 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_0
  simp only [← c34923, ← c34924, ← c34925] at e_560_0
  have hr := e_560_0
  linear_combination hr

theorem publicBatchWrapper86_f10844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 7) = a (.wire 52 31) * a (.virt 10215) := by
  have c34926 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34927 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34928 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_1
  simp only [← c34926, ← c34927, ← c34928] at e_560_1
  have hr := e_560_1
  linear_combination hr

theorem publicBatchWrapper86_f10845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 11) = a (.wire 52 31) * a (.virt 10216) := by
  have c34929 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34930 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34931 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_2
  simp only [← c34929, ← c34930, ← c34931] at e_560_2
  have hr := e_560_2
  linear_combination hr

theorem publicBatchWrapper86_f10846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 15) = a (.wire 52 31) * a (.virt 10217) := by
  have c34932 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34933 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34934 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_3
  simp only [← c34932, ← c34933, ← c34934] at e_560_3
  have hr := e_560_3
  linear_combination hr

theorem publicBatchWrapper86_f10847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 19) = a (.wire 52 31) * a (.virt 10218) := by
  have c34935 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34936 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34937 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_4
  simp only [← c34935, ← c34936, ← c34937] at e_560_4
  have hr := e_560_4
  linear_combination hr

theorem publicBatchWrapper86_f10848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 23) = a (.wire 52 31) * a (.virt 10219) := by
  have c34938 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34939 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34940 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_5
  simp only [← c34938, ← c34939, ← c34940] at e_560_5
  have hr := e_560_5
  linear_combination hr

theorem publicBatchWrapper86_f10849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 27) = a (.wire 52 31) * a (.virt 10220) := by
  have c34941 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34942 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34943 := (publicBatchWrapper86_copies1091 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_560_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_6
  simp only [← c34941, ← c34942, ← c34943] at e_560_6
  have hr := e_560_6
  linear_combination hr

theorem publicBatchWrapper86_f10850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 31) = a (.wire 52 31) * a (.virt 10221) := by
  have c34944 := (publicBatchWrapper86_copies1092 a h).1
  have c34945 := (publicBatchWrapper86_copies1092 a h).2.1
  have c34946 := (publicBatchWrapper86_copies1092 a h).2.2.1
  have e_560_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_7
  simp only [← c34944, ← c34945, ← c34946] at e_560_7
  have hr := e_560_7
  linear_combination hr

theorem publicBatchWrapper86_f10851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 35) = a (.wire 52 31) * a (.virt 10222) := by
  have c34947 := (publicBatchWrapper86_copies1092 a h).2.2.2.1
  have c34948 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.1
  have c34949 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.1
  have e_560_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_8
  simp only [← c34947, ← c34948, ← c34949] at e_560_8
  have hr := e_560_8
  linear_combination hr

theorem publicBatchWrapper86_f10852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 39) = a (.wire 52 31) * a (.virt 10223) := by
  have c34950 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.1
  have c34951 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.1
  have c34952 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.1
  have e_560_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_9
  simp only [← c34950, ← c34951, ← c34952] at e_560_9
  have hr := e_560_9
  linear_combination hr

theorem publicBatchWrapper86_f10853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 43) = a (.wire 52 31) * a (.virt 10224) := by
  have c34953 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.1
  have c34954 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34955 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_10
  simp only [← c34953, ← c34954, ← c34955] at e_560_10
  have hr := e_560_10
  linear_combination hr

theorem publicBatchWrapper86_f10854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 47) = a (.wire 52 31) * a (.virt 10225) := by
  have c34956 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34957 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34958 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_11
  simp only [← c34956, ← c34957, ← c34958] at e_560_11
  have hr := e_560_11
  linear_combination hr

theorem publicBatchWrapper86_f10855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 51) = a (.wire 52 31) * a (.virt 10226) := by
  have c34959 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34960 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34961 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_12
  simp only [← c34959, ← c34960, ← c34961] at e_560_12
  have hr := e_560_12
  linear_combination hr

theorem publicBatchWrapper86_f10856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 55) = a (.wire 52 31) * a (.virt 10227) := by
  have c34962 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34963 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34964 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_13
  simp only [← c34962, ← c34963, ← c34964] at e_560_13
  have hr := e_560_13
  linear_combination hr

theorem publicBatchWrapper86_f10857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 59) = a (.wire 52 31) * a (.virt 10228) := by
  have c34965 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34966 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34967 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_14
  simp only [← c34965, ← c34966, ← c34967] at e_560_14
  have hr := e_560_14
  linear_combination hr

theorem publicBatchWrapper86_f10858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 63) = a (.wire 52 31) * a (.virt 10229) := by
  have c34968 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34969 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34970 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_15
  simp only [← c34968, ← c34969, ← c34970] at e_560_15
  have hr := e_560_15
  linear_combination hr

theorem publicBatchWrapper86_f10859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 67) = a (.wire 52 31) * a (.virt 10230) := by
  have c34971 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34972 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34973 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_560_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_16
  simp only [← c34971, ← c34972, ← c34973] at e_560_16
  have hr := e_560_16
  linear_combination hr

theorem publicBatchWrapper86_f10860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 71) = a (.wire 52 31) * a (.virt 10231) := by
  have c34974 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34975 := (publicBatchWrapper86_copies1092 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c34976 := (publicBatchWrapper86_copies1093 a h).1
  have e_560_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_17
  simp only [← c34974, ← c34975, ← c34976] at e_560_17
  have hr := e_560_17
  linear_combination hr

theorem publicBatchWrapper86_f10861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 75) = a (.wire 52 31) * a (.virt 10232) := by
  have c34977 := (publicBatchWrapper86_copies1093 a h).2.1
  have c34978 := (publicBatchWrapper86_copies1093 a h).2.2.1
  have c34979 := (publicBatchWrapper86_copies1093 a h).2.2.2.1
  have e_560_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_18
  simp only [← c34977, ← c34978, ← c34979] at e_560_18
  have hr := e_560_18
  linear_combination hr

theorem publicBatchWrapper86_f10862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 560 79) = a (.wire 52 31) * a (.virt 10233) := by
  have c34980 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.1
  have c34981 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.1
  have c34982 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.1
  have e_560_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row560 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_560_19
  simp only [← c34980, ← c34981, ← c34982] at e_560_19
  have hr := e_560_19
  linear_combination hr

theorem publicBatchWrapper86_f10863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 3) = a (.wire 52 31) * a (.virt 10234) := by
  have c34983 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.1
  have c34984 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.1
  have c34985 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.1
  have e_561_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_0
  simp only [← c34983, ← c34984, ← c34985] at e_561_0
  have hr := e_561_0
  linear_combination hr

theorem publicBatchWrapper86_f10864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 7) = a (.wire 52 31) * a (.virt 10235) := by
  have c34986 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.1
  have c34987 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c34988 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_1
  simp only [← c34986, ← c34987, ← c34988] at e_561_1
  have hr := e_561_1
  linear_combination hr

theorem publicBatchWrapper86_f10865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 11) = a (.wire 52 31) * a (.virt 10236) := by
  have c34989 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34990 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34991 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_2
  simp only [← c34989, ← c34990, ← c34991] at e_561_2
  have hr := e_561_2
  linear_combination hr

theorem publicBatchWrapper86_f10866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 15) = a (.wire 52 31) * a (.virt 10237) := by
  have c34992 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34993 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34994 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_3
  simp only [← c34992, ← c34993, ← c34994] at e_561_3
  have hr := e_561_3
  linear_combination hr

theorem publicBatchWrapper86_f10867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 19) = a (.wire 52 31) * a (.virt 10238) := by
  have c34995 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34996 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34997 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_4
  simp only [← c34995, ← c34996, ← c34997] at e_561_4
  have hr := e_561_4
  linear_combination hr

theorem publicBatchWrapper86_f10868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 23) = a (.wire 52 31) * a (.virt 10239) := by
  have c34998 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c34999 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35000 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_5
  simp only [← c34998, ← c34999, ← c35000] at e_561_5
  have hr := e_561_5
  linear_combination hr

theorem publicBatchWrapper86_f10869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 27) = a (.wire 52 31) * a (.virt 10240) := by
  have c35001 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35002 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35003 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_6
  simp only [← c35001, ← c35002, ← c35003] at e_561_6
  have hr := e_561_6
  linear_combination hr

theorem publicBatchWrapper86_f10870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 31) = a (.wire 52 31) * a (.virt 10241) := by
  have c35004 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35005 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35006 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_7
  simp only [← c35004, ← c35005, ← c35006] at e_561_7
  have hr := e_561_7
  linear_combination hr

theorem publicBatchWrapper86_f10871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 35) = a (.wire 52 31) * a (.virt 10242) := by
  have c35007 := (publicBatchWrapper86_copies1093 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35008 := (publicBatchWrapper86_copies1094 a h).1
  have c35009 := (publicBatchWrapper86_copies1094 a h).2.1
  have e_561_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_8
  simp only [← c35007, ← c35008, ← c35009] at e_561_8
  have hr := e_561_8
  linear_combination hr

theorem publicBatchWrapper86_f10872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 39) = a (.wire 52 31) * a (.virt 10243) := by
  have c35010 := (publicBatchWrapper86_copies1094 a h).2.2.1
  have c35011 := (publicBatchWrapper86_copies1094 a h).2.2.2.1
  have c35012 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.1
  have e_561_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_9
  simp only [← c35010, ← c35011, ← c35012] at e_561_9
  have hr := e_561_9
  linear_combination hr

theorem publicBatchWrapper86_f10873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 43) = a (.wire 52 31) * a (.virt 10244) := by
  have c35013 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.1
  have c35014 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.1
  have c35015 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.1
  have e_561_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_10
  simp only [← c35013, ← c35014, ← c35015] at e_561_10
  have hr := e_561_10
  linear_combination hr

theorem publicBatchWrapper86_f10874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 47) = a (.wire 52 31) * a (.virt 10245) := by
  have c35016 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.1
  have c35017 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.1
  have c35018 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_561_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_11
  simp only [← c35016, ← c35017, ← c35018] at e_561_11
  have hr := e_561_11
  linear_combination hr

theorem publicBatchWrapper86_f10875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 51) = a (.wire 52 31) * a (.virt 10246) := by
  have c35019 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35020 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35021 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_12
  simp only [← c35019, ← c35020, ← c35021] at e_561_12
  have hr := e_561_12
  linear_combination hr

theorem publicBatchWrapper86_f10876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 55) = a (.wire 52 31) * a (.virt 10247) := by
  have c35022 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35023 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35024 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_13
  simp only [← c35022, ← c35023, ← c35024] at e_561_13
  have hr := e_561_13
  linear_combination hr

theorem publicBatchWrapper86_f10877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 59) = a (.wire 52 31) * a (.virt 10248) := by
  have c35025 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35026 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35027 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_14
  simp only [← c35025, ← c35026, ← c35027] at e_561_14
  have hr := e_561_14
  linear_combination hr

theorem publicBatchWrapper86_f10878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 63) = a (.wire 52 31) * a (.virt 10249) := by
  have c35028 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35029 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35030 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_15
  simp only [← c35028, ← c35029, ← c35030] at e_561_15
  have hr := e_561_15
  linear_combination hr

theorem publicBatchWrapper86_f10879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 67) = a (.wire 52 31) * a (.virt 10250) := by
  have c35031 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35032 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35033 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_16
  simp only [← c35031, ← c35032, ← c35033] at e_561_16
  have hr := e_561_16
  linear_combination hr

theorem publicBatchWrapper86_f10880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 71) = a (.wire 52 31) * a (.virt 10251) := by
  have c35034 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35035 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35036 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_561_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_17
  simp only [← c35034, ← c35035, ← c35036] at e_561_17
  have hr := e_561_17
  linear_combination hr

theorem publicBatchWrapper86_f10881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 75) = a (.wire 52 31) * a (.virt 10252) := by
  have c35037 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35038 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35039 := (publicBatchWrapper86_copies1094 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_561_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_18
  simp only [← c35037, ← c35038, ← c35039] at e_561_18
  have hr := e_561_18
  linear_combination hr

theorem publicBatchWrapper86_f10882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 561 79) = a (.wire 52 31) * a (.virt 10253) := by
  have c35040 := (publicBatchWrapper86_copies1095 a h).1
  have c35041 := (publicBatchWrapper86_copies1095 a h).2.1
  have c35042 := (publicBatchWrapper86_copies1095 a h).2.2.1
  have e_561_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row561 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_561_19
  simp only [← c35040, ← c35041, ← c35042] at e_561_19
  have hr := e_561_19
  linear_combination hr

theorem publicBatchWrapper86_f10883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 3) = a (.wire 52 31) * a (.virt 10254) := by
  have c35043 := (publicBatchWrapper86_copies1095 a h).2.2.2.1
  have c35044 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.1
  have c35045 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.1
  have e_562_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_0
  simp only [← c35043, ← c35044, ← c35045] at e_562_0
  have hr := e_562_0
  linear_combination hr

theorem publicBatchWrapper86_f10884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 7) = a (.wire 52 31) * a (.virt 10255) := by
  have c35046 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.1
  have c35047 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.1
  have c35048 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.1
  have e_562_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_1
  simp only [← c35046, ← c35047, ← c35048] at e_562_1
  have hr := e_562_1
  linear_combination hr

theorem publicBatchWrapper86_f10885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 11) = a (.wire 52 31) * a (.virt 10256) := by
  have c35049 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.1
  have c35050 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35051 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_2
  simp only [← c35049, ← c35050, ← c35051] at e_562_2
  have hr := e_562_2
  linear_combination hr

theorem publicBatchWrapper86_f10886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 15) = a (.wire 52 31) * a (.virt 10257) := by
  have c35052 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35053 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35054 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_3
  simp only [← c35052, ← c35053, ← c35054] at e_562_3
  have hr := e_562_3
  linear_combination hr

theorem publicBatchWrapper86_f10887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 19) = a (.wire 52 31) * a (.virt 10258) := by
  have c35055 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35056 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35057 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_4
  simp only [← c35055, ← c35056, ← c35057] at e_562_4
  have hr := e_562_4
  linear_combination hr

theorem publicBatchWrapper86_f10888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 23) = a (.wire 52 31) * a (.virt 10259) := by
  have c35058 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35059 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35060 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_5
  simp only [← c35058, ← c35059, ← c35060] at e_562_5
  have hr := e_562_5
  linear_combination hr

theorem publicBatchWrapper86_f10889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 27) = a (.wire 52 31) * a (.virt 10260) := by
  have c35061 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35062 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35063 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_6
  simp only [← c35061, ← c35062, ← c35063] at e_562_6
  have hr := e_562_6
  linear_combination hr

theorem publicBatchWrapper86_f10890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 31) = a (.wire 52 31) * a (.virt 10261) := by
  have c35064 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35065 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35066 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_7
  simp only [← c35064, ← c35065, ← c35066] at e_562_7
  have hr := e_562_7
  linear_combination hr

theorem publicBatchWrapper86_f10891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 35) = a (.wire 52 31) * a (.virt 10262) := by
  have c35067 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35068 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35069 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_8
  simp only [← c35067, ← c35068, ← c35069] at e_562_8
  have hr := e_562_8
  linear_combination hr

theorem publicBatchWrapper86_f10892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 39) = a (.wire 52 31) * a (.virt 10263) := by
  have c35070 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35071 := (publicBatchWrapper86_copies1095 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35072 := (publicBatchWrapper86_copies1096 a h).1
  have e_562_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_9
  simp only [← c35070, ← c35071, ← c35072] at e_562_9
  have hr := e_562_9
  linear_combination hr

theorem publicBatchWrapper86_f10893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 43) = a (.wire 52 31) * a (.virt 10264) := by
  have c35073 := (publicBatchWrapper86_copies1096 a h).2.1
  have c35074 := (publicBatchWrapper86_copies1096 a h).2.2.1
  have c35075 := (publicBatchWrapper86_copies1096 a h).2.2.2.1
  have e_562_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_10
  simp only [← c35073, ← c35074, ← c35075] at e_562_10
  have hr := e_562_10
  linear_combination hr

theorem publicBatchWrapper86_f10894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 47) = a (.wire 52 31) * a (.virt 10265) := by
  have c35076 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.1
  have c35077 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.1
  have c35078 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.1
  have e_562_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_11
  simp only [← c35076, ← c35077, ← c35078] at e_562_11
  have hr := e_562_11
  linear_combination hr

theorem publicBatchWrapper86_f10895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 51) = a (.wire 52 31) * a (.virt 10266) := by
  have c35079 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.1
  have c35080 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.1
  have c35081 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.1
  have e_562_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_12
  simp only [← c35079, ← c35080, ← c35081] at e_562_12
  have hr := e_562_12
  linear_combination hr

theorem publicBatchWrapper86_f10896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 55) = a (.wire 52 31) * a (.virt 10267) := by
  have c35082 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35083 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35084 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_13
  simp only [← c35082, ← c35083, ← c35084] at e_562_13
  have hr := e_562_13
  linear_combination hr

theorem publicBatchWrapper86_f10897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 59) = a (.wire 52 31) * a (.virt 10268) := by
  have c35085 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35086 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35087 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_14
  simp only [← c35085, ← c35086, ← c35087] at e_562_14
  have hr := e_562_14
  linear_combination hr

theorem publicBatchWrapper86_f10898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 63) = a (.wire 52 31) * a (.virt 10269) := by
  have c35088 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35089 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35090 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_15
  simp only [← c35088, ← c35089, ← c35090] at e_562_15
  have hr := e_562_15
  linear_combination hr

theorem publicBatchWrapper86_f10899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 67) = a (.wire 52 31) * a (.virt 10270) := by
  have c35091 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35092 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35093 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_16
  simp only [← c35091, ← c35092, ← c35093] at e_562_16
  have hr := e_562_16
  linear_combination hr

theorem publicBatchWrapper86_f10900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 71) = a (.wire 52 31) * a (.virt 10271) := by
  have c35094 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35095 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35096 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_17
  simp only [← c35094, ← c35095, ← c35096] at e_562_17
  have hr := e_562_17
  linear_combination hr

theorem publicBatchWrapper86_f10901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 75) = a (.wire 52 31) * a (.virt 10272) := by
  have c35097 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35098 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35099 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_18
  simp only [← c35097, ← c35098, ← c35099] at e_562_18
  have hr := e_562_18
  linear_combination hr

theorem publicBatchWrapper86_f10902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 562 79) = a (.wire 52 31) * a (.virt 10273) := by
  have c35100 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35101 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35102 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_562_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row562 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_562_19
  simp only [← c35100, ← c35101, ← c35102] at e_562_19
  have hr := e_562_19
  linear_combination hr

theorem publicBatchWrapper86_f10903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 3) = a (.wire 52 31) * a (.virt 10274) := by
  have c35103 := (publicBatchWrapper86_copies1096 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35104 := (publicBatchWrapper86_copies1097 a h).1
  have c35105 := (publicBatchWrapper86_copies1097 a h).2.1
  have e_563_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_0
  simp only [← c35103, ← c35104, ← c35105] at e_563_0
  have hr := e_563_0
  linear_combination hr

theorem publicBatchWrapper86_f10904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 7) = a (.wire 52 31) * a (.virt 10275) := by
  have c35106 := (publicBatchWrapper86_copies1097 a h).2.2.1
  have c35107 := (publicBatchWrapper86_copies1097 a h).2.2.2.1
  have c35108 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.1
  have e_563_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_1
  simp only [← c35106, ← c35107, ← c35108] at e_563_1
  have hr := e_563_1
  linear_combination hr

theorem publicBatchWrapper86_f10905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 11) = a (.wire 52 31) * a (.virt 10276) := by
  have c35109 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.1
  have c35110 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.1
  have c35111 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.1
  have e_563_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_2
  simp only [← c35109, ← c35110, ← c35111] at e_563_2
  have hr := e_563_2
  linear_combination hr

theorem publicBatchWrapper86_f10906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 15) = a (.wire 52 31) * a (.virt 10277) := by
  have c35112 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.1
  have c35113 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.1
  have c35114 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_563_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_3
  simp only [← c35112, ← c35113, ← c35114] at e_563_3
  have hr := e_563_3
  linear_combination hr

theorem publicBatchWrapper86_f10907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 19) = a (.wire 52 31) * a (.virt 10278) := by
  have c35115 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35116 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35117 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_4
  simp only [← c35115, ← c35116, ← c35117] at e_563_4
  have hr := e_563_4
  linear_combination hr

theorem publicBatchWrapper86_f10908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 23) = a (.wire 52 31) * a (.virt 10279) := by
  have c35118 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35119 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35120 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_5
  simp only [← c35118, ← c35119, ← c35120] at e_563_5
  have hr := e_563_5
  linear_combination hr

theorem publicBatchWrapper86_f10909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 27) = a (.wire 52 31) * a (.virt 10280) := by
  have c35121 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35122 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35123 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_6
  simp only [← c35121, ← c35122, ← c35123] at e_563_6
  have hr := e_563_6
  linear_combination hr

theorem publicBatchWrapper86_f10910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 31) = a (.wire 52 31) * a (.virt 10281) := by
  have c35124 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35125 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35126 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_7
  simp only [← c35124, ← c35125, ← c35126] at e_563_7
  have hr := e_563_7
  linear_combination hr

theorem publicBatchWrapper86_f10911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 35) = a (.wire 52 31) * a (.virt 10282) := by
  have c35127 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35128 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35129 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_8
  simp only [← c35127, ← c35128, ← c35129] at e_563_8
  have hr := e_563_8
  linear_combination hr

theorem publicBatchWrapper86_f10912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 39) = a (.wire 52 31) * a (.virt 10283) := by
  have c35130 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35131 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35132 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_9
  simp only [← c35130, ← c35131, ← c35132] at e_563_9
  have hr := e_563_9
  linear_combination hr

theorem publicBatchWrapper86_f10913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 43) = a (.wire 52 31) * a (.virt 10284) := by
  have c35133 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35134 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35135 := (publicBatchWrapper86_copies1097 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_563_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_10
  simp only [← c35133, ← c35134, ← c35135] at e_563_10
  have hr := e_563_10
  linear_combination hr

theorem publicBatchWrapper86_f10914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 47) = a (.wire 52 31) * a (.virt 10285) := by
  have c35136 := (publicBatchWrapper86_copies1098 a h).1
  have c35137 := (publicBatchWrapper86_copies1098 a h).2.1
  have c35138 := (publicBatchWrapper86_copies1098 a h).2.2.1
  have e_563_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_11
  simp only [← c35136, ← c35137, ← c35138] at e_563_11
  have hr := e_563_11
  linear_combination hr

theorem publicBatchWrapper86_f10915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 51) = a (.wire 52 31) * a (.virt 10286) := by
  have c35139 := (publicBatchWrapper86_copies1098 a h).2.2.2.1
  have c35140 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.1
  have c35141 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.1
  have e_563_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_12
  simp only [← c35139, ← c35140, ← c35141] at e_563_12
  have hr := e_563_12
  linear_combination hr

theorem publicBatchWrapper86_f10916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 55) = a (.wire 52 31) * a (.virt 10287) := by
  have c35142 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.1
  have c35143 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.1
  have c35144 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.1
  have e_563_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_13
  simp only [← c35142, ← c35143, ← c35144] at e_563_13
  have hr := e_563_13
  linear_combination hr

theorem publicBatchWrapper86_f10917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 59) = a (.wire 52 31) * a (.virt 10288) := by
  have c35145 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.1
  have c35146 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35147 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_14
  simp only [← c35145, ← c35146, ← c35147] at e_563_14
  have hr := e_563_14
  linear_combination hr

theorem publicBatchWrapper86_f10918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 63) = a (.wire 52 31) * a (.virt 10289) := by
  have c35148 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35149 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35150 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_15
  simp only [← c35148, ← c35149, ← c35150] at e_563_15
  have hr := e_563_15
  linear_combination hr

theorem publicBatchWrapper86_f10919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 67) = a (.wire 52 31) * a (.virt 10290) := by
  have c35151 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35152 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35153 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_16
  simp only [← c35151, ← c35152, ← c35153] at e_563_16
  have hr := e_563_16
  linear_combination hr

theorem publicBatchWrapper86_f10920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 71) = a (.wire 52 31) * a (.virt 10291) := by
  have c35154 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35155 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35156 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_17
  simp only [← c35154, ← c35155, ← c35156] at e_563_17
  have hr := e_563_17
  linear_combination hr

theorem publicBatchWrapper86_f10921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 75) = a (.wire 52 31) * a (.virt 10292) := by
  have c35157 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35158 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35159 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_18
  simp only [← c35157, ← c35158, ← c35159] at e_563_18
  have hr := e_563_18
  linear_combination hr

theorem publicBatchWrapper86_f10922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 563 79) = a (.wire 52 31) * a (.virt 10293) := by
  have c35160 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35161 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35162 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_563_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row563 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_563_19
  simp only [← c35160, ← c35161, ← c35162] at e_563_19
  have hr := e_563_19
  linear_combination hr

theorem publicBatchWrapper86_f10923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 3) = a (.wire 52 31) * a (.virt 10294) := by
  have c35163 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35164 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35165 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_0
  simp only [← c35163, ← c35164, ← c35165] at e_564_0
  have hr := e_564_0
  linear_combination hr

theorem publicBatchWrapper86_f10924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 7) = a (.wire 52 31) * a (.virt 10295) := by
  have c35166 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35167 := (publicBatchWrapper86_copies1098 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35168 := (publicBatchWrapper86_copies1099 a h).1
  have e_564_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_1
  simp only [← c35166, ← c35167, ← c35168] at e_564_1
  have hr := e_564_1
  linear_combination hr

theorem publicBatchWrapper86_f10925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 11) = a (.wire 52 31) * a (.virt 10296) := by
  have c35169 := (publicBatchWrapper86_copies1099 a h).2.1
  have c35170 := (publicBatchWrapper86_copies1099 a h).2.2.1
  have c35171 := (publicBatchWrapper86_copies1099 a h).2.2.2.1
  have e_564_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_2
  simp only [← c35169, ← c35170, ← c35171] at e_564_2
  have hr := e_564_2
  linear_combination hr

theorem publicBatchWrapper86_f10926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 15) = a (.wire 52 31) * a (.virt 10297) := by
  have c35172 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.1
  have c35173 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.1
  have c35174 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.1
  have e_564_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_3
  simp only [← c35172, ← c35173, ← c35174] at e_564_3
  have hr := e_564_3
  linear_combination hr

theorem publicBatchWrapper86_f10927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 19) = a (.wire 52 31) * a (.virt 10298) := by
  have c35175 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.1
  have c35176 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.1
  have c35177 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.1
  have e_564_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_4
  simp only [← c35175, ← c35176, ← c35177] at e_564_4
  have hr := e_564_4
  linear_combination hr

theorem publicBatchWrapper86_f10928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 23) = a (.wire 52 31) * a (.virt 10299) := by
  have c35178 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35179 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35180 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_5
  simp only [← c35178, ← c35179, ← c35180] at e_564_5
  have hr := e_564_5
  linear_combination hr

theorem publicBatchWrapper86_f10929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 27) = a (.wire 52 31) * a (.virt 10300) := by
  have c35181 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35182 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35183 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_6
  simp only [← c35181, ← c35182, ← c35183] at e_564_6
  have hr := e_564_6
  linear_combination hr

theorem publicBatchWrapper86_f10930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 31) = a (.wire 52 31) * a (.virt 10301) := by
  have c35184 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35185 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35186 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_7
  simp only [← c35184, ← c35185, ← c35186] at e_564_7
  have hr := e_564_7
  linear_combination hr

theorem publicBatchWrapper86_f10931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 35) = a (.wire 52 31) * a (.virt 10302) := by
  have c35187 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35188 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35189 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_8
  simp only [← c35187, ← c35188, ← c35189] at e_564_8
  have hr := e_564_8
  linear_combination hr

theorem publicBatchWrapper86_f10932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 39) = a (.wire 52 31) * a (.virt 10303) := by
  have c35190 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35191 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35192 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_9
  simp only [← c35190, ← c35191, ← c35192] at e_564_9
  have hr := e_564_9
  linear_combination hr

theorem publicBatchWrapper86_f10933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 43) = a (.wire 52 31) * a (.virt 10304) := by
  have c35193 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35194 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35195 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_10
  simp only [← c35193, ← c35194, ← c35195] at e_564_10
  have hr := e_564_10
  linear_combination hr

theorem publicBatchWrapper86_f10934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 47) = a (.wire 52 31) * a (.virt 10305) := by
  have c35196 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35197 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35198 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_11
  simp only [← c35196, ← c35197, ← c35198] at e_564_11
  have hr := e_564_11
  linear_combination hr

theorem publicBatchWrapper86_f10935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 51) = a (.wire 52 31) * a (.virt 10306) := by
  have c35199 := (publicBatchWrapper86_copies1099 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35200 := (publicBatchWrapper86_copies1100 a h).1
  have c35201 := (publicBatchWrapper86_copies1100 a h).2.1
  have e_564_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_12
  simp only [← c35199, ← c35200, ← c35201] at e_564_12
  have hr := e_564_12
  linear_combination hr

theorem publicBatchWrapper86_f10936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 55) = a (.wire 52 31) * a (.virt 10307) := by
  have c35202 := (publicBatchWrapper86_copies1100 a h).2.2.1
  have c35203 := (publicBatchWrapper86_copies1100 a h).2.2.2.1
  have c35204 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.1
  have e_564_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_13
  simp only [← c35202, ← c35203, ← c35204] at e_564_13
  have hr := e_564_13
  linear_combination hr

theorem publicBatchWrapper86_f10937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 59) = a (.wire 52 31) * a (.virt 10308) := by
  have c35205 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.1
  have c35206 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.1
  have c35207 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.1
  have e_564_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_14
  simp only [← c35205, ← c35206, ← c35207] at e_564_14
  have hr := e_564_14
  linear_combination hr

theorem publicBatchWrapper86_f10938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 63) = a (.wire 52 31) * a (.virt 10309) := by
  have c35208 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.1
  have c35209 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.1
  have c35210 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_564_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_15
  simp only [← c35208, ← c35209, ← c35210] at e_564_15
  have hr := e_564_15
  linear_combination hr

theorem publicBatchWrapper86_f10939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 67) = a (.wire 52 31) * a (.virt 10310) := by
  have c35211 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35212 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35213 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_16
  simp only [← c35211, ← c35212, ← c35213] at e_564_16
  have hr := e_564_16
  linear_combination hr

theorem publicBatchWrapper86_f10940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 71) = a (.wire 52 31) * a (.virt 10311) := by
  have c35214 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35215 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35216 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_17
  simp only [← c35214, ← c35215, ← c35216] at e_564_17
  have hr := e_564_17
  linear_combination hr

theorem publicBatchWrapper86_f10941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 75) = a (.wire 52 31) * a (.virt 10312) := by
  have c35217 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35218 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35219 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_18
  simp only [← c35217, ← c35218, ← c35219] at e_564_18
  have hr := e_564_18
  linear_combination hr

theorem publicBatchWrapper86_f10942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 564 79) = a (.wire 52 31) * a (.virt 10313) := by
  have c35220 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35221 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35222 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_564_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row564 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_564_19
  simp only [← c35220, ← c35221, ← c35222] at e_564_19
  have hr := e_564_19
  linear_combination hr

theorem publicBatchWrapper86_f10943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 3) = a (.wire 52 31) * a (.virt 10314) := by
  have c35223 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35224 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35225 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_0
  simp only [← c35223, ← c35224, ← c35225] at e_565_0
  have hr := e_565_0
  linear_combination hr

theorem publicBatchWrapper86_f10944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 7) = a (.wire 52 31) * a (.virt 10315) := by
  have c35226 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35227 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35228 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_1
  simp only [← c35226, ← c35227, ← c35228] at e_565_1
  have hr := e_565_1
  linear_combination hr

theorem publicBatchWrapper86_f10945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 11) = a (.wire 52 31) * a (.virt 10316) := by
  have c35229 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35230 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35231 := (publicBatchWrapper86_copies1100 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_565_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_2
  simp only [← c35229, ← c35230, ← c35231] at e_565_2
  have hr := e_565_2
  linear_combination hr

theorem publicBatchWrapper86_f10946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 15) = a (.wire 52 31) * a (.virt 10317) := by
  have c35232 := (publicBatchWrapper86_copies1101 a h).1
  have c35233 := (publicBatchWrapper86_copies1101 a h).2.1
  have c35234 := (publicBatchWrapper86_copies1101 a h).2.2.1
  have e_565_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_3
  simp only [← c35232, ← c35233, ← c35234] at e_565_3
  have hr := e_565_3
  linear_combination hr

theorem publicBatchWrapper86_f10947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 19) = a (.wire 52 31) * a (.virt 10318) := by
  have c35235 := (publicBatchWrapper86_copies1101 a h).2.2.2.1
  have c35236 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.1
  have c35237 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.1
  have e_565_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_4
  simp only [← c35235, ← c35236, ← c35237] at e_565_4
  have hr := e_565_4
  linear_combination hr

theorem publicBatchWrapper86_f10948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 23) = a (.wire 52 31) * a (.virt 10319) := by
  have c35238 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.1
  have c35239 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.1
  have c35240 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.1
  have e_565_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_5
  simp only [← c35238, ← c35239, ← c35240] at e_565_5
  have hr := e_565_5
  linear_combination hr

theorem publicBatchWrapper86_f10949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 27) = a (.wire 52 31) * a (.virt 10320) := by
  have c35241 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.1
  have c35242 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35243 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_6
  simp only [← c35241, ← c35242, ← c35243] at e_565_6
  have hr := e_565_6
  linear_combination hr

theorem publicBatchWrapper86_f10950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 31) = a (.wire 52 31) * a (.virt 10321) := by
  have c35244 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35245 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35246 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_7
  simp only [← c35244, ← c35245, ← c35246] at e_565_7
  have hr := e_565_7
  linear_combination hr

theorem publicBatchWrapper86_f10951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 35) = a (.wire 52 31) * a (.virt 10322) := by
  have c35247 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35248 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35249 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_8
  simp only [← c35247, ← c35248, ← c35249] at e_565_8
  have hr := e_565_8
  linear_combination hr

theorem publicBatchWrapper86_f10952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 39) = a (.wire 52 31) * a (.virt 10323) := by
  have c35250 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35251 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35252 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_9
  simp only [← c35250, ← c35251, ← c35252] at e_565_9
  have hr := e_565_9
  linear_combination hr

theorem publicBatchWrapper86_f10953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 43) = a (.wire 52 31) * a (.virt 10324) := by
  have c35253 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35254 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35255 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_10
  simp only [← c35253, ← c35254, ← c35255] at e_565_10
  have hr := e_565_10
  linear_combination hr

theorem publicBatchWrapper86_f10954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 47) = a (.wire 52 31) * a (.virt 10325) := by
  have c35256 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35257 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35258 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_11
  simp only [← c35256, ← c35257, ← c35258] at e_565_11
  have hr := e_565_11
  linear_combination hr

theorem publicBatchWrapper86_f10955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 51) = a (.wire 52 31) * a (.virt 10326) := by
  have c35259 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35260 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35261 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_12
  simp only [← c35259, ← c35260, ← c35261] at e_565_12
  have hr := e_565_12
  linear_combination hr

theorem publicBatchWrapper86_f10956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 55) = a (.wire 52 31) * a (.virt 10327) := by
  have c35262 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35263 := (publicBatchWrapper86_copies1101 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35264 := (publicBatchWrapper86_copies1102 a h).1
  have e_565_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_13
  simp only [← c35262, ← c35263, ← c35264] at e_565_13
  have hr := e_565_13
  linear_combination hr

theorem publicBatchWrapper86_f10957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 59) = a (.wire 52 31) * a (.virt 10328) := by
  have c35265 := (publicBatchWrapper86_copies1102 a h).2.1
  have c35266 := (publicBatchWrapper86_copies1102 a h).2.2.1
  have c35267 := (publicBatchWrapper86_copies1102 a h).2.2.2.1
  have e_565_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_14
  simp only [← c35265, ← c35266, ← c35267] at e_565_14
  have hr := e_565_14
  linear_combination hr

theorem publicBatchWrapper86_f10958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 63) = a (.wire 52 31) * a (.virt 10329) := by
  have c35268 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.1
  have c35269 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.1
  have c35270 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.1
  have e_565_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_15
  simp only [← c35268, ← c35269, ← c35270] at e_565_15
  have hr := e_565_15
  linear_combination hr

theorem publicBatchWrapper86_f10959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 67) = a (.wire 52 31) * a (.virt 10330) := by
  have c35271 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.1
  have c35272 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.1
  have c35273 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.1
  have e_565_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_16
  simp only [← c35271, ← c35272, ← c35273] at e_565_16
  have hr := e_565_16
  linear_combination hr

theorem publicBatchWrapper86_f10960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 71) = a (.wire 52 31) * a (.virt 10331) := by
  have c35274 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35275 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35276 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_17
  simp only [← c35274, ← c35275, ← c35276] at e_565_17
  have hr := e_565_17
  linear_combination hr

theorem publicBatchWrapper86_f10961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 75) = a (.wire 52 31) * a (.virt 10332) := by
  have c35277 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35278 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35279 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_18
  simp only [← c35277, ← c35278, ← c35279] at e_565_18
  have hr := e_565_18
  linear_combination hr

theorem publicBatchWrapper86_f10962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 565 79) = a (.wire 52 31) * a (.virt 10333) := by
  have c35280 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35281 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35282 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_565_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row565 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_565_19
  simp only [← c35280, ← c35281, ← c35282] at e_565_19
  have hr := e_565_19
  linear_combination hr

theorem publicBatchWrapper86_f10963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 3) = a (.wire 52 31) * a (.virt 10334) := by
  have c35283 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35284 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35285 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_0
  simp only [← c35283, ← c35284, ← c35285] at e_566_0
  have hr := e_566_0
  linear_combination hr

theorem publicBatchWrapper86_f10964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 7) = a (.wire 52 31) * a (.virt 10335) := by
  have c35286 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35287 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35288 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_1
  simp only [← c35286, ← c35287, ← c35288] at e_566_1
  have hr := e_566_1
  linear_combination hr

theorem publicBatchWrapper86_f10965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 11) = a (.wire 52 31) * a (.virt 10336) := by
  have c35289 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35290 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35291 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_2
  simp only [← c35289, ← c35290, ← c35291] at e_566_2
  have hr := e_566_2
  linear_combination hr

theorem publicBatchWrapper86_f10966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 15) = a (.wire 52 31) * a (.virt 10337) := by
  have c35292 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35293 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35294 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_3
  simp only [← c35292, ← c35293, ← c35294] at e_566_3
  have hr := e_566_3
  linear_combination hr

theorem publicBatchWrapper86_f10967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 19) = a (.wire 52 31) * a (.virt 10338) := by
  have c35295 := (publicBatchWrapper86_copies1102 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35296 := (publicBatchWrapper86_copies1103 a h).1
  have c35297 := (publicBatchWrapper86_copies1103 a h).2.1
  have e_566_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_4
  simp only [← c35295, ← c35296, ← c35297] at e_566_4
  have hr := e_566_4
  linear_combination hr

theorem publicBatchWrapper86_f10968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 23) = a (.wire 52 31) * a (.virt 10339) := by
  have c35298 := (publicBatchWrapper86_copies1103 a h).2.2.1
  have c35299 := (publicBatchWrapper86_copies1103 a h).2.2.2.1
  have c35300 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.1
  have e_566_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_5
  simp only [← c35298, ← c35299, ← c35300] at e_566_5
  have hr := e_566_5
  linear_combination hr

theorem publicBatchWrapper86_f10969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 27) = a (.wire 52 31) * a (.virt 10340) := by
  have c35301 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.1
  have c35302 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.1
  have c35303 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.1
  have e_566_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_6
  simp only [← c35301, ← c35302, ← c35303] at e_566_6
  have hr := e_566_6
  linear_combination hr

theorem publicBatchWrapper86_f10970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 31) = a (.wire 52 31) * a (.virt 10341) := by
  have c35304 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.1
  have c35305 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.1
  have c35306 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_566_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_7
  simp only [← c35304, ← c35305, ← c35306] at e_566_7
  have hr := e_566_7
  linear_combination hr

theorem publicBatchWrapper86_f10971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 35) = a (.wire 52 31) * a (.virt 10342) := by
  have c35307 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35308 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35309 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_8
  simp only [← c35307, ← c35308, ← c35309] at e_566_8
  have hr := e_566_8
  linear_combination hr

theorem publicBatchWrapper86_f10972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 39) = a (.wire 52 31) * a (.virt 10343) := by
  have c35310 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35311 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35312 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_9
  simp only [← c35310, ← c35311, ← c35312] at e_566_9
  have hr := e_566_9
  linear_combination hr

theorem publicBatchWrapper86_f10973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 43) = a (.wire 52 31) * a (.virt 10344) := by
  have c35313 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35314 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35315 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_10
  simp only [← c35313, ← c35314, ← c35315] at e_566_10
  have hr := e_566_10
  linear_combination hr

theorem publicBatchWrapper86_f10974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 47) = a (.wire 52 31) * a (.virt 10345) := by
  have c35316 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35317 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35318 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_11
  simp only [← c35316, ← c35317, ← c35318] at e_566_11
  have hr := e_566_11
  linear_combination hr

theorem publicBatchWrapper86_f10975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 51) = a (.wire 52 31) * a (.virt 10346) := by
  have c35319 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35320 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35321 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_12
  simp only [← c35319, ← c35320, ← c35321] at e_566_12
  have hr := e_566_12
  linear_combination hr

theorem publicBatchWrapper86_f10976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 55) = a (.wire 52 31) * a (.virt 10347) := by
  have c35322 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35323 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35324 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_13
  simp only [← c35322, ← c35323, ← c35324] at e_566_13
  have hr := e_566_13
  linear_combination hr

theorem publicBatchWrapper86_f10977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 59) = a (.wire 52 31) * a (.virt 10348) := by
  have c35325 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35326 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35327 := (publicBatchWrapper86_copies1103 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_566_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_14
  simp only [← c35325, ← c35326, ← c35327] at e_566_14
  have hr := e_566_14
  linear_combination hr

theorem publicBatchWrapper86_f10978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 63) = a (.wire 52 31) * a (.virt 10349) := by
  have c35328 := (publicBatchWrapper86_copies1104 a h).1
  have c35329 := (publicBatchWrapper86_copies1104 a h).2.1
  have c35330 := (publicBatchWrapper86_copies1104 a h).2.2.1
  have e_566_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_15
  simp only [← c35328, ← c35329, ← c35330] at e_566_15
  have hr := e_566_15
  linear_combination hr

theorem publicBatchWrapper86_f10979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 67) = a (.wire 52 31) * a (.virt 10350) := by
  have c35331 := (publicBatchWrapper86_copies1104 a h).2.2.2.1
  have c35332 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.1
  have c35333 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.1
  have e_566_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_16
  simp only [← c35331, ← c35332, ← c35333] at e_566_16
  have hr := e_566_16
  linear_combination hr

theorem publicBatchWrapper86_f10980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 71) = a (.wire 52 31) * a (.virt 10351) := by
  have c35334 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.1
  have c35335 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.1
  have c35336 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.1
  have e_566_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_17
  simp only [← c35334, ← c35335, ← c35336] at e_566_17
  have hr := e_566_17
  linear_combination hr

theorem publicBatchWrapper86_f10981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 75) = a (.wire 52 31) * a (.virt 10352) := by
  have c35337 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.1
  have c35338 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35339 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_18
  simp only [← c35337, ← c35338, ← c35339] at e_566_18
  have hr := e_566_18
  linear_combination hr

theorem publicBatchWrapper86_f10982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 566 79) = a (.wire 52 31) * a (.virt 10353) := by
  have c35340 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35341 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35342 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_566_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row566 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_566_19
  simp only [← c35340, ← c35341, ← c35342] at e_566_19
  have hr := e_566_19
  linear_combination hr

theorem publicBatchWrapper86_f10983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 3) = a (.wire 52 31) * a (.virt 10354) := by
  have c35343 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35344 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35345 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_0
  simp only [← c35343, ← c35344, ← c35345] at e_567_0
  have hr := e_567_0
  linear_combination hr

theorem publicBatchWrapper86_f10984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 7) = a (.wire 52 31) * a (.virt 10355) := by
  have c35346 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35347 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35348 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_1
  simp only [← c35346, ← c35347, ← c35348] at e_567_1
  have hr := e_567_1
  linear_combination hr

theorem publicBatchWrapper86_f10985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 11) = a (.wire 52 31) * a (.virt 10356) := by
  have c35349 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35350 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35351 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_2
  simp only [← c35349, ← c35350, ← c35351] at e_567_2
  have hr := e_567_2
  linear_combination hr

theorem publicBatchWrapper86_f10986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 15) = a (.wire 52 31) * a (.virt 10357) := by
  have c35352 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35353 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35354 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_3
  simp only [← c35352, ← c35353, ← c35354] at e_567_3
  have hr := e_567_3
  linear_combination hr

theorem publicBatchWrapper86_f10987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 19) = a (.wire 52 31) * a (.virt 10358) := by
  have c35355 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35356 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35357 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_4
  simp only [← c35355, ← c35356, ← c35357] at e_567_4
  have hr := e_567_4
  linear_combination hr

theorem publicBatchWrapper86_f10988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 23) = a (.wire 52 31) * a (.virt 10359) := by
  have c35358 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35359 := (publicBatchWrapper86_copies1104 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35360 := (publicBatchWrapper86_copies1105 a h).1
  have e_567_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_5
  simp only [← c35358, ← c35359, ← c35360] at e_567_5
  have hr := e_567_5
  linear_combination hr

theorem publicBatchWrapper86_f10989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 27) = a (.wire 52 31) * a (.virt 10360) := by
  have c35361 := (publicBatchWrapper86_copies1105 a h).2.1
  have c35362 := (publicBatchWrapper86_copies1105 a h).2.2.1
  have c35363 := (publicBatchWrapper86_copies1105 a h).2.2.2.1
  have e_567_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_6
  simp only [← c35361, ← c35362, ← c35363] at e_567_6
  have hr := e_567_6
  linear_combination hr

theorem publicBatchWrapper86_f10990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 31) = a (.wire 52 31) * a (.virt 10361) := by
  have c35364 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.1
  have c35365 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.1
  have c35366 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.1
  have e_567_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_7
  simp only [← c35364, ← c35365, ← c35366] at e_567_7
  have hr := e_567_7
  linear_combination hr

theorem publicBatchWrapper86_f10991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 35) = a (.wire 52 31) * a (.virt 10362) := by
  have c35367 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.1
  have c35368 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.1
  have c35369 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.1
  have e_567_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_8
  simp only [← c35367, ← c35368, ← c35369] at e_567_8
  have hr := e_567_8
  linear_combination hr

theorem publicBatchWrapper86_f10992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 39) = a (.wire 52 31) * a (.virt 10363) := by
  have c35370 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35371 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35372 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_9
  simp only [← c35370, ← c35371, ← c35372] at e_567_9
  have hr := e_567_9
  linear_combination hr

theorem publicBatchWrapper86_f10993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 43) = a (.wire 52 31) * a (.virt 10364) := by
  have c35373 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35374 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35375 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_10
  simp only [← c35373, ← c35374, ← c35375] at e_567_10
  have hr := e_567_10
  linear_combination hr

theorem publicBatchWrapper86_f10994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 47) = a (.wire 52 31) * a (.virt 10365) := by
  have c35376 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35377 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35378 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_11
  simp only [← c35376, ← c35377, ← c35378] at e_567_11
  have hr := e_567_11
  linear_combination hr

theorem publicBatchWrapper86_f10995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 51) = a (.wire 52 31) * a (.virt 10366) := by
  have c35379 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35380 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35381 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_12
  simp only [← c35379, ← c35380, ← c35381] at e_567_12
  have hr := e_567_12
  linear_combination hr

theorem publicBatchWrapper86_f10996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 55) = a (.wire 52 31) * a (.virt 10367) := by
  have c35382 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35383 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35384 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_13
  simp only [← c35382, ← c35383, ← c35384] at e_567_13
  have hr := e_567_13
  linear_combination hr

theorem publicBatchWrapper86_f10997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 59) = a (.wire 52 31) * a (.virt 10368) := by
  have c35385 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35386 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35387 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_14
  simp only [← c35385, ← c35386, ← c35387] at e_567_14
  have hr := e_567_14
  linear_combination hr

theorem publicBatchWrapper86_f10998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 63) = a (.wire 52 31) * a (.virt 10369) := by
  have c35388 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35389 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35390 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_567_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_15
  simp only [← c35388, ← c35389, ← c35390] at e_567_15
  have hr := e_567_15
  linear_combination hr

theorem publicBatchWrapper86_f10999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 67) = a (.wire 52 67) * a (.virt 10410) := by
  have c35391 := (publicBatchWrapper86_copies1105 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35392 := (publicBatchWrapper86_copies1106 a h).1
  have c35393 := (publicBatchWrapper86_copies1106 a h).2.1
  have e_567_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_16
  simp only [← c35391, ← c35392, ← c35393] at e_567_16
  have hr := e_567_16
  linear_combination hr

theorem publicBatchWrapper86_f11000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 71) = a (.wire 52 67) * a (.virt 10411) := by
  have c35394 := (publicBatchWrapper86_copies1106 a h).2.2.1
  have c35395 := (publicBatchWrapper86_copies1106 a h).2.2.2.1
  have c35396 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.1
  have e_567_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_17
  simp only [← c35394, ← c35395, ← c35396] at e_567_17
  have hr := e_567_17
  linear_combination hr

theorem publicBatchWrapper86_f11001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 75) = a (.wire 52 67) * a (.virt 10412) := by
  have c35397 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.1
  have c35398 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.1
  have c35399 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.1
  have e_567_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_18
  simp only [← c35397, ← c35398, ← c35399] at e_567_18
  have hr := e_567_18
  linear_combination hr

theorem publicBatchWrapper86_f11002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 567 79) = a (.wire 52 67) * a (.virt 10413) := by
  have c35400 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.1
  have c35401 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.1
  have c35402 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_567_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row567 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_567_19
  simp only [← c35400, ← c35401, ← c35402] at e_567_19
  have hr := e_567_19
  linear_combination hr

theorem publicBatchWrapper86_f11003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 3) = a (.wire 52 67) * a (.virt 10414) := by
  have c35403 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35404 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35405 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_0
  simp only [← c35403, ← c35404, ← c35405] at e_568_0
  have hr := e_568_0
  linear_combination hr

theorem publicBatchWrapper86_f11004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 7) = a (.wire 52 67) * a (.virt 10415) := by
  have c35406 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35407 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35408 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_1
  simp only [← c35406, ← c35407, ← c35408] at e_568_1
  have hr := e_568_1
  linear_combination hr

theorem publicBatchWrapper86_f11005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 11) = a (.wire 52 67) * a (.virt 10416) := by
  have c35409 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35410 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35411 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_2
  simp only [← c35409, ← c35410, ← c35411] at e_568_2
  have hr := e_568_2
  linear_combination hr

theorem publicBatchWrapper86_f11006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 15) = a (.wire 52 67) * a (.virt 10417) := by
  have c35412 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35413 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35414 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_3
  simp only [← c35412, ← c35413, ← c35414] at e_568_3
  have hr := e_568_3
  linear_combination hr

theorem publicBatchWrapper86_f11007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 19) = a (.wire 52 67) * a (.virt 10418) := by
  have c35415 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35416 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35417 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_4
  simp only [← c35415, ← c35416, ← c35417] at e_568_4
  have hr := e_568_4
  linear_combination hr

theorem publicBatchWrapper86_f11008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 23) = a (.wire 52 67) * a (.virt 10419) := by
  have c35418 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35419 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35420 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_5
  simp only [← c35418, ← c35419, ← c35420] at e_568_5
  have hr := e_568_5
  linear_combination hr

theorem publicBatchWrapper86_f11009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 27) = a (.wire 52 67) * a (.virt 10420) := by
  have c35421 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35422 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35423 := (publicBatchWrapper86_copies1106 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_568_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_6
  simp only [← c35421, ← c35422, ← c35423] at e_568_6
  have hr := e_568_6
  linear_combination hr

theorem publicBatchWrapper86_f11010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 31) = a (.wire 52 67) * a (.virt 10421) := by
  have c35424 := (publicBatchWrapper86_copies1107 a h).1
  have c35425 := (publicBatchWrapper86_copies1107 a h).2.1
  have c35426 := (publicBatchWrapper86_copies1107 a h).2.2.1
  have e_568_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_7
  simp only [← c35424, ← c35425, ← c35426] at e_568_7
  have hr := e_568_7
  linear_combination hr

theorem publicBatchWrapper86_f11011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 35) = a (.wire 52 67) * a (.virt 10422) := by
  have c35427 := (publicBatchWrapper86_copies1107 a h).2.2.2.1
  have c35428 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.1
  have c35429 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.1
  have e_568_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_8
  simp only [← c35427, ← c35428, ← c35429] at e_568_8
  have hr := e_568_8
  linear_combination hr

theorem publicBatchWrapper86_f11012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 39) = a (.wire 52 67) * a (.virt 10423) := by
  have c35430 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.1
  have c35431 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.1
  have c35432 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.1
  have e_568_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_9
  simp only [← c35430, ← c35431, ← c35432] at e_568_9
  have hr := e_568_9
  linear_combination hr

theorem publicBatchWrapper86_f11013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 43) = a (.wire 52 67) * a (.virt 10424) := by
  have c35433 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.1
  have c35434 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35435 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_10
  simp only [← c35433, ← c35434, ← c35435] at e_568_10
  have hr := e_568_10
  linear_combination hr

theorem publicBatchWrapper86_f11014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 47) = a (.wire 52 67) * a (.virt 10425) := by
  have c35436 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35437 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35438 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_11
  simp only [← c35436, ← c35437, ← c35438] at e_568_11
  have hr := e_568_11
  linear_combination hr

theorem publicBatchWrapper86_f11015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 51) = a (.wire 52 67) * a (.virt 10426) := by
  have c35439 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35440 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35441 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_12
  simp only [← c35439, ← c35440, ← c35441] at e_568_12
  have hr := e_568_12
  linear_combination hr

theorem publicBatchWrapper86_f11016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 55) = a (.wire 52 67) * a (.virt 10427) := by
  have c35442 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35443 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35444 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_13
  simp only [← c35442, ← c35443, ← c35444] at e_568_13
  have hr := e_568_13
  linear_combination hr

theorem publicBatchWrapper86_f11017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 59) = a (.wire 52 67) * a (.virt 10428) := by
  have c35445 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35446 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35447 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_14
  simp only [← c35445, ← c35446, ← c35447] at e_568_14
  have hr := e_568_14
  linear_combination hr

theorem publicBatchWrapper86_f11018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 63) = a (.wire 52 67) * a (.virt 10429) := by
  have c35448 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35449 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35450 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_15
  simp only [← c35448, ← c35449, ← c35450] at e_568_15
  have hr := e_568_15
  linear_combination hr

theorem publicBatchWrapper86_f11019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 67) = a (.wire 52 67) * a (.virt 10430) := by
  have c35451 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35452 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35453 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_568_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_16
  simp only [← c35451, ← c35452, ← c35453] at e_568_16
  have hr := e_568_16
  linear_combination hr

theorem publicBatchWrapper86_f11020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 71) = a (.wire 52 67) * a (.virt 10431) := by
  have c35454 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35455 := (publicBatchWrapper86_copies1107 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35456 := (publicBatchWrapper86_copies1108 a h).1
  have e_568_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_17
  simp only [← c35454, ← c35455, ← c35456] at e_568_17
  have hr := e_568_17
  linear_combination hr

theorem publicBatchWrapper86_f11021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 75) = a (.wire 52 67) * a (.virt 10432) := by
  have c35457 := (publicBatchWrapper86_copies1108 a h).2.1
  have c35458 := (publicBatchWrapper86_copies1108 a h).2.2.1
  have c35459 := (publicBatchWrapper86_copies1108 a h).2.2.2.1
  have e_568_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_18
  simp only [← c35457, ← c35458, ← c35459] at e_568_18
  have hr := e_568_18
  linear_combination hr

theorem publicBatchWrapper86_f11022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 568 79) = a (.wire 52 67) * a (.virt 10433) := by
  have c35460 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.1
  have c35461 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.1
  have c35462 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.1
  have e_568_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row568 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_568_19
  simp only [← c35460, ← c35461, ← c35462] at e_568_19
  have hr := e_568_19
  linear_combination hr

theorem publicBatchWrapper86_f11023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 3) = a (.wire 52 67) * a (.virt 10434) := by
  have c35463 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.1
  have c35464 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.1
  have c35465 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.1
  have e_569_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_0
  simp only [← c35463, ← c35464, ← c35465] at e_569_0
  have hr := e_569_0
  linear_combination hr

theorem publicBatchWrapper86_f11024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 7) = a (.wire 52 67) * a (.virt 10435) := by
  have c35466 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35467 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35468 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_1
  simp only [← c35466, ← c35467, ← c35468] at e_569_1
  have hr := e_569_1
  linear_combination hr

theorem publicBatchWrapper86_f11025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 11) = a (.wire 52 67) * a (.virt 10436) := by
  have c35469 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35470 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35471 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_2
  simp only [← c35469, ← c35470, ← c35471] at e_569_2
  have hr := e_569_2
  linear_combination hr

theorem publicBatchWrapper86_f11026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 15) = a (.wire 52 67) * a (.virt 10437) := by
  have c35472 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35473 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35474 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_3
  simp only [← c35472, ← c35473, ← c35474] at e_569_3
  have hr := e_569_3
  linear_combination hr

theorem publicBatchWrapper86_f11027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 19) = a (.wire 52 67) * a (.virt 10438) := by
  have c35475 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35476 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35477 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_4
  simp only [← c35475, ← c35476, ← c35477] at e_569_4
  have hr := e_569_4
  linear_combination hr

theorem publicBatchWrapper86_f11028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 23) = a (.wire 52 67) * a (.virt 10439) := by
  have c35478 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35479 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35480 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_5
  simp only [← c35478, ← c35479, ← c35480] at e_569_5
  have hr := e_569_5
  linear_combination hr

theorem publicBatchWrapper86_f11029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 27) = a (.wire 52 67) * a (.virt 10440) := by
  have c35481 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35482 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35483 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_6
  simp only [← c35481, ← c35482, ← c35483] at e_569_6
  have hr := e_569_6
  linear_combination hr

theorem publicBatchWrapper86_f11030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 31) = a (.wire 52 67) * a (.virt 10441) := by
  have c35484 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35485 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35486 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_7
  simp only [← c35484, ← c35485, ← c35486] at e_569_7
  have hr := e_569_7
  linear_combination hr

theorem publicBatchWrapper86_f11031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 35) = a (.wire 52 67) * a (.virt 10442) := by
  have c35487 := (publicBatchWrapper86_copies1108 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35488 := (publicBatchWrapper86_copies1109 a h).1
  have c35489 := (publicBatchWrapper86_copies1109 a h).2.1
  have e_569_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_8
  simp only [← c35487, ← c35488, ← c35489] at e_569_8
  have hr := e_569_8
  linear_combination hr

theorem publicBatchWrapper86_f11032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 39) = a (.wire 52 67) * a (.virt 10443) := by
  have c35490 := (publicBatchWrapper86_copies1109 a h).2.2.1
  have c35491 := (publicBatchWrapper86_copies1109 a h).2.2.2.1
  have c35492 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.1
  have e_569_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_9
  simp only [← c35490, ← c35491, ← c35492] at e_569_9
  have hr := e_569_9
  linear_combination hr

theorem publicBatchWrapper86_f11033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 43) = a (.wire 52 67) * a (.virt 10444) := by
  have c35493 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.1
  have c35494 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.1
  have c35495 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.1
  have e_569_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_10
  simp only [← c35493, ← c35494, ← c35495] at e_569_10
  have hr := e_569_10
  linear_combination hr

theorem publicBatchWrapper86_f11034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 47) = a (.wire 52 67) * a (.virt 10445) := by
  have c35496 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.1
  have c35497 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.1
  have c35498 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_569_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_11
  simp only [← c35496, ← c35497, ← c35498] at e_569_11
  have hr := e_569_11
  linear_combination hr

theorem publicBatchWrapper86_f11035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 51) = a (.wire 52 67) * a (.virt 10446) := by
  have c35499 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35500 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35501 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_12
  simp only [← c35499, ← c35500, ← c35501] at e_569_12
  have hr := e_569_12
  linear_combination hr

theorem publicBatchWrapper86_f11036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 55) = a (.wire 52 67) * a (.virt 10447) := by
  have c35502 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35503 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35504 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_13
  simp only [← c35502, ← c35503, ← c35504] at e_569_13
  have hr := e_569_13
  linear_combination hr

theorem publicBatchWrapper86_f11037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 59) = a (.wire 52 67) * a (.virt 10448) := by
  have c35505 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35506 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35507 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_14
  simp only [← c35505, ← c35506, ← c35507] at e_569_14
  have hr := e_569_14
  linear_combination hr

theorem publicBatchWrapper86_f11038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 63) = a (.wire 52 67) * a (.virt 10449) := by
  have c35508 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35509 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35510 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_15
  simp only [← c35508, ← c35509, ← c35510] at e_569_15
  have hr := e_569_15
  linear_combination hr

theorem publicBatchWrapper86_f11039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 67) = a (.wire 52 67) * a (.virt 10450) := by
  have c35511 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35512 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35513 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_16
  simp only [← c35511, ← c35512, ← c35513] at e_569_16
  have hr := e_569_16
  linear_combination hr

theorem publicBatchWrapper86_f11040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 71) = a (.wire 52 67) * a (.virt 10451) := by
  have c35514 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35515 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35516 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_569_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_17
  simp only [← c35514, ← c35515, ← c35516] at e_569_17
  have hr := e_569_17
  linear_combination hr

theorem publicBatchWrapper86_f11041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 75) = a (.wire 52 67) * a (.virt 10452) := by
  have c35517 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35518 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35519 := (publicBatchWrapper86_copies1109 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_569_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_18
  simp only [← c35517, ← c35518, ← c35519] at e_569_18
  have hr := e_569_18
  linear_combination hr

theorem publicBatchWrapper86_f11042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 569 79) = a (.wire 52 67) * a (.virt 10453) := by
  have c35520 := (publicBatchWrapper86_copies1110 a h).1
  have c35521 := (publicBatchWrapper86_copies1110 a h).2.1
  have c35522 := (publicBatchWrapper86_copies1110 a h).2.2.1
  have e_569_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row569 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_569_19
  simp only [← c35520, ← c35521, ← c35522] at e_569_19
  have hr := e_569_19
  linear_combination hr

theorem publicBatchWrapper86_f11043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 3) = a (.wire 52 67) * a (.virt 10454) := by
  have c35523 := (publicBatchWrapper86_copies1110 a h).2.2.2.1
  have c35524 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.1
  have c35525 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.1
  have e_570_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_0
  simp only [← c35523, ← c35524, ← c35525] at e_570_0
  have hr := e_570_0
  linear_combination hr

theorem publicBatchWrapper86_f11044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 7) = a (.wire 52 67) * a (.virt 10455) := by
  have c35526 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.1
  have c35527 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.1
  have c35528 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.1
  have e_570_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_1
  simp only [← c35526, ← c35527, ← c35528] at e_570_1
  have hr := e_570_1
  linear_combination hr

theorem publicBatchWrapper86_f11045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 11) = a (.wire 52 67) * a (.virt 10456) := by
  have c35529 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.1
  have c35530 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35531 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_2
  simp only [← c35529, ← c35530, ← c35531] at e_570_2
  have hr := e_570_2
  linear_combination hr

theorem publicBatchWrapper86_f11046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 15) = a (.wire 52 67) * a (.virt 10457) := by
  have c35532 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35533 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35534 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_3
  simp only [← c35532, ← c35533, ← c35534] at e_570_3
  have hr := e_570_3
  linear_combination hr

theorem publicBatchWrapper86_f11047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 19) = a (.wire 52 67) * a (.virt 10458) := by
  have c35535 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35536 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35537 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_4
  simp only [← c35535, ← c35536, ← c35537] at e_570_4
  have hr := e_570_4
  linear_combination hr

theorem publicBatchWrapper86_f11048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 23) = a (.wire 52 67) * a (.virt 10459) := by
  have c35538 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35539 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35540 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_5
  simp only [← c35538, ← c35539, ← c35540] at e_570_5
  have hr := e_570_5
  linear_combination hr

theorem publicBatchWrapper86_f11049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 27) = a (.wire 52 67) * a (.virt 10460) := by
  have c35541 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35542 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35543 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_6
  simp only [← c35541, ← c35542, ← c35543] at e_570_6
  have hr := e_570_6
  linear_combination hr

theorem publicBatchWrapper86_f11050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 31) = a (.wire 52 67) * a (.virt 10461) := by
  have c35544 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35545 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35546 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_7
  simp only [← c35544, ← c35545, ← c35546] at e_570_7
  have hr := e_570_7
  linear_combination hr

theorem publicBatchWrapper86_f11051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 35) = a (.wire 52 67) * a (.virt 10462) := by
  have c35547 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35548 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35549 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_8
  simp only [← c35547, ← c35548, ← c35549] at e_570_8
  have hr := e_570_8
  linear_combination hr

theorem publicBatchWrapper86_f11052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 39) = a (.wire 52 67) * a (.virt 10463) := by
  have c35550 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35551 := (publicBatchWrapper86_copies1110 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35552 := (publicBatchWrapper86_copies1111 a h).1
  have e_570_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_9
  simp only [← c35550, ← c35551, ← c35552] at e_570_9
  have hr := e_570_9
  linear_combination hr

theorem publicBatchWrapper86_f11053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 43) = a (.wire 52 67) * a (.virt 10464) := by
  have c35553 := (publicBatchWrapper86_copies1111 a h).2.1
  have c35554 := (publicBatchWrapper86_copies1111 a h).2.2.1
  have c35555 := (publicBatchWrapper86_copies1111 a h).2.2.2.1
  have e_570_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_10
  simp only [← c35553, ← c35554, ← c35555] at e_570_10
  have hr := e_570_10
  linear_combination hr

theorem publicBatchWrapper86_f11054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 47) = a (.wire 52 67) * a (.virt 10465) := by
  have c35556 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.1
  have c35557 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.1
  have c35558 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.1
  have e_570_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_11
  simp only [← c35556, ← c35557, ← c35558] at e_570_11
  have hr := e_570_11
  linear_combination hr

theorem publicBatchWrapper86_f11055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 51) = a (.wire 52 67) * a (.virt 10466) := by
  have c35559 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.1
  have c35560 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.1
  have c35561 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.1
  have e_570_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_12
  simp only [← c35559, ← c35560, ← c35561] at e_570_12
  have hr := e_570_12
  linear_combination hr

theorem publicBatchWrapper86_f11056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 55) = a (.wire 52 67) * a (.virt 10467) := by
  have c35562 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35563 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35564 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_13
  simp only [← c35562, ← c35563, ← c35564] at e_570_13
  have hr := e_570_13
  linear_combination hr

theorem publicBatchWrapper86_f11057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 59) = a (.wire 52 67) * a (.virt 10468) := by
  have c35565 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35566 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35567 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_14
  simp only [← c35565, ← c35566, ← c35567] at e_570_14
  have hr := e_570_14
  linear_combination hr

theorem publicBatchWrapper86_f11058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 63) = a (.wire 52 67) * a (.virt 10469) := by
  have c35568 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35569 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35570 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_15
  simp only [← c35568, ← c35569, ← c35570] at e_570_15
  have hr := e_570_15
  linear_combination hr

theorem publicBatchWrapper86_f11059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 67) = a (.wire 52 67) * a (.virt 10470) := by
  have c35571 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35572 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35573 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_16
  simp only [← c35571, ← c35572, ← c35573] at e_570_16
  have hr := e_570_16
  linear_combination hr

theorem publicBatchWrapper86_f11060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 71) = a (.wire 52 67) * a (.virt 10471) := by
  have c35574 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35575 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35576 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_17
  simp only [← c35574, ← c35575, ← c35576] at e_570_17
  have hr := e_570_17
  linear_combination hr

theorem publicBatchWrapper86_f11061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 75) = a (.wire 52 67) * a (.virt 10472) := by
  have c35577 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35578 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35579 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_18
  simp only [← c35577, ← c35578, ← c35579] at e_570_18
  have hr := e_570_18
  linear_combination hr

theorem publicBatchWrapper86_f11062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 570 79) = a (.wire 52 67) * a (.virt 10473) := by
  have c35580 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35581 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35582 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_570_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row570 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_570_19
  simp only [← c35580, ← c35581, ← c35582] at e_570_19
  have hr := e_570_19
  linear_combination hr

theorem publicBatchWrapper86_f11063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 3) = a (.wire 52 67) * a (.virt 10474) := by
  have c35583 := (publicBatchWrapper86_copies1111 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35584 := (publicBatchWrapper86_copies1112 a h).1
  have c35585 := (publicBatchWrapper86_copies1112 a h).2.1
  have e_571_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_0
  simp only [← c35583, ← c35584, ← c35585] at e_571_0
  have hr := e_571_0
  linear_combination hr

theorem publicBatchWrapper86_f11064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 7) = a (.wire 52 67) * a (.virt 10475) := by
  have c35586 := (publicBatchWrapper86_copies1112 a h).2.2.1
  have c35587 := (publicBatchWrapper86_copies1112 a h).2.2.2.1
  have c35588 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.1
  have e_571_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_1
  simp only [← c35586, ← c35587, ← c35588] at e_571_1
  have hr := e_571_1
  linear_combination hr

theorem publicBatchWrapper86_f11065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 11) = a (.wire 52 67) * a (.virt 10476) := by
  have c35589 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.1
  have c35590 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.1
  have c35591 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.1
  have e_571_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_2
  simp only [← c35589, ← c35590, ← c35591] at e_571_2
  have hr := e_571_2
  linear_combination hr

theorem publicBatchWrapper86_f11066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 15) = a (.wire 52 67) * a (.virt 10477) := by
  have c35592 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.1
  have c35593 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.1
  have c35594 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_571_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_3
  simp only [← c35592, ← c35593, ← c35594] at e_571_3
  have hr := e_571_3
  linear_combination hr

theorem publicBatchWrapper86_f11067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 19) = a (.wire 52 67) * a (.virt 10478) := by
  have c35595 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35596 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35597 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_4
  simp only [← c35595, ← c35596, ← c35597] at e_571_4
  have hr := e_571_4
  linear_combination hr

theorem publicBatchWrapper86_f11068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 23) = a (.wire 52 67) * a (.virt 10479) := by
  have c35598 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35599 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35600 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_5
  simp only [← c35598, ← c35599, ← c35600] at e_571_5
  have hr := e_571_5
  linear_combination hr

theorem publicBatchWrapper86_f11069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 27) = a (.wire 52 67) * a (.virt 10480) := by
  have c35601 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35602 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35603 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_6
  simp only [← c35601, ← c35602, ← c35603] at e_571_6
  have hr := e_571_6
  linear_combination hr

theorem publicBatchWrapper86_f11070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 31) = a (.wire 52 67) * a (.virt 10481) := by
  have c35604 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35605 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35606 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_7
  simp only [← c35604, ← c35605, ← c35606] at e_571_7
  have hr := e_571_7
  linear_combination hr

theorem publicBatchWrapper86_f11071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 35) = a (.wire 52 67) * a (.virt 10482) := by
  have c35607 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35608 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35609 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_8
  simp only [← c35607, ← c35608, ← c35609] at e_571_8
  have hr := e_571_8
  linear_combination hr

theorem publicBatchWrapper86_f11072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 39) = a (.wire 52 67) * a (.virt 10483) := by
  have c35610 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35611 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35612 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_9
  simp only [← c35610, ← c35611, ← c35612] at e_571_9
  have hr := e_571_9
  linear_combination hr

theorem publicBatchWrapper86_f11073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 43) = a (.wire 52 67) * a (.virt 10484) := by
  have c35613 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35614 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35615 := (publicBatchWrapper86_copies1112 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_571_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_10
  simp only [← c35613, ← c35614, ← c35615] at e_571_10
  have hr := e_571_10
  linear_combination hr

theorem publicBatchWrapper86_f11074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 47) = a (.wire 52 67) * a (.virt 10485) := by
  have c35616 := (publicBatchWrapper86_copies1113 a h).1
  have c35617 := (publicBatchWrapper86_copies1113 a h).2.1
  have c35618 := (publicBatchWrapper86_copies1113 a h).2.2.1
  have e_571_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_11
  simp only [← c35616, ← c35617, ← c35618] at e_571_11
  have hr := e_571_11
  linear_combination hr

theorem publicBatchWrapper86_f11075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 51) = a (.wire 52 67) * a (.virt 10486) := by
  have c35619 := (publicBatchWrapper86_copies1113 a h).2.2.2.1
  have c35620 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.1
  have c35621 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.1
  have e_571_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_12
  simp only [← c35619, ← c35620, ← c35621] at e_571_12
  have hr := e_571_12
  linear_combination hr

theorem publicBatchWrapper86_f11076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 55) = a (.wire 52 67) * a (.virt 10487) := by
  have c35622 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.1
  have c35623 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.1
  have c35624 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.1
  have e_571_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_13
  simp only [← c35622, ← c35623, ← c35624] at e_571_13
  have hr := e_571_13
  linear_combination hr

theorem publicBatchWrapper86_f11077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 59) = a (.wire 52 67) * a (.virt 10488) := by
  have c35625 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.1
  have c35626 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35627 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_14
  simp only [← c35625, ← c35626, ← c35627] at e_571_14
  have hr := e_571_14
  linear_combination hr

theorem publicBatchWrapper86_f11078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 63) = a (.wire 52 67) * a (.virt 10489) := by
  have c35628 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35629 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35630 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_15
  simp only [← c35628, ← c35629, ← c35630] at e_571_15
  have hr := e_571_15
  linear_combination hr

theorem publicBatchWrapper86_f11079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 67) = a (.wire 52 67) * a (.virt 10490) := by
  have c35631 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35632 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35633 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_16
  simp only [← c35631, ← c35632, ← c35633] at e_571_16
  have hr := e_571_16
  linear_combination hr

theorem publicBatchWrapper86_f11080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 71) = a (.wire 52 67) * a (.virt 10491) := by
  have c35634 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35635 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35636 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_17
  simp only [← c35634, ← c35635, ← c35636] at e_571_17
  have hr := e_571_17
  linear_combination hr

theorem publicBatchWrapper86_f11081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 75) = a (.wire 52 67) * a (.virt 10492) := by
  have c35637 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35638 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35639 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_18
  simp only [← c35637, ← c35638, ← c35639] at e_571_18
  have hr := e_571_18
  linear_combination hr

theorem publicBatchWrapper86_f11082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 571 79) = a (.wire 52 67) * a (.virt 10493) := by
  have c35640 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35641 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35642 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_571_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row571 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_571_19
  simp only [← c35640, ← c35641, ← c35642] at e_571_19
  have hr := e_571_19
  linear_combination hr

theorem publicBatchWrapper86_f11083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 3) = a (.wire 52 67) * a (.virt 10494) := by
  have c35643 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35644 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35645 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_0
  simp only [← c35643, ← c35644, ← c35645] at e_572_0
  have hr := e_572_0
  linear_combination hr

theorem publicBatchWrapper86_f11084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 7) = a (.wire 52 67) * a (.virt 10495) := by
  have c35646 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35647 := (publicBatchWrapper86_copies1113 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35648 := (publicBatchWrapper86_copies1114 a h).1
  have e_572_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_1
  simp only [← c35646, ← c35647, ← c35648] at e_572_1
  have hr := e_572_1
  linear_combination hr

theorem publicBatchWrapper86_f11085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 11) = a (.wire 52 67) * a (.virt 10496) := by
  have c35649 := (publicBatchWrapper86_copies1114 a h).2.1
  have c35650 := (publicBatchWrapper86_copies1114 a h).2.2.1
  have c35651 := (publicBatchWrapper86_copies1114 a h).2.2.2.1
  have e_572_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_2
  simp only [← c35649, ← c35650, ← c35651] at e_572_2
  have hr := e_572_2
  linear_combination hr

theorem publicBatchWrapper86_f11086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 15) = a (.wire 52 67) * a (.virt 10497) := by
  have c35652 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.1
  have c35653 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.1
  have c35654 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.1
  have e_572_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_3
  simp only [← c35652, ← c35653, ← c35654] at e_572_3
  have hr := e_572_3
  linear_combination hr

theorem publicBatchWrapper86_f11087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 19) = a (.wire 52 67) * a (.virt 10498) := by
  have c35655 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.1
  have c35656 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.1
  have c35657 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.1
  have e_572_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_4
  simp only [← c35655, ← c35656, ← c35657] at e_572_4
  have hr := e_572_4
  linear_combination hr

theorem publicBatchWrapper86_f11088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 23) = a (.wire 52 67) * a (.virt 10499) := by
  have c35658 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35659 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35660 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_5
  simp only [← c35658, ← c35659, ← c35660] at e_572_5
  have hr := e_572_5
  linear_combination hr

theorem publicBatchWrapper86_f11089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 27) = a (.wire 52 67) * a (.virt 10500) := by
  have c35661 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35662 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35663 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_6
  simp only [← c35661, ← c35662, ← c35663] at e_572_6
  have hr := e_572_6
  linear_combination hr

theorem publicBatchWrapper86_f11090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 31) = a (.wire 52 67) * a (.virt 10501) := by
  have c35664 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35665 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35666 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_7
  simp only [← c35664, ← c35665, ← c35666] at e_572_7
  have hr := e_572_7
  linear_combination hr

theorem publicBatchWrapper86_f11091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 35) = a (.wire 52 67) * a (.virt 10502) := by
  have c35667 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35668 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35669 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_8
  simp only [← c35667, ← c35668, ← c35669] at e_572_8
  have hr := e_572_8
  linear_combination hr

theorem publicBatchWrapper86_f11092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 39) = a (.wire 52 67) * a (.virt 10503) := by
  have c35670 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35671 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35672 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_9
  simp only [← c35670, ← c35671, ← c35672] at e_572_9
  have hr := e_572_9
  linear_combination hr

theorem publicBatchWrapper86_f11093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 43) = a (.wire 52 67) * a (.virt 10504) := by
  have c35673 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35674 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35675 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_10
  simp only [← c35673, ← c35674, ← c35675] at e_572_10
  have hr := e_572_10
  linear_combination hr

theorem publicBatchWrapper86_f11094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 47) = a (.wire 52 67) * a (.virt 10505) := by
  have c35676 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35677 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35678 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_11
  simp only [← c35676, ← c35677, ← c35678] at e_572_11
  have hr := e_572_11
  linear_combination hr

theorem publicBatchWrapper86_f11095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 51) = a (.wire 52 67) * a (.virt 10506) := by
  have c35679 := (publicBatchWrapper86_copies1114 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35680 := (publicBatchWrapper86_copies1115 a h).1
  have c35681 := (publicBatchWrapper86_copies1115 a h).2.1
  have e_572_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_12
  simp only [← c35679, ← c35680, ← c35681] at e_572_12
  have hr := e_572_12
  linear_combination hr

theorem publicBatchWrapper86_f11096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 55) = a (.wire 52 67) * a (.virt 10507) := by
  have c35682 := (publicBatchWrapper86_copies1115 a h).2.2.1
  have c35683 := (publicBatchWrapper86_copies1115 a h).2.2.2.1
  have c35684 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.1
  have e_572_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_13
  simp only [← c35682, ← c35683, ← c35684] at e_572_13
  have hr := e_572_13
  linear_combination hr

theorem publicBatchWrapper86_f11097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 59) = a (.wire 52 67) * a (.virt 10508) := by
  have c35685 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.1
  have c35686 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.1
  have c35687 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.1
  have e_572_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_14
  simp only [← c35685, ← c35686, ← c35687] at e_572_14
  have hr := e_572_14
  linear_combination hr

theorem publicBatchWrapper86_f11098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 63) = a (.wire 52 67) * a (.virt 10509) := by
  have c35688 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.1
  have c35689 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.1
  have c35690 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_572_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_15
  simp only [← c35688, ← c35689, ← c35690] at e_572_15
  have hr := e_572_15
  linear_combination hr

theorem publicBatchWrapper86_f11099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 67) = a (.wire 52 67) * a (.virt 10510) := by
  have c35691 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35692 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35693 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_16
  simp only [← c35691, ← c35692, ← c35693] at e_572_16
  have hr := e_572_16
  linear_combination hr

theorem publicBatchWrapper86_f11100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 71) = a (.wire 52 67) * a (.virt 10511) := by
  have c35694 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35695 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35696 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_17
  simp only [← c35694, ← c35695, ← c35696] at e_572_17
  have hr := e_572_17
  linear_combination hr

theorem publicBatchWrapper86_f11101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 75) = a (.wire 52 67) * a (.virt 10512) := by
  have c35697 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35698 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35699 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_18
  simp only [← c35697, ← c35698, ← c35699] at e_572_18
  have hr := e_572_18
  linear_combination hr

theorem publicBatchWrapper86_f11102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 572 79) = a (.wire 52 67) * a (.virt 10513) := by
  have c35700 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35701 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35702 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_572_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row572 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_572_19
  simp only [← c35700, ← c35701, ← c35702] at e_572_19
  have hr := e_572_19
  linear_combination hr

theorem publicBatchWrapper86_f11103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 3) = a (.wire 52 67) * a (.virt 10514) := by
  have c35703 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35704 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35705 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_0
  simp only [← c35703, ← c35704, ← c35705] at e_573_0
  have hr := e_573_0
  linear_combination hr

theorem publicBatchWrapper86_f11104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 7) = a (.wire 52 67) * a (.virt 10515) := by
  have c35706 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35707 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35708 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_1
  simp only [← c35706, ← c35707, ← c35708] at e_573_1
  have hr := e_573_1
  linear_combination hr

theorem publicBatchWrapper86_f11105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 11) = a (.wire 52 67) * a (.virt 10516) := by
  have c35709 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35710 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35711 := (publicBatchWrapper86_copies1115 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_573_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_2
  simp only [← c35709, ← c35710, ← c35711] at e_573_2
  have hr := e_573_2
  linear_combination hr

theorem publicBatchWrapper86_f11106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 15) = a (.wire 52 67) * a (.virt 10517) := by
  have c35712 := (publicBatchWrapper86_copies1116 a h).1
  have c35713 := (publicBatchWrapper86_copies1116 a h).2.1
  have c35714 := (publicBatchWrapper86_copies1116 a h).2.2.1
  have e_573_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_3
  simp only [← c35712, ← c35713, ← c35714] at e_573_3
  have hr := e_573_3
  linear_combination hr

theorem publicBatchWrapper86_f11107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 19) = a (.wire 52 67) * a (.virt 10518) := by
  have c35715 := (publicBatchWrapper86_copies1116 a h).2.2.2.1
  have c35716 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.1
  have c35717 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.1
  have e_573_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_4
  simp only [← c35715, ← c35716, ← c35717] at e_573_4
  have hr := e_573_4
  linear_combination hr

theorem publicBatchWrapper86_f11108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 23) = a (.wire 52 67) * a (.virt 10519) := by
  have c35718 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.1
  have c35719 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.1
  have c35720 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.1
  have e_573_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_5
  simp only [← c35718, ← c35719, ← c35720] at e_573_5
  have hr := e_573_5
  linear_combination hr

theorem publicBatchWrapper86_f11109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 27) = a (.wire 52 67) * a (.virt 10520) := by
  have c35721 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.1
  have c35722 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35723 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_6
  simp only [← c35721, ← c35722, ← c35723] at e_573_6
  have hr := e_573_6
  linear_combination hr

theorem publicBatchWrapper86_f11110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 31) = a (.wire 52 67) * a (.virt 10521) := by
  have c35724 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35725 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35726 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_7
  simp only [← c35724, ← c35725, ← c35726] at e_573_7
  have hr := e_573_7
  linear_combination hr

theorem publicBatchWrapper86_f11111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 35) = a (.wire 52 67) * a (.virt 10522) := by
  have c35727 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35728 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35729 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_8
  simp only [← c35727, ← c35728, ← c35729] at e_573_8
  have hr := e_573_8
  linear_combination hr

theorem publicBatchWrapper86_f11112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 39) = a (.wire 52 67) * a (.virt 10523) := by
  have c35730 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35731 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35732 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_9
  simp only [← c35730, ← c35731, ← c35732] at e_573_9
  have hr := e_573_9
  linear_combination hr

theorem publicBatchWrapper86_f11113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 43) = a (.wire 52 67) * a (.virt 10524) := by
  have c35733 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35734 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35735 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_10
  simp only [← c35733, ← c35734, ← c35735] at e_573_10
  have hr := e_573_10
  linear_combination hr

theorem publicBatchWrapper86_f11114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 47) = a (.wire 52 67) * a (.virt 10525) := by
  have c35736 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35737 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35738 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_11
  simp only [← c35736, ← c35737, ← c35738] at e_573_11
  have hr := e_573_11
  linear_combination hr

theorem publicBatchWrapper86_f11115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 51) = a (.wire 52 67) * a (.virt 10526) := by
  have c35739 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35740 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35741 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_12
  simp only [← c35739, ← c35740, ← c35741] at e_573_12
  have hr := e_573_12
  linear_combination hr

theorem publicBatchWrapper86_f11116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 55) = a (.wire 52 67) * a (.virt 10527) := by
  have c35742 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35743 := (publicBatchWrapper86_copies1116 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35744 := (publicBatchWrapper86_copies1117 a h).1
  have e_573_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_13
  simp only [← c35742, ← c35743, ← c35744] at e_573_13
  have hr := e_573_13
  linear_combination hr

theorem publicBatchWrapper86_f11117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 59) = a (.wire 52 67) * a (.virt 10528) := by
  have c35745 := (publicBatchWrapper86_copies1117 a h).2.1
  have c35746 := (publicBatchWrapper86_copies1117 a h).2.2.1
  have c35747 := (publicBatchWrapper86_copies1117 a h).2.2.2.1
  have e_573_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_14
  simp only [← c35745, ← c35746, ← c35747] at e_573_14
  have hr := e_573_14
  linear_combination hr

theorem publicBatchWrapper86_f11118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 63) = a (.wire 52 67) * a (.virt 10529) := by
  have c35748 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.1
  have c35749 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.1
  have c35750 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.1
  have e_573_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_15
  simp only [← c35748, ← c35749, ← c35750] at e_573_15
  have hr := e_573_15
  linear_combination hr

theorem publicBatchWrapper86_f11119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 67) = a (.wire 52 67) * a (.virt 10530) := by
  have c35751 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.1
  have c35752 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.1
  have c35753 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.1
  have e_573_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_16
  simp only [← c35751, ← c35752, ← c35753] at e_573_16
  have hr := e_573_16
  linear_combination hr

theorem publicBatchWrapper86_f11120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 71) = a (.wire 52 67) * a (.virt 10531) := by
  have c35754 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35755 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35756 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_17
  simp only [← c35754, ← c35755, ← c35756] at e_573_17
  have hr := e_573_17
  linear_combination hr

theorem publicBatchWrapper86_f11121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 75) = a (.wire 52 67) * a (.virt 10532) := by
  have c35757 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35758 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35759 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_18
  simp only [← c35757, ← c35758, ← c35759] at e_573_18
  have hr := e_573_18
  linear_combination hr

theorem publicBatchWrapper86_f11122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 573 79) = a (.wire 52 67) * a (.virt 10533) := by
  have c35760 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35761 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35762 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_573_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row573 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_573_19
  simp only [← c35760, ← c35761, ← c35762] at e_573_19
  have hr := e_573_19
  linear_combination hr

theorem publicBatchWrapper86_f11123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 3) = a (.wire 52 67) * a (.virt 10534) := by
  have c35763 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35764 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35765 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_0
  simp only [← c35763, ← c35764, ← c35765] at e_574_0
  have hr := e_574_0
  linear_combination hr

theorem publicBatchWrapper86_f11124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 7) = a (.wire 52 67) * a (.virt 10535) := by
  have c35766 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35767 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35768 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_1
  simp only [← c35766, ← c35767, ← c35768] at e_574_1
  have hr := e_574_1
  linear_combination hr

theorem publicBatchWrapper86_f11125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 11) = a (.wire 52 67) * a (.virt 10536) := by
  have c35769 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35770 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35771 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_2
  simp only [← c35769, ← c35770, ← c35771] at e_574_2
  have hr := e_574_2
  linear_combination hr

theorem publicBatchWrapper86_f11126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 15) = a (.wire 52 67) * a (.virt 10537) := by
  have c35772 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35773 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35774 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_3
  simp only [← c35772, ← c35773, ← c35774] at e_574_3
  have hr := e_574_3
  linear_combination hr

theorem publicBatchWrapper86_f11127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 19) = a (.wire 52 67) * a (.virt 10538) := by
  have c35775 := (publicBatchWrapper86_copies1117 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35776 := (publicBatchWrapper86_copies1118 a h).1
  have c35777 := (publicBatchWrapper86_copies1118 a h).2.1
  have e_574_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_4
  simp only [← c35775, ← c35776, ← c35777] at e_574_4
  have hr := e_574_4
  linear_combination hr

theorem publicBatchWrapper86_f11128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 23) = a (.wire 52 67) * a (.virt 10539) := by
  have c35778 := (publicBatchWrapper86_copies1118 a h).2.2.1
  have c35779 := (publicBatchWrapper86_copies1118 a h).2.2.2.1
  have c35780 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.1
  have e_574_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_5
  simp only [← c35778, ← c35779, ← c35780] at e_574_5
  have hr := e_574_5
  linear_combination hr

theorem publicBatchWrapper86_f11129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 27) = a (.wire 52 67) * a (.virt 10540) := by
  have c35781 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.1
  have c35782 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.1
  have c35783 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.1
  have e_574_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_6
  simp only [← c35781, ← c35782, ← c35783] at e_574_6
  have hr := e_574_6
  linear_combination hr

theorem publicBatchWrapper86_f11130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 31) = a (.wire 52 67) * a (.virt 10541) := by
  have c35784 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.1
  have c35785 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.1
  have c35786 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_574_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_7
  simp only [← c35784, ← c35785, ← c35786] at e_574_7
  have hr := e_574_7
  linear_combination hr

theorem publicBatchWrapper86_f11131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 35) = a (.wire 52 67) * a (.virt 10542) := by
  have c35787 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35788 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35789 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_8
  simp only [← c35787, ← c35788, ← c35789] at e_574_8
  have hr := e_574_8
  linear_combination hr

theorem publicBatchWrapper86_f11132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 39) = a (.wire 52 67) * a (.virt 10543) := by
  have c35790 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35791 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35792 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_9
  simp only [← c35790, ← c35791, ← c35792] at e_574_9
  have hr := e_574_9
  linear_combination hr

theorem publicBatchWrapper86_f11133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 43) = a (.wire 52 67) * a (.virt 10544) := by
  have c35793 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35794 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35795 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_10
  simp only [← c35793, ← c35794, ← c35795] at e_574_10
  have hr := e_574_10
  linear_combination hr

theorem publicBatchWrapper86_f11134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 47) = a (.wire 52 67) * a (.virt 10545) := by
  have c35796 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35797 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35798 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_11
  simp only [← c35796, ← c35797, ← c35798] at e_574_11
  have hr := e_574_11
  linear_combination hr

theorem publicBatchWrapper86_f11135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 51) = a (.wire 52 67) * a (.virt 10546) := by
  have c35799 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35800 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35801 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_12
  simp only [← c35799, ← c35800, ← c35801] at e_574_12
  have hr := e_574_12
  linear_combination hr

theorem publicBatchWrapper86_f11136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 55) = a (.wire 52 67) * a (.virt 10547) := by
  have c35802 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35803 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35804 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_13
  simp only [← c35802, ← c35803, ← c35804] at e_574_13
  have hr := e_574_13
  linear_combination hr

theorem publicBatchWrapper86_f11137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 59) = a (.wire 52 67) * a (.virt 10548) := by
  have c35805 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35806 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35807 := (publicBatchWrapper86_copies1118 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_574_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_14
  simp only [← c35805, ← c35806, ← c35807] at e_574_14
  have hr := e_574_14
  linear_combination hr

theorem publicBatchWrapper86_f11138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 63) = a (.wire 52 67) * a (.virt 10549) := by
  have c35808 := (publicBatchWrapper86_copies1119 a h).1
  have c35809 := (publicBatchWrapper86_copies1119 a h).2.1
  have c35810 := (publicBatchWrapper86_copies1119 a h).2.2.1
  have e_574_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_15
  simp only [← c35808, ← c35809, ← c35810] at e_574_15
  have hr := e_574_15
  linear_combination hr

theorem publicBatchWrapper86_f11139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 67) = a (.wire 52 67) * a (.virt 10550) := by
  have c35811 := (publicBatchWrapper86_copies1119 a h).2.2.2.1
  have c35812 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.1
  have c35813 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.1
  have e_574_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_16
  simp only [← c35811, ← c35812, ← c35813] at e_574_16
  have hr := e_574_16
  linear_combination hr

theorem publicBatchWrapper86_f11140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 71) = a (.wire 52 67) * a (.virt 10551) := by
  have c35814 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.1
  have c35815 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.1
  have c35816 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.1
  have e_574_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_17
  simp only [← c35814, ← c35815, ← c35816] at e_574_17
  have hr := e_574_17
  linear_combination hr

theorem publicBatchWrapper86_f11141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 75) = a (.wire 52 67) * a (.virt 10552) := by
  have c35817 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.1
  have c35818 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35819 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_18
  simp only [← c35817, ← c35818, ← c35819] at e_574_18
  have hr := e_574_18
  linear_combination hr

theorem publicBatchWrapper86_f11142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 574 79) = a (.wire 52 67) * a (.virt 10553) := by
  have c35820 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35821 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35822 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_574_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row574 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_574_19
  simp only [← c35820, ← c35821, ← c35822] at e_574_19
  have hr := e_574_19
  linear_combination hr

theorem publicBatchWrapper86_f11143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 3) = a (.wire 52 67) * a (.virt 10554) := by
  have c35823 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35824 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35825 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_0
  simp only [← c35823, ← c35824, ← c35825] at e_575_0
  have hr := e_575_0
  linear_combination hr

theorem publicBatchWrapper86_f11144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 7) = a (.wire 52 67) * a (.virt 10555) := by
  have c35826 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35827 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35828 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_1
  simp only [← c35826, ← c35827, ← c35828] at e_575_1
  have hr := e_575_1
  linear_combination hr

theorem publicBatchWrapper86_f11145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 11) = a (.wire 52 67) * a (.virt 10556) := by
  have c35829 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35830 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35831 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_2
  simp only [← c35829, ← c35830, ← c35831] at e_575_2
  have hr := e_575_2
  linear_combination hr

theorem publicBatchWrapper86_f11146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 15) = a (.wire 52 67) * a (.virt 10557) := by
  have c35832 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35833 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35834 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_3
  simp only [← c35832, ← c35833, ← c35834] at e_575_3
  have hr := e_575_3
  linear_combination hr

theorem publicBatchWrapper86_f11147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 19) = a (.wire 52 67) * a (.virt 10558) := by
  have c35835 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35836 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35837 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_4
  simp only [← c35835, ← c35836, ← c35837] at e_575_4
  have hr := e_575_4
  linear_combination hr

theorem publicBatchWrapper86_f11148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 23) = a (.wire 52 67) * a (.virt 10559) := by
  have c35838 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35839 := (publicBatchWrapper86_copies1119 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35840 := (publicBatchWrapper86_copies1120 a h).1
  have e_575_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_5
  simp only [← c35838, ← c35839, ← c35840] at e_575_5
  have hr := e_575_5
  linear_combination hr

theorem publicBatchWrapper86_f11149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 27) = a (.wire 52 67) * a (.virt 10560) := by
  have c35841 := (publicBatchWrapper86_copies1120 a h).2.1
  have c35842 := (publicBatchWrapper86_copies1120 a h).2.2.1
  have c35843 := (publicBatchWrapper86_copies1120 a h).2.2.2.1
  have e_575_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_6
  simp only [← c35841, ← c35842, ← c35843] at e_575_6
  have hr := e_575_6
  linear_combination hr

theorem publicBatchWrapper86_f11150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 31) = a (.wire 52 67) * a (.virt 10561) := by
  have c35844 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.1
  have c35845 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.1
  have c35846 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.1
  have e_575_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_7
  simp only [← c35844, ← c35845, ← c35846] at e_575_7
  have hr := e_575_7
  linear_combination hr

theorem publicBatchWrapper86_f11151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 35) = a (.wire 52 67) * a (.virt 10562) := by
  have c35847 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.1
  have c35848 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.1
  have c35849 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.1
  have e_575_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_8
  simp only [← c35847, ← c35848, ← c35849] at e_575_8
  have hr := e_575_8
  linear_combination hr

theorem publicBatchWrapper86_f11152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 39) = a (.wire 52 67) * a (.virt 10563) := by
  have c35850 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35851 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35852 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_9
  simp only [← c35850, ← c35851, ← c35852] at e_575_9
  have hr := e_575_9
  linear_combination hr

theorem publicBatchWrapper86_f11153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 43) = a (.wire 52 67) * a (.virt 10564) := by
  have c35853 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35854 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35855 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_10
  simp only [← c35853, ← c35854, ← c35855] at e_575_10
  have hr := e_575_10
  linear_combination hr

theorem publicBatchWrapper86_f11154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 47) = a (.wire 52 67) * a (.virt 10565) := by
  have c35856 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35857 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35858 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_11
  simp only [← c35856, ← c35857, ← c35858] at e_575_11
  have hr := e_575_11
  linear_combination hr

theorem publicBatchWrapper86_f11155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 51) = a (.wire 52 67) * a (.virt 10566) := by
  have c35859 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35860 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35861 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_12
  simp only [← c35859, ← c35860, ← c35861] at e_575_12
  have hr := e_575_12
  linear_combination hr

theorem publicBatchWrapper86_f11156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 55) = a (.wire 52 67) * a (.virt 10567) := by
  have c35862 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35863 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35864 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_13
  simp only [← c35862, ← c35863, ← c35864] at e_575_13
  have hr := e_575_13
  linear_combination hr

theorem publicBatchWrapper86_f11157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 59) = a (.wire 52 67) * a (.virt 10568) := by
  have c35865 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35866 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35867 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_14
  simp only [← c35865, ← c35866, ← c35867] at e_575_14
  have hr := e_575_14
  linear_combination hr

theorem publicBatchWrapper86_f11158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 63) = a (.wire 52 67) * a (.virt 10569) := by
  have c35868 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35869 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35870 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_575_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_15
  simp only [← c35868, ← c35869, ← c35870] at e_575_15
  have hr := e_575_15
  linear_combination hr

theorem publicBatchWrapper86_f11159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 67) = a (.wire 55 23) * a (.virt 10610) := by
  have c35871 := (publicBatchWrapper86_copies1120 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35872 := (publicBatchWrapper86_copies1121 a h).1
  have c35873 := (publicBatchWrapper86_copies1121 a h).2.1
  have e_575_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_16
  simp only [← c35871, ← c35872, ← c35873] at e_575_16
  have hr := e_575_16
  linear_combination hr

theorem publicBatchWrapper86_f11160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 71) = a (.wire 55 23) * a (.virt 10611) := by
  have c35874 := (publicBatchWrapper86_copies1121 a h).2.2.1
  have c35875 := (publicBatchWrapper86_copies1121 a h).2.2.2.1
  have c35876 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.1
  have e_575_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_17
  simp only [← c35874, ← c35875, ← c35876] at e_575_17
  have hr := e_575_17
  linear_combination hr

theorem publicBatchWrapper86_f11161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 75) = a (.wire 55 23) * a (.virt 10612) := by
  have c35877 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.1
  have c35878 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.1
  have c35879 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.1
  have e_575_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_18
  simp only [← c35877, ← c35878, ← c35879] at e_575_18
  have hr := e_575_18
  linear_combination hr

theorem publicBatchWrapper86_f11162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 575 79) = a (.wire 55 23) * a (.virt 10613) := by
  have c35880 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.1
  have c35881 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.1
  have c35882 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_575_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row575 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_575_19
  simp only [← c35880, ← c35881, ← c35882] at e_575_19
  have hr := e_575_19
  linear_combination hr

theorem publicBatchWrapper86_f11163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 3) = a (.wire 55 23) * a (.virt 10614) := by
  have c35883 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35884 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35885 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_0
  simp only [← c35883, ← c35884, ← c35885] at e_576_0
  have hr := e_576_0
  linear_combination hr

theorem publicBatchWrapper86_f11164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 7) = a (.wire 55 23) * a (.virt 10615) := by
  have c35886 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35887 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35888 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_1
  simp only [← c35886, ← c35887, ← c35888] at e_576_1
  have hr := e_576_1
  linear_combination hr

theorem publicBatchWrapper86_f11165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 11) = a (.wire 55 23) * a (.virt 10616) := by
  have c35889 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35890 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35891 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_2
  simp only [← c35889, ← c35890, ← c35891] at e_576_2
  have hr := e_576_2
  linear_combination hr

theorem publicBatchWrapper86_f11166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 15) = a (.wire 55 23) * a (.virt 10617) := by
  have c35892 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35893 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35894 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_3
  simp only [← c35892, ← c35893, ← c35894] at e_576_3
  have hr := e_576_3
  linear_combination hr

theorem publicBatchWrapper86_f11167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 19) = a (.wire 55 23) * a (.virt 10618) := by
  have c35895 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35896 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35897 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_4
  simp only [← c35895, ← c35896, ← c35897] at e_576_4
  have hr := e_576_4
  linear_combination hr

theorem publicBatchWrapper86_f11168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 23) = a (.wire 55 23) * a (.virt 10619) := by
  have c35898 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35899 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35900 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_5
  simp only [← c35898, ← c35899, ← c35900] at e_576_5
  have hr := e_576_5
  linear_combination hr

theorem publicBatchWrapper86_f11169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 27) = a (.wire 55 23) * a (.virt 10620) := by
  have c35901 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35902 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35903 := (publicBatchWrapper86_copies1121 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_576_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_6
  simp only [← c35901, ← c35902, ← c35903] at e_576_6
  have hr := e_576_6
  linear_combination hr

theorem publicBatchWrapper86_f11170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 31) = a (.wire 55 23) * a (.virt 10621) := by
  have c35904 := (publicBatchWrapper86_copies1122 a h).1
  have c35905 := (publicBatchWrapper86_copies1122 a h).2.1
  have c35906 := (publicBatchWrapper86_copies1122 a h).2.2.1
  have e_576_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_7
  simp only [← c35904, ← c35905, ← c35906] at e_576_7
  have hr := e_576_7
  linear_combination hr

theorem publicBatchWrapper86_f11171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 35) = a (.wire 55 23) * a (.virt 10622) := by
  have c35907 := (publicBatchWrapper86_copies1122 a h).2.2.2.1
  have c35908 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.1
  have c35909 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.1
  have e_576_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_8
  simp only [← c35907, ← c35908, ← c35909] at e_576_8
  have hr := e_576_8
  linear_combination hr

theorem publicBatchWrapper86_f11172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 39) = a (.wire 55 23) * a (.virt 10623) := by
  have c35910 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.1
  have c35911 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.1
  have c35912 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.1
  have e_576_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_9
  simp only [← c35910, ← c35911, ← c35912] at e_576_9
  have hr := e_576_9
  linear_combination hr

theorem publicBatchWrapper86_f11173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 43) = a (.wire 55 23) * a (.virt 10624) := by
  have c35913 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.1
  have c35914 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35915 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_10
  simp only [← c35913, ← c35914, ← c35915] at e_576_10
  have hr := e_576_10
  linear_combination hr

theorem publicBatchWrapper86_f11174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 47) = a (.wire 55 23) * a (.virt 10625) := by
  have c35916 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35917 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35918 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_11
  simp only [← c35916, ← c35917, ← c35918] at e_576_11
  have hr := e_576_11
  linear_combination hr

theorem publicBatchWrapper86_f11175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 51) = a (.wire 55 23) * a (.virt 10626) := by
  have c35919 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35920 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35921 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_12
  simp only [← c35919, ← c35920, ← c35921] at e_576_12
  have hr := e_576_12
  linear_combination hr

theorem publicBatchWrapper86_f11176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 55) = a (.wire 55 23) * a (.virt 10627) := by
  have c35922 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35923 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35924 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_13
  simp only [← c35922, ← c35923, ← c35924] at e_576_13
  have hr := e_576_13
  linear_combination hr

theorem publicBatchWrapper86_f11177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 59) = a (.wire 55 23) * a (.virt 10628) := by
  have c35925 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35926 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35927 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_14
  simp only [← c35925, ← c35926, ← c35927] at e_576_14
  have hr := e_576_14
  linear_combination hr

theorem publicBatchWrapper86_f11178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 63) = a (.wire 55 23) * a (.virt 10629) := by
  have c35928 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35929 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35930 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_15
  simp only [← c35928, ← c35929, ← c35930] at e_576_15
  have hr := e_576_15
  linear_combination hr

theorem publicBatchWrapper86_f11179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 67) = a (.wire 55 23) * a (.virt 10630) := by
  have c35931 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35932 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35933 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_576_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_16
  simp only [← c35931, ← c35932, ← c35933] at e_576_16
  have hr := e_576_16
  linear_combination hr

theorem publicBatchWrapper86_f11180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 71) = a (.wire 55 23) * a (.virt 10631) := by
  have c35934 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35935 := (publicBatchWrapper86_copies1122 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35936 := (publicBatchWrapper86_copies1123 a h).1
  have e_576_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_17
  simp only [← c35934, ← c35935, ← c35936] at e_576_17
  have hr := e_576_17
  linear_combination hr

theorem publicBatchWrapper86_f11181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 75) = a (.wire 55 23) * a (.virt 10632) := by
  have c35937 := (publicBatchWrapper86_copies1123 a h).2.1
  have c35938 := (publicBatchWrapper86_copies1123 a h).2.2.1
  have c35939 := (publicBatchWrapper86_copies1123 a h).2.2.2.1
  have e_576_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_18
  simp only [← c35937, ← c35938, ← c35939] at e_576_18
  have hr := e_576_18
  linear_combination hr

theorem publicBatchWrapper86_f11182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 576 79) = a (.wire 55 23) * a (.virt 10633) := by
  have c35940 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.1
  have c35941 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.1
  have c35942 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.1
  have e_576_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row576 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_576_19
  simp only [← c35940, ← c35941, ← c35942] at e_576_19
  have hr := e_576_19
  linear_combination hr

theorem publicBatchWrapper86_f11183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 3) = a (.wire 55 23) * a (.virt 10634) := by
  have c35943 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.1
  have c35944 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.1
  have c35945 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.1
  have e_577_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_0
  simp only [← c35943, ← c35944, ← c35945] at e_577_0
  have hr := e_577_0
  linear_combination hr

theorem publicBatchWrapper86_f11184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 7) = a (.wire 55 23) * a (.virt 10635) := by
  have c35946 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.1
  have c35947 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35948 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_1
  simp only [← c35946, ← c35947, ← c35948] at e_577_1
  have hr := e_577_1
  linear_combination hr

theorem publicBatchWrapper86_f11185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 11) = a (.wire 55 23) * a (.virt 10636) := by
  have c35949 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35950 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35951 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_2
  simp only [← c35949, ← c35950, ← c35951] at e_577_2
  have hr := e_577_2
  linear_combination hr

theorem publicBatchWrapper86_f11186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 15) = a (.wire 55 23) * a (.virt 10637) := by
  have c35952 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35953 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35954 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_3
  simp only [← c35952, ← c35953, ← c35954] at e_577_3
  have hr := e_577_3
  linear_combination hr

theorem publicBatchWrapper86_f11187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 19) = a (.wire 55 23) * a (.virt 10638) := by
  have c35955 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35956 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35957 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_4
  simp only [← c35955, ← c35956, ← c35957] at e_577_4
  have hr := e_577_4
  linear_combination hr

theorem publicBatchWrapper86_f11188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 23) = a (.wire 55 23) * a (.virt 10639) := by
  have c35958 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35959 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35960 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_5
  simp only [← c35958, ← c35959, ← c35960] at e_577_5
  have hr := e_577_5
  linear_combination hr

theorem publicBatchWrapper86_f11189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 27) = a (.wire 55 23) * a (.virt 10640) := by
  have c35961 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35962 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35963 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_6
  simp only [← c35961, ← c35962, ← c35963] at e_577_6
  have hr := e_577_6
  linear_combination hr

theorem publicBatchWrapper86_f11190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 31) = a (.wire 55 23) * a (.virt 10641) := by
  have c35964 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35965 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35966 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_7
  simp only [← c35964, ← c35965, ← c35966] at e_577_7
  have hr := e_577_7
  linear_combination hr

theorem publicBatchWrapper86_f11191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 35) = a (.wire 55 23) * a (.virt 10642) := by
  have c35967 := (publicBatchWrapper86_copies1123 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c35968 := (publicBatchWrapper86_copies1124 a h).1
  have c35969 := (publicBatchWrapper86_copies1124 a h).2.1
  have e_577_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_8
  simp only [← c35967, ← c35968, ← c35969] at e_577_8
  have hr := e_577_8
  linear_combination hr

theorem publicBatchWrapper86_f11192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 39) = a (.wire 55 23) * a (.virt 10643) := by
  have c35970 := (publicBatchWrapper86_copies1124 a h).2.2.1
  have c35971 := (publicBatchWrapper86_copies1124 a h).2.2.2.1
  have c35972 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.1
  have e_577_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_9
  simp only [← c35970, ← c35971, ← c35972] at e_577_9
  have hr := e_577_9
  linear_combination hr

theorem publicBatchWrapper86_f11193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 43) = a (.wire 55 23) * a (.virt 10644) := by
  have c35973 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.1
  have c35974 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.1
  have c35975 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.1
  have e_577_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_10
  simp only [← c35973, ← c35974, ← c35975] at e_577_10
  have hr := e_577_10
  linear_combination hr

theorem publicBatchWrapper86_f11194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 47) = a (.wire 55 23) * a (.virt 10645) := by
  have c35976 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.1
  have c35977 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.1
  have c35978 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_577_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_11
  simp only [← c35976, ← c35977, ← c35978] at e_577_11
  have hr := e_577_11
  linear_combination hr

theorem publicBatchWrapper86_f11195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 51) = a (.wire 55 23) * a (.virt 10646) := by
  have c35979 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c35980 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35981 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_12
  simp only [← c35979, ← c35980, ← c35981] at e_577_12
  have hr := e_577_12
  linear_combination hr

theorem publicBatchWrapper86_f11196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 55) = a (.wire 55 23) * a (.virt 10647) := by
  have c35982 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35983 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35984 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_13
  simp only [← c35982, ← c35983, ← c35984] at e_577_13
  have hr := e_577_13
  linear_combination hr

theorem publicBatchWrapper86_f11197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 59) = a (.wire 55 23) * a (.virt 10648) := by
  have c35985 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35986 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35987 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_14
  simp only [← c35985, ← c35986, ← c35987] at e_577_14
  have hr := e_577_14
  linear_combination hr

theorem publicBatchWrapper86_f11198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 63) = a (.wire 55 23) * a (.virt 10649) := by
  have c35988 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35989 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35990 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_15
  simp only [← c35988, ← c35989, ← c35990] at e_577_15
  have hr := e_577_15
  linear_combination hr

theorem publicBatchWrapper86_f11199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 67) = a (.wire 55 23) * a (.virt 10650) := by
  have c35991 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35992 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35993 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_16
  simp only [← c35991, ← c35992, ← c35993] at e_577_16
  have hr := e_577_16
  linear_combination hr

theorem publicBatchWrapper86_f11200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 71) = a (.wire 55 23) * a (.virt 10651) := by
  have c35994 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35995 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35996 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_577_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_17
  simp only [← c35994, ← c35995, ← c35996] at e_577_17
  have hr := e_577_17
  linear_combination hr

theorem publicBatchWrapper86_f11201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 75) = a (.wire 55 23) * a (.virt 10652) := by
  have c35997 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35998 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c35999 := (publicBatchWrapper86_copies1124 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_577_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_18
  simp only [← c35997, ← c35998, ← c35999] at e_577_18
  have hr := e_577_18
  linear_combination hr

theorem publicBatchWrapper86_f11202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 577 79) = a (.wire 55 23) * a (.virt 10653) := by
  have c36000 := (publicBatchWrapper86_copies1125 a h).1
  have c36001 := (publicBatchWrapper86_copies1125 a h).2.1
  have c36002 := (publicBatchWrapper86_copies1125 a h).2.2.1
  have e_577_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row577 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_577_19
  simp only [← c36000, ← c36001, ← c36002] at e_577_19
  have hr := e_577_19
  linear_combination hr

theorem publicBatchWrapper86_f11203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 3) = a (.wire 55 23) * a (.virt 10654) := by
  have c36003 := (publicBatchWrapper86_copies1125 a h).2.2.2.1
  have c36004 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.1
  have c36005 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.1
  have e_578_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_0
  simp only [← c36003, ← c36004, ← c36005] at e_578_0
  have hr := e_578_0
  linear_combination hr

theorem publicBatchWrapper86_f11204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 7) = a (.wire 55 23) * a (.virt 10655) := by
  have c36006 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.1
  have c36007 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.1
  have c36008 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.1
  have e_578_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_1
  simp only [← c36006, ← c36007, ← c36008] at e_578_1
  have hr := e_578_1
  linear_combination hr

theorem publicBatchWrapper86_f11205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 11) = a (.wire 55 23) * a (.virt 10656) := by
  have c36009 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.1
  have c36010 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36011 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_2
  simp only [← c36009, ← c36010, ← c36011] at e_578_2
  have hr := e_578_2
  linear_combination hr

theorem publicBatchWrapper86_f11206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 15) = a (.wire 55 23) * a (.virt 10657) := by
  have c36012 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36013 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36014 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_3
  simp only [← c36012, ← c36013, ← c36014] at e_578_3
  have hr := e_578_3
  linear_combination hr

theorem publicBatchWrapper86_f11207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 19) = a (.wire 55 23) * a (.virt 10658) := by
  have c36015 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36016 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36017 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_4
  simp only [← c36015, ← c36016, ← c36017] at e_578_4
  have hr := e_578_4
  linear_combination hr

theorem publicBatchWrapper86_f11208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 23) = a (.wire 55 23) * a (.virt 10659) := by
  have c36018 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36019 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36020 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_5
  simp only [← c36018, ← c36019, ← c36020] at e_578_5
  have hr := e_578_5
  linear_combination hr

theorem publicBatchWrapper86_f11209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 27) = a (.wire 55 23) * a (.virt 10660) := by
  have c36021 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36022 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36023 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_6
  simp only [← c36021, ← c36022, ← c36023] at e_578_6
  have hr := e_578_6
  linear_combination hr

theorem publicBatchWrapper86_f11210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 31) = a (.wire 55 23) * a (.virt 10661) := by
  have c36024 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36025 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36026 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_7
  simp only [← c36024, ← c36025, ← c36026] at e_578_7
  have hr := e_578_7
  linear_combination hr

theorem publicBatchWrapper86_f11211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 35) = a (.wire 55 23) * a (.virt 10662) := by
  have c36027 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36028 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36029 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_8
  simp only [← c36027, ← c36028, ← c36029] at e_578_8
  have hr := e_578_8
  linear_combination hr

theorem publicBatchWrapper86_f11212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 39) = a (.wire 55 23) * a (.virt 10663) := by
  have c36030 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36031 := (publicBatchWrapper86_copies1125 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36032 := (publicBatchWrapper86_copies1126 a h).1
  have e_578_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_9
  simp only [← c36030, ← c36031, ← c36032] at e_578_9
  have hr := e_578_9
  linear_combination hr

theorem publicBatchWrapper86_f11213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 43) = a (.wire 55 23) * a (.virt 10664) := by
  have c36033 := (publicBatchWrapper86_copies1126 a h).2.1
  have c36034 := (publicBatchWrapper86_copies1126 a h).2.2.1
  have c36035 := (publicBatchWrapper86_copies1126 a h).2.2.2.1
  have e_578_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_10
  simp only [← c36033, ← c36034, ← c36035] at e_578_10
  have hr := e_578_10
  linear_combination hr

theorem publicBatchWrapper86_f11214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 47) = a (.wire 55 23) * a (.virt 10665) := by
  have c36036 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.1
  have c36037 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.1
  have c36038 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.1
  have e_578_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_11
  simp only [← c36036, ← c36037, ← c36038] at e_578_11
  have hr := e_578_11
  linear_combination hr

theorem publicBatchWrapper86_f11215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 51) = a (.wire 55 23) * a (.virt 10666) := by
  have c36039 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.1
  have c36040 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.1
  have c36041 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.1
  have e_578_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_12
  simp only [← c36039, ← c36040, ← c36041] at e_578_12
  have hr := e_578_12
  linear_combination hr

theorem publicBatchWrapper86_f11216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 55) = a (.wire 55 23) * a (.virt 10667) := by
  have c36042 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36043 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36044 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_13
  simp only [← c36042, ← c36043, ← c36044] at e_578_13
  have hr := e_578_13
  linear_combination hr

theorem publicBatchWrapper86_f11217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 59) = a (.wire 55 23) * a (.virt 10668) := by
  have c36045 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36046 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36047 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_14
  simp only [← c36045, ← c36046, ← c36047] at e_578_14
  have hr := e_578_14
  linear_combination hr

theorem publicBatchWrapper86_f11218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 63) = a (.wire 55 23) * a (.virt 10669) := by
  have c36048 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36049 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36050 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_15
  simp only [← c36048, ← c36049, ← c36050] at e_578_15
  have hr := e_578_15
  linear_combination hr

theorem publicBatchWrapper86_f11219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 67) = a (.wire 55 23) * a (.virt 10670) := by
  have c36051 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36052 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36053 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_16
  simp only [← c36051, ← c36052, ← c36053] at e_578_16
  have hr := e_578_16
  linear_combination hr

theorem publicBatchWrapper86_f11220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 71) = a (.wire 55 23) * a (.virt 10671) := by
  have c36054 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36055 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36056 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_17
  simp only [← c36054, ← c36055, ← c36056] at e_578_17
  have hr := e_578_17
  linear_combination hr

theorem publicBatchWrapper86_f11221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 75) = a (.wire 55 23) * a (.virt 10672) := by
  have c36057 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36058 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36059 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_18
  simp only [← c36057, ← c36058, ← c36059] at e_578_18
  have hr := e_578_18
  linear_combination hr

theorem publicBatchWrapper86_f11222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 578 79) = a (.wire 55 23) * a (.virt 10673) := by
  have c36060 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36061 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36062 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_578_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row578 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_578_19
  simp only [← c36060, ← c36061, ← c36062] at e_578_19
  have hr := e_578_19
  linear_combination hr

theorem publicBatchWrapper86_f11223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 3) = a (.wire 55 23) * a (.virt 10674) := by
  have c36063 := (publicBatchWrapper86_copies1126 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36064 := (publicBatchWrapper86_copies1127 a h).1
  have c36065 := (publicBatchWrapper86_copies1127 a h).2.1
  have e_579_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_0
  simp only [← c36063, ← c36064, ← c36065] at e_579_0
  have hr := e_579_0
  linear_combination hr

theorem publicBatchWrapper86_f11224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 7) = a (.wire 55 23) * a (.virt 10675) := by
  have c36066 := (publicBatchWrapper86_copies1127 a h).2.2.1
  have c36067 := (publicBatchWrapper86_copies1127 a h).2.2.2.1
  have c36068 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.1
  have e_579_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_1
  simp only [← c36066, ← c36067, ← c36068] at e_579_1
  have hr := e_579_1
  linear_combination hr

theorem publicBatchWrapper86_f11225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 11) = a (.wire 55 23) * a (.virt 10676) := by
  have c36069 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.1
  have c36070 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.1
  have c36071 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.1
  have e_579_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_2
  simp only [← c36069, ← c36070, ← c36071] at e_579_2
  have hr := e_579_2
  linear_combination hr

theorem publicBatchWrapper86_f11226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 15) = a (.wire 55 23) * a (.virt 10677) := by
  have c36072 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.1
  have c36073 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.1
  have c36074 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_579_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_3
  simp only [← c36072, ← c36073, ← c36074] at e_579_3
  have hr := e_579_3
  linear_combination hr

theorem publicBatchWrapper86_f11227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 19) = a (.wire 55 23) * a (.virt 10678) := by
  have c36075 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36076 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36077 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_4
  simp only [← c36075, ← c36076, ← c36077] at e_579_4
  have hr := e_579_4
  linear_combination hr

theorem publicBatchWrapper86_f11228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 23) = a (.wire 55 23) * a (.virt 10679) := by
  have c36078 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36079 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36080 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_5
  simp only [← c36078, ← c36079, ← c36080] at e_579_5
  have hr := e_579_5
  linear_combination hr

theorem publicBatchWrapper86_f11229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 27) = a (.wire 55 23) * a (.virt 10680) := by
  have c36081 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36082 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36083 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_6
  simp only [← c36081, ← c36082, ← c36083] at e_579_6
  have hr := e_579_6
  linear_combination hr

theorem publicBatchWrapper86_f11230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 31) = a (.wire 55 23) * a (.virt 10681) := by
  have c36084 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36085 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36086 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_7
  simp only [← c36084, ← c36085, ← c36086] at e_579_7
  have hr := e_579_7
  linear_combination hr

theorem publicBatchWrapper86_f11231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 35) = a (.wire 55 23) * a (.virt 10682) := by
  have c36087 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36088 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36089 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_8
  simp only [← c36087, ← c36088, ← c36089] at e_579_8
  have hr := e_579_8
  linear_combination hr

theorem publicBatchWrapper86_f11232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 39) = a (.wire 55 23) * a (.virt 10683) := by
  have c36090 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36091 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36092 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_9
  simp only [← c36090, ← c36091, ← c36092] at e_579_9
  have hr := e_579_9
  linear_combination hr

theorem publicBatchWrapper86_f11233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 43) = a (.wire 55 23) * a (.virt 10684) := by
  have c36093 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36094 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36095 := (publicBatchWrapper86_copies1127 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_579_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_10
  simp only [← c36093, ← c36094, ← c36095] at e_579_10
  have hr := e_579_10
  linear_combination hr

theorem publicBatchWrapper86_f11234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 47) = a (.wire 55 23) * a (.virt 10685) := by
  have c36096 := (publicBatchWrapper86_copies1128 a h).1
  have c36097 := (publicBatchWrapper86_copies1128 a h).2.1
  have c36098 := (publicBatchWrapper86_copies1128 a h).2.2.1
  have e_579_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_11
  simp only [← c36096, ← c36097, ← c36098] at e_579_11
  have hr := e_579_11
  linear_combination hr

theorem publicBatchWrapper86_f11235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 51) = a (.wire 55 23) * a (.virt 10686) := by
  have c36099 := (publicBatchWrapper86_copies1128 a h).2.2.2.1
  have c36100 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.1
  have c36101 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.1
  have e_579_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_12
  simp only [← c36099, ← c36100, ← c36101] at e_579_12
  have hr := e_579_12
  linear_combination hr

theorem publicBatchWrapper86_f11236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 55) = a (.wire 55 23) * a (.virt 10687) := by
  have c36102 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.1
  have c36103 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.1
  have c36104 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.1
  have e_579_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_13
  simp only [← c36102, ← c36103, ← c36104] at e_579_13
  have hr := e_579_13
  linear_combination hr

theorem publicBatchWrapper86_f11237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 59) = a (.wire 55 23) * a (.virt 10688) := by
  have c36105 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.1
  have c36106 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36107 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_14
  simp only [← c36105, ← c36106, ← c36107] at e_579_14
  have hr := e_579_14
  linear_combination hr

theorem publicBatchWrapper86_f11238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 63) = a (.wire 55 23) * a (.virt 10689) := by
  have c36108 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36109 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36110 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_15
  simp only [← c36108, ← c36109, ← c36110] at e_579_15
  have hr := e_579_15
  linear_combination hr

theorem publicBatchWrapper86_f11239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 67) = a (.wire 55 23) * a (.virt 10690) := by
  have c36111 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36112 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36113 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_16
  simp only [← c36111, ← c36112, ← c36113] at e_579_16
  have hr := e_579_16
  linear_combination hr

theorem publicBatchWrapper86_f11240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 71) = a (.wire 55 23) * a (.virt 10691) := by
  have c36114 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36115 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36116 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_17
  simp only [← c36114, ← c36115, ← c36116] at e_579_17
  have hr := e_579_17
  linear_combination hr

theorem publicBatchWrapper86_f11241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 75) = a (.wire 55 23) * a (.virt 10692) := by
  have c36117 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36118 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36119 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_18
  simp only [← c36117, ← c36118, ← c36119] at e_579_18
  have hr := e_579_18
  linear_combination hr

theorem publicBatchWrapper86_f11242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 579 79) = a (.wire 55 23) * a (.virt 10693) := by
  have c36120 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36121 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36122 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_579_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row579 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_579_19
  simp only [← c36120, ← c36121, ← c36122] at e_579_19
  have hr := e_579_19
  linear_combination hr

theorem publicBatchWrapper86_f11243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 3) = a (.wire 55 23) * a (.virt 10694) := by
  have c36123 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36124 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36125 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_0
  simp only [← c36123, ← c36124, ← c36125] at e_580_0
  have hr := e_580_0
  linear_combination hr

theorem publicBatchWrapper86_f11244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 7) = a (.wire 55 23) * a (.virt 10695) := by
  have c36126 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36127 := (publicBatchWrapper86_copies1128 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36128 := (publicBatchWrapper86_copies1129 a h).1
  have e_580_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_1
  simp only [← c36126, ← c36127, ← c36128] at e_580_1
  have hr := e_580_1
  linear_combination hr

theorem publicBatchWrapper86_f11245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 11) = a (.wire 55 23) * a (.virt 10696) := by
  have c36129 := (publicBatchWrapper86_copies1129 a h).2.1
  have c36130 := (publicBatchWrapper86_copies1129 a h).2.2.1
  have c36131 := (publicBatchWrapper86_copies1129 a h).2.2.2.1
  have e_580_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_2
  simp only [← c36129, ← c36130, ← c36131] at e_580_2
  have hr := e_580_2
  linear_combination hr

theorem publicBatchWrapper86_f11246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 15) = a (.wire 55 23) * a (.virt 10697) := by
  have c36132 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.1
  have c36133 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.1
  have c36134 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.1
  have e_580_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_3
  simp only [← c36132, ← c36133, ← c36134] at e_580_3
  have hr := e_580_3
  linear_combination hr

theorem publicBatchWrapper86_f11247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 19) = a (.wire 55 23) * a (.virt 10698) := by
  have c36135 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.1
  have c36136 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.1
  have c36137 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.1
  have e_580_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_4
  simp only [← c36135, ← c36136, ← c36137] at e_580_4
  have hr := e_580_4
  linear_combination hr

theorem publicBatchWrapper86_f11248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 23) = a (.wire 55 23) * a (.virt 10699) := by
  have c36138 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36139 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36140 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_5
  simp only [← c36138, ← c36139, ← c36140] at e_580_5
  have hr := e_580_5
  linear_combination hr

theorem publicBatchWrapper86_f11249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 27) = a (.wire 55 23) * a (.virt 10700) := by
  have c36141 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36142 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36143 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_6
  simp only [← c36141, ← c36142, ← c36143] at e_580_6
  have hr := e_580_6
  linear_combination hr

theorem publicBatchWrapper86_f11250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 31) = a (.wire 55 23) * a (.virt 10701) := by
  have c36144 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36145 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36146 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_7
  simp only [← c36144, ← c36145, ← c36146] at e_580_7
  have hr := e_580_7
  linear_combination hr

theorem publicBatchWrapper86_f11251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 35) = a (.wire 55 23) * a (.virt 10702) := by
  have c36147 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36148 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36149 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_8
  simp only [← c36147, ← c36148, ← c36149] at e_580_8
  have hr := e_580_8
  linear_combination hr

theorem publicBatchWrapper86_f11252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 39) = a (.wire 55 23) * a (.virt 10703) := by
  have c36150 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36151 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36152 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_9
  simp only [← c36150, ← c36151, ← c36152] at e_580_9
  have hr := e_580_9
  linear_combination hr

theorem publicBatchWrapper86_f11253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 43) = a (.wire 55 23) * a (.virt 10704) := by
  have c36153 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36154 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36155 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_10
  simp only [← c36153, ← c36154, ← c36155] at e_580_10
  have hr := e_580_10
  linear_combination hr

theorem publicBatchWrapper86_f11254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 47) = a (.wire 55 23) * a (.virt 10705) := by
  have c36156 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36157 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36158 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_11
  simp only [← c36156, ← c36157, ← c36158] at e_580_11
  have hr := e_580_11
  linear_combination hr

theorem publicBatchWrapper86_f11255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 51) = a (.wire 55 23) * a (.virt 10706) := by
  have c36159 := (publicBatchWrapper86_copies1129 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36160 := (publicBatchWrapper86_copies1130 a h).1
  have c36161 := (publicBatchWrapper86_copies1130 a h).2.1
  have e_580_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_12
  simp only [← c36159, ← c36160, ← c36161] at e_580_12
  have hr := e_580_12
  linear_combination hr

theorem publicBatchWrapper86_f11256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 55) = a (.wire 55 23) * a (.virt 10707) := by
  have c36162 := (publicBatchWrapper86_copies1130 a h).2.2.1
  have c36163 := (publicBatchWrapper86_copies1130 a h).2.2.2.1
  have c36164 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.1
  have e_580_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_13
  simp only [← c36162, ← c36163, ← c36164] at e_580_13
  have hr := e_580_13
  linear_combination hr

theorem publicBatchWrapper86_f11257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 59) = a (.wire 55 23) * a (.virt 10708) := by
  have c36165 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.1
  have c36166 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.1
  have c36167 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.1
  have e_580_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_14
  simp only [← c36165, ← c36166, ← c36167] at e_580_14
  have hr := e_580_14
  linear_combination hr

theorem publicBatchWrapper86_f11258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 63) = a (.wire 55 23) * a (.virt 10709) := by
  have c36168 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.1
  have c36169 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.1
  have c36170 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_580_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_15
  simp only [← c36168, ← c36169, ← c36170] at e_580_15
  have hr := e_580_15
  linear_combination hr

theorem publicBatchWrapper86_f11259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 67) = a (.wire 55 23) * a (.virt 10710) := by
  have c36171 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36172 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36173 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_16
  simp only [← c36171, ← c36172, ← c36173] at e_580_16
  have hr := e_580_16
  linear_combination hr

theorem publicBatchWrapper86_f11260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 71) = a (.wire 55 23) * a (.virt 10711) := by
  have c36174 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36175 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36176 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_17
  simp only [← c36174, ← c36175, ← c36176] at e_580_17
  have hr := e_580_17
  linear_combination hr

theorem publicBatchWrapper86_f11261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 75) = a (.wire 55 23) * a (.virt 10712) := by
  have c36177 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36178 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36179 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_18
  simp only [← c36177, ← c36178, ← c36179] at e_580_18
  have hr := e_580_18
  linear_combination hr

theorem publicBatchWrapper86_f11262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 580 79) = a (.wire 55 23) * a (.virt 10713) := by
  have c36180 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36181 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36182 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_580_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row580 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_580_19
  simp only [← c36180, ← c36181, ← c36182] at e_580_19
  have hr := e_580_19
  linear_combination hr

theorem publicBatchWrapper86_f11263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 3) = a (.wire 55 23) * a (.virt 10714) := by
  have c36183 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36184 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36185 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_0
  simp only [← c36183, ← c36184, ← c36185] at e_581_0
  have hr := e_581_0
  linear_combination hr

theorem publicBatchWrapper86_f11264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 7) = a (.wire 55 23) * a (.virt 10715) := by
  have c36186 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36187 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36188 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_1
  simp only [← c36186, ← c36187, ← c36188] at e_581_1
  have hr := e_581_1
  linear_combination hr

theorem publicBatchWrapper86_f11265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 11) = a (.wire 55 23) * a (.virt 10716) := by
  have c36189 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36190 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36191 := (publicBatchWrapper86_copies1130 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_581_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_2
  simp only [← c36189, ← c36190, ← c36191] at e_581_2
  have hr := e_581_2
  linear_combination hr

theorem publicBatchWrapper86_f11266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 15) = a (.wire 55 23) * a (.virt 10717) := by
  have c36192 := (publicBatchWrapper86_copies1131 a h).1
  have c36193 := (publicBatchWrapper86_copies1131 a h).2.1
  have c36194 := (publicBatchWrapper86_copies1131 a h).2.2.1
  have e_581_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_3
  simp only [← c36192, ← c36193, ← c36194] at e_581_3
  have hr := e_581_3
  linear_combination hr

theorem publicBatchWrapper86_f11267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 19) = a (.wire 55 23) * a (.virt 10718) := by
  have c36195 := (publicBatchWrapper86_copies1131 a h).2.2.2.1
  have c36196 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.1
  have c36197 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.1
  have e_581_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_4
  simp only [← c36195, ← c36196, ← c36197] at e_581_4
  have hr := e_581_4
  linear_combination hr

theorem publicBatchWrapper86_f11268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 23) = a (.wire 55 23) * a (.virt 10719) := by
  have c36198 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.1
  have c36199 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.1
  have c36200 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.1
  have e_581_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_5
  simp only [← c36198, ← c36199, ← c36200] at e_581_5
  have hr := e_581_5
  linear_combination hr

theorem publicBatchWrapper86_f11269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 27) = a (.wire 55 23) * a (.virt 10720) := by
  have c36201 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.1
  have c36202 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36203 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_6
  simp only [← c36201, ← c36202, ← c36203] at e_581_6
  have hr := e_581_6
  linear_combination hr

theorem publicBatchWrapper86_f11270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 31) = a (.wire 55 23) * a (.virt 10721) := by
  have c36204 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36205 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36206 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_7
  simp only [← c36204, ← c36205, ← c36206] at e_581_7
  have hr := e_581_7
  linear_combination hr

theorem publicBatchWrapper86_f11271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 35) = a (.wire 55 23) * a (.virt 10722) := by
  have c36207 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36208 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36209 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_8
  simp only [← c36207, ← c36208, ← c36209] at e_581_8
  have hr := e_581_8
  linear_combination hr

theorem publicBatchWrapper86_f11272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 39) = a (.wire 55 23) * a (.virt 10723) := by
  have c36210 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36211 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36212 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_9
  simp only [← c36210, ← c36211, ← c36212] at e_581_9
  have hr := e_581_9
  linear_combination hr

theorem publicBatchWrapper86_f11273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 43) = a (.wire 55 23) * a (.virt 10724) := by
  have c36213 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36214 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36215 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_10
  simp only [← c36213, ← c36214, ← c36215] at e_581_10
  have hr := e_581_10
  linear_combination hr

theorem publicBatchWrapper86_f11274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 47) = a (.wire 55 23) * a (.virt 10725) := by
  have c36216 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36217 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36218 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_11
  simp only [← c36216, ← c36217, ← c36218] at e_581_11
  have hr := e_581_11
  linear_combination hr

theorem publicBatchWrapper86_f11275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 51) = a (.wire 55 23) * a (.virt 10726) := by
  have c36219 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36220 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36221 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_12
  simp only [← c36219, ← c36220, ← c36221] at e_581_12
  have hr := e_581_12
  linear_combination hr

theorem publicBatchWrapper86_f11276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 55) = a (.wire 55 23) * a (.virt 10727) := by
  have c36222 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36223 := (publicBatchWrapper86_copies1131 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36224 := (publicBatchWrapper86_copies1132 a h).1
  have e_581_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_13
  simp only [← c36222, ← c36223, ← c36224] at e_581_13
  have hr := e_581_13
  linear_combination hr

theorem publicBatchWrapper86_f11277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 59) = a (.wire 55 23) * a (.virt 10728) := by
  have c36225 := (publicBatchWrapper86_copies1132 a h).2.1
  have c36226 := (publicBatchWrapper86_copies1132 a h).2.2.1
  have c36227 := (publicBatchWrapper86_copies1132 a h).2.2.2.1
  have e_581_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_14
  simp only [← c36225, ← c36226, ← c36227] at e_581_14
  have hr := e_581_14
  linear_combination hr

theorem publicBatchWrapper86_f11278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 63) = a (.wire 55 23) * a (.virt 10729) := by
  have c36228 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.1
  have c36229 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.1
  have c36230 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.1
  have e_581_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_15
  simp only [← c36228, ← c36229, ← c36230] at e_581_15
  have hr := e_581_15
  linear_combination hr

theorem publicBatchWrapper86_f11279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 67) = a (.wire 55 23) * a (.virt 10730) := by
  have c36231 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.1
  have c36232 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.1
  have c36233 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.1
  have e_581_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_16
  simp only [← c36231, ← c36232, ← c36233] at e_581_16
  have hr := e_581_16
  linear_combination hr

theorem publicBatchWrapper86_f11280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 71) = a (.wire 55 23) * a (.virt 10731) := by
  have c36234 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36235 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36236 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_17
  simp only [← c36234, ← c36235, ← c36236] at e_581_17
  have hr := e_581_17
  linear_combination hr

theorem publicBatchWrapper86_f11281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 75) = a (.wire 55 23) * a (.virt 10732) := by
  have c36237 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36238 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36239 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_18
  simp only [← c36237, ← c36238, ← c36239] at e_581_18
  have hr := e_581_18
  linear_combination hr

theorem publicBatchWrapper86_f11282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 581 79) = a (.wire 55 23) * a (.virt 10733) := by
  have c36240 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36241 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36242 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_581_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row581 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_581_19
  simp only [← c36240, ← c36241, ← c36242] at e_581_19
  have hr := e_581_19
  linear_combination hr

theorem publicBatchWrapper86_f11283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 3) = a (.wire 55 23) * a (.virt 10734) := by
  have c36243 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36244 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36245 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_0
  simp only [← c36243, ← c36244, ← c36245] at e_582_0
  have hr := e_582_0
  linear_combination hr

theorem publicBatchWrapper86_f11284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 7) = a (.wire 55 23) * a (.virt 10735) := by
  have c36246 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36247 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36248 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_1
  simp only [← c36246, ← c36247, ← c36248] at e_582_1
  have hr := e_582_1
  linear_combination hr

theorem publicBatchWrapper86_f11285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 11) = a (.wire 55 23) * a (.virt 10736) := by
  have c36249 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36250 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36251 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_2
  simp only [← c36249, ← c36250, ← c36251] at e_582_2
  have hr := e_582_2
  linear_combination hr

theorem publicBatchWrapper86_f11286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 15) = a (.wire 55 23) * a (.virt 10737) := by
  have c36252 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36253 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36254 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_3
  simp only [← c36252, ← c36253, ← c36254] at e_582_3
  have hr := e_582_3
  linear_combination hr

theorem publicBatchWrapper86_f11287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 19) = a (.wire 55 23) * a (.virt 10738) := by
  have c36255 := (publicBatchWrapper86_copies1132 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36256 := (publicBatchWrapper86_copies1133 a h).1
  have c36257 := (publicBatchWrapper86_copies1133 a h).2.1
  have e_582_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_4
  simp only [← c36255, ← c36256, ← c36257] at e_582_4
  have hr := e_582_4
  linear_combination hr

theorem publicBatchWrapper86_f11288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 23) = a (.wire 55 23) * a (.virt 10739) := by
  have c36258 := (publicBatchWrapper86_copies1133 a h).2.2.1
  have c36259 := (publicBatchWrapper86_copies1133 a h).2.2.2.1
  have c36260 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.1
  have e_582_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_5
  simp only [← c36258, ← c36259, ← c36260] at e_582_5
  have hr := e_582_5
  linear_combination hr

theorem publicBatchWrapper86_f11289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 27) = a (.wire 55 23) * a (.virt 10740) := by
  have c36261 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.1
  have c36262 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.1
  have c36263 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.1
  have e_582_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_6
  simp only [← c36261, ← c36262, ← c36263] at e_582_6
  have hr := e_582_6
  linear_combination hr

theorem publicBatchWrapper86_f11290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 31) = a (.wire 55 23) * a (.virt 10741) := by
  have c36264 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.1
  have c36265 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.1
  have c36266 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_582_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_7
  simp only [← c36264, ← c36265, ← c36266] at e_582_7
  have hr := e_582_7
  linear_combination hr

theorem publicBatchWrapper86_f11291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 35) = a (.wire 55 23) * a (.virt 10742) := by
  have c36267 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36268 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36269 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_8
  simp only [← c36267, ← c36268, ← c36269] at e_582_8
  have hr := e_582_8
  linear_combination hr

theorem publicBatchWrapper86_f11292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 39) = a (.wire 55 23) * a (.virt 10743) := by
  have c36270 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36271 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36272 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_9
  simp only [← c36270, ← c36271, ← c36272] at e_582_9
  have hr := e_582_9
  linear_combination hr

theorem publicBatchWrapper86_f11293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 43) = a (.wire 55 23) * a (.virt 10744) := by
  have c36273 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36274 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36275 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_10
  simp only [← c36273, ← c36274, ← c36275] at e_582_10
  have hr := e_582_10
  linear_combination hr

theorem publicBatchWrapper86_f11294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 47) = a (.wire 55 23) * a (.virt 10745) := by
  have c36276 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36277 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36278 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_11
  simp only [← c36276, ← c36277, ← c36278] at e_582_11
  have hr := e_582_11
  linear_combination hr

theorem publicBatchWrapper86_f11295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 51) = a (.wire 55 23) * a (.virt 10746) := by
  have c36279 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36280 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36281 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_12
  simp only [← c36279, ← c36280, ← c36281] at e_582_12
  have hr := e_582_12
  linear_combination hr

theorem publicBatchWrapper86_f11296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 55) = a (.wire 55 23) * a (.virt 10747) := by
  have c36282 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36283 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36284 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_13
  simp only [← c36282, ← c36283, ← c36284] at e_582_13
  have hr := e_582_13
  linear_combination hr

theorem publicBatchWrapper86_f11297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 59) = a (.wire 55 23) * a (.virt 10748) := by
  have c36285 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36286 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36287 := (publicBatchWrapper86_copies1133 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_582_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_14
  simp only [← c36285, ← c36286, ← c36287] at e_582_14
  have hr := e_582_14
  linear_combination hr

theorem publicBatchWrapper86_f11298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 63) = a (.wire 55 23) * a (.virt 10749) := by
  have c36288 := (publicBatchWrapper86_copies1134 a h).1
  have c36289 := (publicBatchWrapper86_copies1134 a h).2.1
  have c36290 := (publicBatchWrapper86_copies1134 a h).2.2.1
  have e_582_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_15
  simp only [← c36288, ← c36289, ← c36290] at e_582_15
  have hr := e_582_15
  linear_combination hr

theorem publicBatchWrapper86_f11299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 67) = a (.wire 55 23) * a (.virt 10750) := by
  have c36291 := (publicBatchWrapper86_copies1134 a h).2.2.2.1
  have c36292 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.1
  have c36293 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.1
  have e_582_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_16
  simp only [← c36291, ← c36292, ← c36293] at e_582_16
  have hr := e_582_16
  linear_combination hr

theorem publicBatchWrapper86_f11300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 71) = a (.wire 55 23) * a (.virt 10751) := by
  have c36294 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.1
  have c36295 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.1
  have c36296 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.1
  have e_582_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_17
  simp only [← c36294, ← c36295, ← c36296] at e_582_17
  have hr := e_582_17
  linear_combination hr

theorem publicBatchWrapper86_f11301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 75) = a (.wire 55 23) * a (.virt 10752) := by
  have c36297 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.1
  have c36298 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36299 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_18
  simp only [← c36297, ← c36298, ← c36299] at e_582_18
  have hr := e_582_18
  linear_combination hr

theorem publicBatchWrapper86_f11302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 582 79) = a (.wire 55 23) * a (.virt 10753) := by
  have c36300 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36301 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36302 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_582_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row582 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_582_19
  simp only [← c36300, ← c36301, ← c36302] at e_582_19
  have hr := e_582_19
  linear_combination hr

theorem publicBatchWrapper86_f11303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 3) = a (.wire 55 23) * a (.virt 10754) := by
  have c36303 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36304 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36305 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_0
  simp only [← c36303, ← c36304, ← c36305] at e_583_0
  have hr := e_583_0
  linear_combination hr

theorem publicBatchWrapper86_f11304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 7) = a (.wire 55 23) * a (.virt 10755) := by
  have c36306 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36307 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36308 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_1
  simp only [← c36306, ← c36307, ← c36308] at e_583_1
  have hr := e_583_1
  linear_combination hr

theorem publicBatchWrapper86_f11305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 11) = a (.wire 55 23) * a (.virt 10756) := by
  have c36309 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36310 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36311 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_2
  simp only [← c36309, ← c36310, ← c36311] at e_583_2
  have hr := e_583_2
  linear_combination hr

theorem publicBatchWrapper86_f11306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 15) = a (.wire 55 23) * a (.virt 10757) := by
  have c36312 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36313 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36314 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_3
  simp only [← c36312, ← c36313, ← c36314] at e_583_3
  have hr := e_583_3
  linear_combination hr

theorem publicBatchWrapper86_f11307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 19) = a (.wire 55 23) * a (.virt 10758) := by
  have c36315 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36316 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36317 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_4
  simp only [← c36315, ← c36316, ← c36317] at e_583_4
  have hr := e_583_4
  linear_combination hr

theorem publicBatchWrapper86_f11308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 23) = a (.wire 55 23) * a (.virt 10759) := by
  have c36318 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36319 := (publicBatchWrapper86_copies1134 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36320 := (publicBatchWrapper86_copies1135 a h).1
  have e_583_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_5
  simp only [← c36318, ← c36319, ← c36320] at e_583_5
  have hr := e_583_5
  linear_combination hr

theorem publicBatchWrapper86_f11309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 27) = a (.wire 55 23) * a (.virt 10760) := by
  have c36321 := (publicBatchWrapper86_copies1135 a h).2.1
  have c36322 := (publicBatchWrapper86_copies1135 a h).2.2.1
  have c36323 := (publicBatchWrapper86_copies1135 a h).2.2.2.1
  have e_583_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_6
  simp only [← c36321, ← c36322, ← c36323] at e_583_6
  have hr := e_583_6
  linear_combination hr

theorem publicBatchWrapper86_f11310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 31) = a (.wire 55 23) * a (.virt 10761) := by
  have c36324 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.1
  have c36325 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.1
  have c36326 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.1
  have e_583_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_7
  simp only [← c36324, ← c36325, ← c36326] at e_583_7
  have hr := e_583_7
  linear_combination hr

theorem publicBatchWrapper86_f11311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 35) = a (.wire 55 23) * a (.virt 10762) := by
  have c36327 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.1
  have c36328 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.1
  have c36329 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.1
  have e_583_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_8
  simp only [← c36327, ← c36328, ← c36329] at e_583_8
  have hr := e_583_8
  linear_combination hr

theorem publicBatchWrapper86_f11312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 39) = a (.wire 55 23) * a (.virt 10763) := by
  have c36330 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36331 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36332 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_9
  simp only [← c36330, ← c36331, ← c36332] at e_583_9
  have hr := e_583_9
  linear_combination hr

theorem publicBatchWrapper86_f11313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 43) = a (.wire 55 23) * a (.virt 10764) := by
  have c36333 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36334 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36335 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_10
  simp only [← c36333, ← c36334, ← c36335] at e_583_10
  have hr := e_583_10
  linear_combination hr

theorem publicBatchWrapper86_f11314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 47) = a (.wire 55 23) * a (.virt 10765) := by
  have c36336 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36337 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36338 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_11
  simp only [← c36336, ← c36337, ← c36338] at e_583_11
  have hr := e_583_11
  linear_combination hr

theorem publicBatchWrapper86_f11315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 51) = a (.wire 55 23) * a (.virt 10766) := by
  have c36339 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36340 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36341 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_12
  simp only [← c36339, ← c36340, ← c36341] at e_583_12
  have hr := e_583_12
  linear_combination hr

theorem publicBatchWrapper86_f11316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 55) = a (.wire 55 23) * a (.virt 10767) := by
  have c36342 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36343 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36344 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_13
  simp only [← c36342, ← c36343, ← c36344] at e_583_13
  have hr := e_583_13
  linear_combination hr

theorem publicBatchWrapper86_f11317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 59) = a (.wire 55 23) * a (.virt 10768) := by
  have c36345 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36346 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36347 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_14
  simp only [← c36345, ← c36346, ← c36347] at e_583_14
  have hr := e_583_14
  linear_combination hr

theorem publicBatchWrapper86_f11318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 63) = a (.wire 55 23) * a (.virt 10769) := by
  have c36348 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36349 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36350 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_583_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_15
  simp only [← c36348, ← c36349, ← c36350] at e_583_15
  have hr := e_583_15
  linear_combination hr

theorem publicBatchWrapper86_f11319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 67) = a (.wire 55 59) * a (.virt 10810) := by
  have c36351 := (publicBatchWrapper86_copies1135 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36352 := (publicBatchWrapper86_copies1136 a h).1
  have c36353 := (publicBatchWrapper86_copies1136 a h).2.1
  have e_583_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_16
  simp only [← c36351, ← c36352, ← c36353] at e_583_16
  have hr := e_583_16
  linear_combination hr

theorem publicBatchWrapper86_f11320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 71) = a (.wire 55 59) * a (.virt 10811) := by
  have c36354 := (publicBatchWrapper86_copies1136 a h).2.2.1
  have c36355 := (publicBatchWrapper86_copies1136 a h).2.2.2.1
  have c36356 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.1
  have e_583_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_17
  simp only [← c36354, ← c36355, ← c36356] at e_583_17
  have hr := e_583_17
  linear_combination hr

theorem publicBatchWrapper86_f11321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 75) = a (.wire 55 59) * a (.virt 10812) := by
  have c36357 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.1
  have c36358 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.1
  have c36359 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.1
  have e_583_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_18
  simp only [← c36357, ← c36358, ← c36359] at e_583_18
  have hr := e_583_18
  linear_combination hr

theorem publicBatchWrapper86_f11322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 583 79) = a (.wire 55 59) * a (.virt 10813) := by
  have c36360 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.1
  have c36361 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.1
  have c36362 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_583_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row583 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_583_19
  simp only [← c36360, ← c36361, ← c36362] at e_583_19
  have hr := e_583_19
  linear_combination hr

theorem publicBatchWrapper86_f11323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 3) = a (.wire 55 59) * a (.virt 10814) := by
  have c36363 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36364 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36365 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_0
  simp only [← c36363, ← c36364, ← c36365] at e_584_0
  have hr := e_584_0
  linear_combination hr

theorem publicBatchWrapper86_f11324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 7) = a (.wire 55 59) * a (.virt 10815) := by
  have c36366 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36367 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36368 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_1
  simp only [← c36366, ← c36367, ← c36368] at e_584_1
  have hr := e_584_1
  linear_combination hr

theorem publicBatchWrapper86_f11325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 11) = a (.wire 55 59) * a (.virt 10816) := by
  have c36369 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36370 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36371 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_2
  simp only [← c36369, ← c36370, ← c36371] at e_584_2
  have hr := e_584_2
  linear_combination hr

theorem publicBatchWrapper86_f11326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 15) = a (.wire 55 59) * a (.virt 10817) := by
  have c36372 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36373 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36374 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_3
  simp only [← c36372, ← c36373, ← c36374] at e_584_3
  have hr := e_584_3
  linear_combination hr

theorem publicBatchWrapper86_f11327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 19) = a (.wire 55 59) * a (.virt 10818) := by
  have c36375 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36376 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36377 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_4
  simp only [← c36375, ← c36376, ← c36377] at e_584_4
  have hr := e_584_4
  linear_combination hr

theorem publicBatchWrapper86_f11328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 23) = a (.wire 55 59) * a (.virt 10819) := by
  have c36378 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36379 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36380 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_5
  simp only [← c36378, ← c36379, ← c36380] at e_584_5
  have hr := e_584_5
  linear_combination hr

theorem publicBatchWrapper86_f11329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 27) = a (.wire 55 59) * a (.virt 10820) := by
  have c36381 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36382 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36383 := (publicBatchWrapper86_copies1136 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_584_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_6
  simp only [← c36381, ← c36382, ← c36383] at e_584_6
  have hr := e_584_6
  linear_combination hr

theorem publicBatchWrapper86_f11330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 31) = a (.wire 55 59) * a (.virt 10821) := by
  have c36384 := (publicBatchWrapper86_copies1137 a h).1
  have c36385 := (publicBatchWrapper86_copies1137 a h).2.1
  have c36386 := (publicBatchWrapper86_copies1137 a h).2.2.1
  have e_584_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_7
  simp only [← c36384, ← c36385, ← c36386] at e_584_7
  have hr := e_584_7
  linear_combination hr

theorem publicBatchWrapper86_f11331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 35) = a (.wire 55 59) * a (.virt 10822) := by
  have c36387 := (publicBatchWrapper86_copies1137 a h).2.2.2.1
  have c36388 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.1
  have c36389 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.1
  have e_584_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_8
  simp only [← c36387, ← c36388, ← c36389] at e_584_8
  have hr := e_584_8
  linear_combination hr

theorem publicBatchWrapper86_f11332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 39) = a (.wire 55 59) * a (.virt 10823) := by
  have c36390 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.1
  have c36391 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.1
  have c36392 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.1
  have e_584_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_9
  simp only [← c36390, ← c36391, ← c36392] at e_584_9
  have hr := e_584_9
  linear_combination hr

theorem publicBatchWrapper86_f11333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 43) = a (.wire 55 59) * a (.virt 10824) := by
  have c36393 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.1
  have c36394 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36395 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_10
  simp only [← c36393, ← c36394, ← c36395] at e_584_10
  have hr := e_584_10
  linear_combination hr

theorem publicBatchWrapper86_f11334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 47) = a (.wire 55 59) * a (.virt 10825) := by
  have c36396 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36397 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36398 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_11
  simp only [← c36396, ← c36397, ← c36398] at e_584_11
  have hr := e_584_11
  linear_combination hr

theorem publicBatchWrapper86_f11335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 51) = a (.wire 55 59) * a (.virt 10826) := by
  have c36399 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36400 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36401 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_12
  simp only [← c36399, ← c36400, ← c36401] at e_584_12
  have hr := e_584_12
  linear_combination hr

theorem publicBatchWrapper86_f11336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 55) = a (.wire 55 59) * a (.virt 10827) := by
  have c36402 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36403 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36404 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_13
  simp only [← c36402, ← c36403, ← c36404] at e_584_13
  have hr := e_584_13
  linear_combination hr

theorem publicBatchWrapper86_f11337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 59) = a (.wire 55 59) * a (.virt 10828) := by
  have c36405 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36406 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36407 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_14
  simp only [← c36405, ← c36406, ← c36407] at e_584_14
  have hr := e_584_14
  linear_combination hr

theorem publicBatchWrapper86_f11338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 63) = a (.wire 55 59) * a (.virt 10829) := by
  have c36408 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36409 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36410 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_15
  simp only [← c36408, ← c36409, ← c36410] at e_584_15
  have hr := e_584_15
  linear_combination hr

theorem publicBatchWrapper86_f11339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 67) = a (.wire 55 59) * a (.virt 10830) := by
  have c36411 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36412 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36413 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_584_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_16
  simp only [← c36411, ← c36412, ← c36413] at e_584_16
  have hr := e_584_16
  linear_combination hr

theorem publicBatchWrapper86_f11340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 71) = a (.wire 55 59) * a (.virt 10831) := by
  have c36414 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36415 := (publicBatchWrapper86_copies1137 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36416 := (publicBatchWrapper86_copies1138 a h).1
  have e_584_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_17
  simp only [← c36414, ← c36415, ← c36416] at e_584_17
  have hr := e_584_17
  linear_combination hr

theorem publicBatchWrapper86_f11341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 75) = a (.wire 55 59) * a (.virt 10832) := by
  have c36417 := (publicBatchWrapper86_copies1138 a h).2.1
  have c36418 := (publicBatchWrapper86_copies1138 a h).2.2.1
  have c36419 := (publicBatchWrapper86_copies1138 a h).2.2.2.1
  have e_584_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_18
  simp only [← c36417, ← c36418, ← c36419] at e_584_18
  have hr := e_584_18
  linear_combination hr

theorem publicBatchWrapper86_f11342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 584 79) = a (.wire 55 59) * a (.virt 10833) := by
  have c36420 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.1
  have c36421 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.1
  have c36422 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.1
  have e_584_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row584 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_584_19
  simp only [← c36420, ← c36421, ← c36422] at e_584_19
  have hr := e_584_19
  linear_combination hr

theorem publicBatchWrapper86_f11343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 3) = a (.wire 55 59) * a (.virt 10834) := by
  have c36423 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.1
  have c36424 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.1
  have c36425 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.1
  have e_585_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_0
  simp only [← c36423, ← c36424, ← c36425] at e_585_0
  have hr := e_585_0
  linear_combination hr

theorem publicBatchWrapper86_f11344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 7) = a (.wire 55 59) * a (.virt 10835) := by
  have c36426 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36427 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36428 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_1
  simp only [← c36426, ← c36427, ← c36428] at e_585_1
  have hr := e_585_1
  linear_combination hr

theorem publicBatchWrapper86_f11345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 11) = a (.wire 55 59) * a (.virt 10836) := by
  have c36429 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36430 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36431 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_2
  simp only [← c36429, ← c36430, ← c36431] at e_585_2
  have hr := e_585_2
  linear_combination hr

theorem publicBatchWrapper86_f11346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 15) = a (.wire 55 59) * a (.virt 10837) := by
  have c36432 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36433 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36434 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_3
  simp only [← c36432, ← c36433, ← c36434] at e_585_3
  have hr := e_585_3
  linear_combination hr

theorem publicBatchWrapper86_f11347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 19) = a (.wire 55 59) * a (.virt 10838) := by
  have c36435 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36436 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36437 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_4
  simp only [← c36435, ← c36436, ← c36437] at e_585_4
  have hr := e_585_4
  linear_combination hr

theorem publicBatchWrapper86_f11348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 23) = a (.wire 55 59) * a (.virt 10839) := by
  have c36438 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36439 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36440 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_5
  simp only [← c36438, ← c36439, ← c36440] at e_585_5
  have hr := e_585_5
  linear_combination hr

theorem publicBatchWrapper86_f11349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 27) = a (.wire 55 59) * a (.virt 10840) := by
  have c36441 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36442 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36443 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_6
  simp only [← c36441, ← c36442, ← c36443] at e_585_6
  have hr := e_585_6
  linear_combination hr

theorem publicBatchWrapper86_f11350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 31) = a (.wire 55 59) * a (.virt 10841) := by
  have c36444 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36445 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36446 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_7
  simp only [← c36444, ← c36445, ← c36446] at e_585_7
  have hr := e_585_7
  linear_combination hr

theorem publicBatchWrapper86_f11351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 35) = a (.wire 55 59) * a (.virt 10842) := by
  have c36447 := (publicBatchWrapper86_copies1138 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36448 := (publicBatchWrapper86_copies1139 a h).1
  have c36449 := (publicBatchWrapper86_copies1139 a h).2.1
  have e_585_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_8
  simp only [← c36447, ← c36448, ← c36449] at e_585_8
  have hr := e_585_8
  linear_combination hr

theorem publicBatchWrapper86_f11352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 39) = a (.wire 55 59) * a (.virt 10843) := by
  have c36450 := (publicBatchWrapper86_copies1139 a h).2.2.1
  have c36451 := (publicBatchWrapper86_copies1139 a h).2.2.2.1
  have c36452 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.1
  have e_585_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_9
  simp only [← c36450, ← c36451, ← c36452] at e_585_9
  have hr := e_585_9
  linear_combination hr

theorem publicBatchWrapper86_f11353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 43) = a (.wire 55 59) * a (.virt 10844) := by
  have c36453 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.1
  have c36454 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.1
  have c36455 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.1
  have e_585_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_10
  simp only [← c36453, ← c36454, ← c36455] at e_585_10
  have hr := e_585_10
  linear_combination hr

theorem publicBatchWrapper86_f11354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 47) = a (.wire 55 59) * a (.virt 10845) := by
  have c36456 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.1
  have c36457 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.1
  have c36458 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_585_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_11
  simp only [← c36456, ← c36457, ← c36458] at e_585_11
  have hr := e_585_11
  linear_combination hr

theorem publicBatchWrapper86_f11355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 51) = a (.wire 55 59) * a (.virt 10846) := by
  have c36459 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36460 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36461 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_12
  simp only [← c36459, ← c36460, ← c36461] at e_585_12
  have hr := e_585_12
  linear_combination hr

theorem publicBatchWrapper86_f11356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 55) = a (.wire 55 59) * a (.virt 10847) := by
  have c36462 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36463 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36464 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_13
  simp only [← c36462, ← c36463, ← c36464] at e_585_13
  have hr := e_585_13
  linear_combination hr

theorem publicBatchWrapper86_f11357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 59) = a (.wire 55 59) * a (.virt 10848) := by
  have c36465 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36466 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36467 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_14
  simp only [← c36465, ← c36466, ← c36467] at e_585_14
  have hr := e_585_14
  linear_combination hr

theorem publicBatchWrapper86_f11358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 63) = a (.wire 55 59) * a (.virt 10849) := by
  have c36468 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36469 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36470 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_15
  simp only [← c36468, ← c36469, ← c36470] at e_585_15
  have hr := e_585_15
  linear_combination hr

theorem publicBatchWrapper86_f11359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 67) = a (.wire 55 59) * a (.virt 10850) := by
  have c36471 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36472 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36473 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_16
  simp only [← c36471, ← c36472, ← c36473] at e_585_16
  have hr := e_585_16
  linear_combination hr

theorem publicBatchWrapper86_f11360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 71) = a (.wire 55 59) * a (.virt 10851) := by
  have c36474 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36475 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36476 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_585_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_17
  simp only [← c36474, ← c36475, ← c36476] at e_585_17
  have hr := e_585_17
  linear_combination hr

theorem publicBatchWrapper86_f11361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 75) = a (.wire 55 59) * a (.virt 10852) := by
  have c36477 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36478 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36479 := (publicBatchWrapper86_copies1139 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_585_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_18
  simp only [← c36477, ← c36478, ← c36479] at e_585_18
  have hr := e_585_18
  linear_combination hr

theorem publicBatchWrapper86_f11362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 585 79) = a (.wire 55 59) * a (.virt 10853) := by
  have c36480 := (publicBatchWrapper86_copies1140 a h).1
  have c36481 := (publicBatchWrapper86_copies1140 a h).2.1
  have c36482 := (publicBatchWrapper86_copies1140 a h).2.2.1
  have e_585_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row585 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_585_19
  simp only [← c36480, ← c36481, ← c36482] at e_585_19
  have hr := e_585_19
  linear_combination hr

theorem publicBatchWrapper86_f11363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 3) = a (.wire 55 59) * a (.virt 10854) := by
  have c36483 := (publicBatchWrapper86_copies1140 a h).2.2.2.1
  have c36484 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.1
  have c36485 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.1
  have e_586_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_0
  simp only [← c36483, ← c36484, ← c36485] at e_586_0
  have hr := e_586_0
  linear_combination hr

theorem publicBatchWrapper86_f11364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 7) = a (.wire 55 59) * a (.virt 10855) := by
  have c36486 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.1
  have c36487 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.1
  have c36488 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.1
  have e_586_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_1
  simp only [← c36486, ← c36487, ← c36488] at e_586_1
  have hr := e_586_1
  linear_combination hr

theorem publicBatchWrapper86_f11365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 11) = a (.wire 55 59) * a (.virt 10856) := by
  have c36489 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.1
  have c36490 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36491 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_2
  simp only [← c36489, ← c36490, ← c36491] at e_586_2
  have hr := e_586_2
  linear_combination hr

theorem publicBatchWrapper86_f11366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 15) = a (.wire 55 59) * a (.virt 10857) := by
  have c36492 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36493 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36494 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_3
  simp only [← c36492, ← c36493, ← c36494] at e_586_3
  have hr := e_586_3
  linear_combination hr

theorem publicBatchWrapper86_f11367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 19) = a (.wire 55 59) * a (.virt 10858) := by
  have c36495 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36496 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36497 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_4
  simp only [← c36495, ← c36496, ← c36497] at e_586_4
  have hr := e_586_4
  linear_combination hr

theorem publicBatchWrapper86_f11368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 23) = a (.wire 55 59) * a (.virt 10859) := by
  have c36498 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36499 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36500 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_5
  simp only [← c36498, ← c36499, ← c36500] at e_586_5
  have hr := e_586_5
  linear_combination hr

theorem publicBatchWrapper86_f11369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 27) = a (.wire 55 59) * a (.virt 10860) := by
  have c36501 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36502 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36503 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_6
  simp only [← c36501, ← c36502, ← c36503] at e_586_6
  have hr := e_586_6
  linear_combination hr

theorem publicBatchWrapper86_f11370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 31) = a (.wire 55 59) * a (.virt 10861) := by
  have c36504 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36505 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36506 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_7
  simp only [← c36504, ← c36505, ← c36506] at e_586_7
  have hr := e_586_7
  linear_combination hr

theorem publicBatchWrapper86_f11371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 35) = a (.wire 55 59) * a (.virt 10862) := by
  have c36507 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36508 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36509 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_8
  simp only [← c36507, ← c36508, ← c36509] at e_586_8
  have hr := e_586_8
  linear_combination hr

theorem publicBatchWrapper86_f11372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 39) = a (.wire 55 59) * a (.virt 10863) := by
  have c36510 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36511 := (publicBatchWrapper86_copies1140 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36512 := (publicBatchWrapper86_copies1141 a h).1
  have e_586_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_9
  simp only [← c36510, ← c36511, ← c36512] at e_586_9
  have hr := e_586_9
  linear_combination hr

theorem publicBatchWrapper86_f11373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 43) = a (.wire 55 59) * a (.virt 10864) := by
  have c36513 := (publicBatchWrapper86_copies1141 a h).2.1
  have c36514 := (publicBatchWrapper86_copies1141 a h).2.2.1
  have c36515 := (publicBatchWrapper86_copies1141 a h).2.2.2.1
  have e_586_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_10
  simp only [← c36513, ← c36514, ← c36515] at e_586_10
  have hr := e_586_10
  linear_combination hr

theorem publicBatchWrapper86_f11374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 47) = a (.wire 55 59) * a (.virt 10865) := by
  have c36516 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.1
  have c36517 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.1
  have c36518 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.1
  have e_586_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_11
  simp only [← c36516, ← c36517, ← c36518] at e_586_11
  have hr := e_586_11
  linear_combination hr

theorem publicBatchWrapper86_f11375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 51) = a (.wire 55 59) * a (.virt 10866) := by
  have c36519 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.1
  have c36520 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.1
  have c36521 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.1
  have e_586_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_12
  simp only [← c36519, ← c36520, ← c36521] at e_586_12
  have hr := e_586_12
  linear_combination hr

theorem publicBatchWrapper86_f11376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 55) = a (.wire 55 59) * a (.virt 10867) := by
  have c36522 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36523 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36524 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_13
  simp only [← c36522, ← c36523, ← c36524] at e_586_13
  have hr := e_586_13
  linear_combination hr

theorem publicBatchWrapper86_f11377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 59) = a (.wire 55 59) * a (.virt 10868) := by
  have c36525 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36526 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36527 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_14
  simp only [← c36525, ← c36526, ← c36527] at e_586_14
  have hr := e_586_14
  linear_combination hr

theorem publicBatchWrapper86_f11378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 63) = a (.wire 55 59) * a (.virt 10869) := by
  have c36528 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36529 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36530 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_15
  simp only [← c36528, ← c36529, ← c36530] at e_586_15
  have hr := e_586_15
  linear_combination hr

theorem publicBatchWrapper86_f11379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 67) = a (.wire 55 59) * a (.virt 10870) := by
  have c36531 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36532 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36533 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_16
  simp only [← c36531, ← c36532, ← c36533] at e_586_16
  have hr := e_586_16
  linear_combination hr

theorem publicBatchWrapper86_f11380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 71) = a (.wire 55 59) * a (.virt 10871) := by
  have c36534 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36535 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36536 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_17
  simp only [← c36534, ← c36535, ← c36536] at e_586_17
  have hr := e_586_17
  linear_combination hr

theorem publicBatchWrapper86_f11381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 75) = a (.wire 55 59) * a (.virt 10872) := by
  have c36537 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36538 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36539 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_18
  simp only [← c36537, ← c36538, ← c36539] at e_586_18
  have hr := e_586_18
  linear_combination hr

theorem publicBatchWrapper86_f11382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 586 79) = a (.wire 55 59) * a (.virt 10873) := by
  have c36540 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36541 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36542 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_586_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row586 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_586_19
  simp only [← c36540, ← c36541, ← c36542] at e_586_19
  have hr := e_586_19
  linear_combination hr

theorem publicBatchWrapper86_f11383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 3) = a (.wire 55 59) * a (.virt 10874) := by
  have c36543 := (publicBatchWrapper86_copies1141 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36544 := (publicBatchWrapper86_copies1142 a h).1
  have c36545 := (publicBatchWrapper86_copies1142 a h).2.1
  have e_587_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_0
  simp only [← c36543, ← c36544, ← c36545] at e_587_0
  have hr := e_587_0
  linear_combination hr

theorem publicBatchWrapper86_f11384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 7) = a (.wire 55 59) * a (.virt 10875) := by
  have c36546 := (publicBatchWrapper86_copies1142 a h).2.2.1
  have c36547 := (publicBatchWrapper86_copies1142 a h).2.2.2.1
  have c36548 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.1
  have e_587_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_1
  simp only [← c36546, ← c36547, ← c36548] at e_587_1
  have hr := e_587_1
  linear_combination hr

theorem publicBatchWrapper86_f11385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 11) = a (.wire 55 59) * a (.virt 10876) := by
  have c36549 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.1
  have c36550 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.1
  have c36551 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.1
  have e_587_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_2
  simp only [← c36549, ← c36550, ← c36551] at e_587_2
  have hr := e_587_2
  linear_combination hr

theorem publicBatchWrapper86_f11386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 15) = a (.wire 55 59) * a (.virt 10877) := by
  have c36552 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.1
  have c36553 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.1
  have c36554 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_587_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_3
  simp only [← c36552, ← c36553, ← c36554] at e_587_3
  have hr := e_587_3
  linear_combination hr

theorem publicBatchWrapper86_f11387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 19) = a (.wire 55 59) * a (.virt 10878) := by
  have c36555 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36556 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36557 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_4
  simp only [← c36555, ← c36556, ← c36557] at e_587_4
  have hr := e_587_4
  linear_combination hr

theorem publicBatchWrapper86_f11388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 23) = a (.wire 55 59) * a (.virt 10879) := by
  have c36558 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36559 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36560 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_5
  simp only [← c36558, ← c36559, ← c36560] at e_587_5
  have hr := e_587_5
  linear_combination hr

theorem publicBatchWrapper86_f11389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 27) = a (.wire 55 59) * a (.virt 10880) := by
  have c36561 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36562 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36563 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_6
  simp only [← c36561, ← c36562, ← c36563] at e_587_6
  have hr := e_587_6
  linear_combination hr

theorem publicBatchWrapper86_f11390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 31) = a (.wire 55 59) * a (.virt 10881) := by
  have c36564 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36565 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36566 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_7
  simp only [← c36564, ← c36565, ← c36566] at e_587_7
  have hr := e_587_7
  linear_combination hr

theorem publicBatchWrapper86_f11391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 35) = a (.wire 55 59) * a (.virt 10882) := by
  have c36567 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36568 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36569 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_8
  simp only [← c36567, ← c36568, ← c36569] at e_587_8
  have hr := e_587_8
  linear_combination hr

theorem publicBatchWrapper86_f11392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 39) = a (.wire 55 59) * a (.virt 10883) := by
  have c36570 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36571 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36572 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_9
  simp only [← c36570, ← c36571, ← c36572] at e_587_9
  have hr := e_587_9
  linear_combination hr

theorem publicBatchWrapper86_f11393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 43) = a (.wire 55 59) * a (.virt 10884) := by
  have c36573 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36574 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36575 := (publicBatchWrapper86_copies1142 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_587_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_10
  simp only [← c36573, ← c36574, ← c36575] at e_587_10
  have hr := e_587_10
  linear_combination hr

theorem publicBatchWrapper86_f11394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 47) = a (.wire 55 59) * a (.virt 10885) := by
  have c36576 := (publicBatchWrapper86_copies1143 a h).1
  have c36577 := (publicBatchWrapper86_copies1143 a h).2.1
  have c36578 := (publicBatchWrapper86_copies1143 a h).2.2.1
  have e_587_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_11
  simp only [← c36576, ← c36577, ← c36578] at e_587_11
  have hr := e_587_11
  linear_combination hr

theorem publicBatchWrapper86_f11395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 51) = a (.wire 55 59) * a (.virt 10886) := by
  have c36579 := (publicBatchWrapper86_copies1143 a h).2.2.2.1
  have c36580 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.1
  have c36581 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.1
  have e_587_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_12
  simp only [← c36579, ← c36580, ← c36581] at e_587_12
  have hr := e_587_12
  linear_combination hr

theorem publicBatchWrapper86_f11396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 55) = a (.wire 55 59) * a (.virt 10887) := by
  have c36582 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.1
  have c36583 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.1
  have c36584 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.1
  have e_587_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_13
  simp only [← c36582, ← c36583, ← c36584] at e_587_13
  have hr := e_587_13
  linear_combination hr

theorem publicBatchWrapper86_f11397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 59) = a (.wire 55 59) * a (.virt 10888) := by
  have c36585 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.1
  have c36586 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36587 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_14
  simp only [← c36585, ← c36586, ← c36587] at e_587_14
  have hr := e_587_14
  linear_combination hr

theorem publicBatchWrapper86_f11398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 63) = a (.wire 55 59) * a (.virt 10889) := by
  have c36588 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36589 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36590 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_15
  simp only [← c36588, ← c36589, ← c36590] at e_587_15
  have hr := e_587_15
  linear_combination hr

theorem publicBatchWrapper86_f11399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 67) = a (.wire 55 59) * a (.virt 10890) := by
  have c36591 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36592 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36593 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_16
  simp only [← c36591, ← c36592, ← c36593] at e_587_16
  have hr := e_587_16
  linear_combination hr

theorem publicBatchWrapper86_f11400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 71) = a (.wire 55 59) * a (.virt 10891) := by
  have c36594 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36595 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36596 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_17
  simp only [← c36594, ← c36595, ← c36596] at e_587_17
  have hr := e_587_17
  linear_combination hr

theorem publicBatchWrapper86_f11401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 75) = a (.wire 55 59) * a (.virt 10892) := by
  have c36597 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36598 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36599 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_18
  simp only [← c36597, ← c36598, ← c36599] at e_587_18
  have hr := e_587_18
  linear_combination hr

theorem publicBatchWrapper86_f11402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 587 79) = a (.wire 55 59) * a (.virt 10893) := by
  have c36600 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36601 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36602 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_587_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row587 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_587_19
  simp only [← c36600, ← c36601, ← c36602] at e_587_19
  have hr := e_587_19
  linear_combination hr

theorem publicBatchWrapper86_f11403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 3) = a (.wire 55 59) * a (.virt 10894) := by
  have c36603 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36604 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36605 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_0
  simp only [← c36603, ← c36604, ← c36605] at e_588_0
  have hr := e_588_0
  linear_combination hr

theorem publicBatchWrapper86_f11404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 7) = a (.wire 55 59) * a (.virt 10895) := by
  have c36606 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36607 := (publicBatchWrapper86_copies1143 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36608 := (publicBatchWrapper86_copies1144 a h).1
  have e_588_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_1
  simp only [← c36606, ← c36607, ← c36608] at e_588_1
  have hr := e_588_1
  linear_combination hr

theorem publicBatchWrapper86_f11405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 11) = a (.wire 55 59) * a (.virt 10896) := by
  have c36609 := (publicBatchWrapper86_copies1144 a h).2.1
  have c36610 := (publicBatchWrapper86_copies1144 a h).2.2.1
  have c36611 := (publicBatchWrapper86_copies1144 a h).2.2.2.1
  have e_588_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_2
  simp only [← c36609, ← c36610, ← c36611] at e_588_2
  have hr := e_588_2
  linear_combination hr

theorem publicBatchWrapper86_f11406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 15) = a (.wire 55 59) * a (.virt 10897) := by
  have c36612 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.1
  have c36613 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.1
  have c36614 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.1
  have e_588_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_3
  simp only [← c36612, ← c36613, ← c36614] at e_588_3
  have hr := e_588_3
  linear_combination hr

theorem publicBatchWrapper86_f11407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 19) = a (.wire 55 59) * a (.virt 10898) := by
  have c36615 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.1
  have c36616 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.1
  have c36617 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.1
  have e_588_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_4
  simp only [← c36615, ← c36616, ← c36617] at e_588_4
  have hr := e_588_4
  linear_combination hr

theorem publicBatchWrapper86_f11408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 23) = a (.wire 55 59) * a (.virt 10899) := by
  have c36618 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36619 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36620 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_5
  simp only [← c36618, ← c36619, ← c36620] at e_588_5
  have hr := e_588_5
  linear_combination hr

theorem publicBatchWrapper86_f11409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 27) = a (.wire 55 59) * a (.virt 10900) := by
  have c36621 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36622 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36623 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_6
  simp only [← c36621, ← c36622, ← c36623] at e_588_6
  have hr := e_588_6
  linear_combination hr

theorem publicBatchWrapper86_f11410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 31) = a (.wire 55 59) * a (.virt 10901) := by
  have c36624 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36625 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36626 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_7
  simp only [← c36624, ← c36625, ← c36626] at e_588_7
  have hr := e_588_7
  linear_combination hr

theorem publicBatchWrapper86_f11411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 35) = a (.wire 55 59) * a (.virt 10902) := by
  have c36627 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36628 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36629 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_8
  simp only [← c36627, ← c36628, ← c36629] at e_588_8
  have hr := e_588_8
  linear_combination hr

theorem publicBatchWrapper86_f11412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 39) = a (.wire 55 59) * a (.virt 10903) := by
  have c36630 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36631 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36632 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_9
  simp only [← c36630, ← c36631, ← c36632] at e_588_9
  have hr := e_588_9
  linear_combination hr

theorem publicBatchWrapper86_f11413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 43) = a (.wire 55 59) * a (.virt 10904) := by
  have c36633 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36634 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36635 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_10
  simp only [← c36633, ← c36634, ← c36635] at e_588_10
  have hr := e_588_10
  linear_combination hr

theorem publicBatchWrapper86_f11414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 47) = a (.wire 55 59) * a (.virt 10905) := by
  have c36636 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36637 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36638 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_11
  simp only [← c36636, ← c36637, ← c36638] at e_588_11
  have hr := e_588_11
  linear_combination hr

theorem publicBatchWrapper86_f11415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 51) = a (.wire 55 59) * a (.virt 10906) := by
  have c36639 := (publicBatchWrapper86_copies1144 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36640 := (publicBatchWrapper86_copies1145 a h).1
  have c36641 := (publicBatchWrapper86_copies1145 a h).2.1
  have e_588_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_12
  simp only [← c36639, ← c36640, ← c36641] at e_588_12
  have hr := e_588_12
  linear_combination hr

theorem publicBatchWrapper86_f11416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 55) = a (.wire 55 59) * a (.virt 10907) := by
  have c36642 := (publicBatchWrapper86_copies1145 a h).2.2.1
  have c36643 := (publicBatchWrapper86_copies1145 a h).2.2.2.1
  have c36644 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.1
  have e_588_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_13
  simp only [← c36642, ← c36643, ← c36644] at e_588_13
  have hr := e_588_13
  linear_combination hr

theorem publicBatchWrapper86_f11417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 59) = a (.wire 55 59) * a (.virt 10908) := by
  have c36645 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.1
  have c36646 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.1
  have c36647 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.1
  have e_588_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_14
  simp only [← c36645, ← c36646, ← c36647] at e_588_14
  have hr := e_588_14
  linear_combination hr

theorem publicBatchWrapper86_f11418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 63) = a (.wire 55 59) * a (.virt 10909) := by
  have c36648 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.1
  have c36649 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.1
  have c36650 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_588_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_15
  simp only [← c36648, ← c36649, ← c36650] at e_588_15
  have hr := e_588_15
  linear_combination hr

theorem publicBatchWrapper86_f11419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 67) = a (.wire 55 59) * a (.virt 10910) := by
  have c36651 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36652 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36653 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_16
  simp only [← c36651, ← c36652, ← c36653] at e_588_16
  have hr := e_588_16
  linear_combination hr

theorem publicBatchWrapper86_f11420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 71) = a (.wire 55 59) * a (.virt 10911) := by
  have c36654 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36655 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36656 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_17
  simp only [← c36654, ← c36655, ← c36656] at e_588_17
  have hr := e_588_17
  linear_combination hr

theorem publicBatchWrapper86_f11421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 75) = a (.wire 55 59) * a (.virt 10912) := by
  have c36657 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36658 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36659 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_18
  simp only [← c36657, ← c36658, ← c36659] at e_588_18
  have hr := e_588_18
  linear_combination hr

theorem publicBatchWrapper86_f11422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 588 79) = a (.wire 55 59) * a (.virt 10913) := by
  have c36660 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36661 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36662 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_588_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row588 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_588_19
  simp only [← c36660, ← c36661, ← c36662] at e_588_19
  have hr := e_588_19
  linear_combination hr

theorem publicBatchWrapper86_f11423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 3) = a (.wire 55 59) * a (.virt 10914) := by
  have c36663 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36664 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36665 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_0
  simp only [← c36663, ← c36664, ← c36665] at e_589_0
  have hr := e_589_0
  linear_combination hr

theorem publicBatchWrapper86_f11424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 7) = a (.wire 55 59) * a (.virt 10915) := by
  have c36666 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36667 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36668 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_1
  simp only [← c36666, ← c36667, ← c36668] at e_589_1
  have hr := e_589_1
  linear_combination hr

theorem publicBatchWrapper86_f11425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 11) = a (.wire 55 59) * a (.virt 10916) := by
  have c36669 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36670 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36671 := (publicBatchWrapper86_copies1145 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_589_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_2
  simp only [← c36669, ← c36670, ← c36671] at e_589_2
  have hr := e_589_2
  linear_combination hr

theorem publicBatchWrapper86_f11426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 15) = a (.wire 55 59) * a (.virt 10917) := by
  have c36672 := (publicBatchWrapper86_copies1146 a h).1
  have c36673 := (publicBatchWrapper86_copies1146 a h).2.1
  have c36674 := (publicBatchWrapper86_copies1146 a h).2.2.1
  have e_589_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_3
  simp only [← c36672, ← c36673, ← c36674] at e_589_3
  have hr := e_589_3
  linear_combination hr

theorem publicBatchWrapper86_f11427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 19) = a (.wire 55 59) * a (.virt 10918) := by
  have c36675 := (publicBatchWrapper86_copies1146 a h).2.2.2.1
  have c36676 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.1
  have c36677 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.1
  have e_589_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_4
  simp only [← c36675, ← c36676, ← c36677] at e_589_4
  have hr := e_589_4
  linear_combination hr

theorem publicBatchWrapper86_f11428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 23) = a (.wire 55 59) * a (.virt 10919) := by
  have c36678 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.1
  have c36679 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.1
  have c36680 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.1
  have e_589_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_5
  simp only [← c36678, ← c36679, ← c36680] at e_589_5
  have hr := e_589_5
  linear_combination hr

theorem publicBatchWrapper86_f11429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 27) = a (.wire 55 59) * a (.virt 10920) := by
  have c36681 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.1
  have c36682 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36683 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_6
  simp only [← c36681, ← c36682, ← c36683] at e_589_6
  have hr := e_589_6
  linear_combination hr

theorem publicBatchWrapper86_f11430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 31) = a (.wire 55 59) * a (.virt 10921) := by
  have c36684 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36685 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36686 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_7
  simp only [← c36684, ← c36685, ← c36686] at e_589_7
  have hr := e_589_7
  linear_combination hr

theorem publicBatchWrapper86_f11431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 35) = a (.wire 55 59) * a (.virt 10922) := by
  have c36687 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36688 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36689 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_8
  simp only [← c36687, ← c36688, ← c36689] at e_589_8
  have hr := e_589_8
  linear_combination hr

theorem publicBatchWrapper86_f11432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 39) = a (.wire 55 59) * a (.virt 10923) := by
  have c36690 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36691 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36692 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_9
  simp only [← c36690, ← c36691, ← c36692] at e_589_9
  have hr := e_589_9
  linear_combination hr

theorem publicBatchWrapper86_f11433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 43) = a (.wire 55 59) * a (.virt 10924) := by
  have c36693 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36694 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36695 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_10
  simp only [← c36693, ← c36694, ← c36695] at e_589_10
  have hr := e_589_10
  linear_combination hr

theorem publicBatchWrapper86_f11434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 47) = a (.wire 55 59) * a (.virt 10925) := by
  have c36696 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36697 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36698 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_11
  simp only [← c36696, ← c36697, ← c36698] at e_589_11
  have hr := e_589_11
  linear_combination hr

theorem publicBatchWrapper86_f11435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 51) = a (.wire 55 59) * a (.virt 10926) := by
  have c36699 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36700 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36701 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_12
  simp only [← c36699, ← c36700, ← c36701] at e_589_12
  have hr := e_589_12
  linear_combination hr

theorem publicBatchWrapper86_f11436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 55) = a (.wire 55 59) * a (.virt 10927) := by
  have c36702 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36703 := (publicBatchWrapper86_copies1146 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36704 := (publicBatchWrapper86_copies1147 a h).1
  have e_589_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_13
  simp only [← c36702, ← c36703, ← c36704] at e_589_13
  have hr := e_589_13
  linear_combination hr

theorem publicBatchWrapper86_f11437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 59) = a (.wire 55 59) * a (.virt 10928) := by
  have c36705 := (publicBatchWrapper86_copies1147 a h).2.1
  have c36706 := (publicBatchWrapper86_copies1147 a h).2.2.1
  have c36707 := (publicBatchWrapper86_copies1147 a h).2.2.2.1
  have e_589_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_14
  simp only [← c36705, ← c36706, ← c36707] at e_589_14
  have hr := e_589_14
  linear_combination hr

theorem publicBatchWrapper86_f11438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 63) = a (.wire 55 59) * a (.virt 10929) := by
  have c36708 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.1
  have c36709 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.1
  have c36710 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.1
  have e_589_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_15
  simp only [← c36708, ← c36709, ← c36710] at e_589_15
  have hr := e_589_15
  linear_combination hr

theorem publicBatchWrapper86_f11439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 67) = a (.wire 55 59) * a (.virt 10930) := by
  have c36711 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.1
  have c36712 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.1
  have c36713 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.1
  have e_589_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_16
  simp only [← c36711, ← c36712, ← c36713] at e_589_16
  have hr := e_589_16
  linear_combination hr

theorem publicBatchWrapper86_f11440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 71) = a (.wire 55 59) * a (.virt 10931) := by
  have c36714 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36715 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36716 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_17
  simp only [← c36714, ← c36715, ← c36716] at e_589_17
  have hr := e_589_17
  linear_combination hr

theorem publicBatchWrapper86_f11441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 75) = a (.wire 55 59) * a (.virt 10932) := by
  have c36717 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36718 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36719 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_18
  simp only [← c36717, ← c36718, ← c36719] at e_589_18
  have hr := e_589_18
  linear_combination hr

theorem publicBatchWrapper86_f11442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 589 79) = a (.wire 55 59) * a (.virt 10933) := by
  have c36720 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36721 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36722 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_589_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row589 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_589_19
  simp only [← c36720, ← c36721, ← c36722] at e_589_19
  have hr := e_589_19
  linear_combination hr

theorem publicBatchWrapper86_f11443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 3) = a (.wire 55 59) * a (.virt 10934) := by
  have c36723 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36724 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36725 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_0
  simp only [← c36723, ← c36724, ← c36725] at e_590_0
  have hr := e_590_0
  linear_combination hr

theorem publicBatchWrapper86_f11444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 7) = a (.wire 55 59) * a (.virt 10935) := by
  have c36726 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36727 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36728 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_1
  simp only [← c36726, ← c36727, ← c36728] at e_590_1
  have hr := e_590_1
  linear_combination hr

theorem publicBatchWrapper86_f11445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 11) = a (.wire 55 59) * a (.virt 10936) := by
  have c36729 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36730 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36731 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_2
  simp only [← c36729, ← c36730, ← c36731] at e_590_2
  have hr := e_590_2
  linear_combination hr

theorem publicBatchWrapper86_f11446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 15) = a (.wire 55 59) * a (.virt 10937) := by
  have c36732 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36733 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36734 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_3
  simp only [← c36732, ← c36733, ← c36734] at e_590_3
  have hr := e_590_3
  linear_combination hr

theorem publicBatchWrapper86_f11447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 19) = a (.wire 55 59) * a (.virt 10938) := by
  have c36735 := (publicBatchWrapper86_copies1147 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36736 := (publicBatchWrapper86_copies1148 a h).1
  have c36737 := (publicBatchWrapper86_copies1148 a h).2.1
  have e_590_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_4
  simp only [← c36735, ← c36736, ← c36737] at e_590_4
  have hr := e_590_4
  linear_combination hr

theorem publicBatchWrapper86_f11448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 23) = a (.wire 55 59) * a (.virt 10939) := by
  have c36738 := (publicBatchWrapper86_copies1148 a h).2.2.1
  have c36739 := (publicBatchWrapper86_copies1148 a h).2.2.2.1
  have c36740 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.1
  have e_590_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_5
  simp only [← c36738, ← c36739, ← c36740] at e_590_5
  have hr := e_590_5
  linear_combination hr

theorem publicBatchWrapper86_f11449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 27) = a (.wire 55 59) * a (.virt 10940) := by
  have c36741 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.1
  have c36742 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.1
  have c36743 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.1
  have e_590_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_6
  simp only [← c36741, ← c36742, ← c36743] at e_590_6
  have hr := e_590_6
  linear_combination hr

theorem publicBatchWrapper86_f11450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 31) = a (.wire 55 59) * a (.virt 10941) := by
  have c36744 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.1
  have c36745 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.1
  have c36746 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_590_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_7
  simp only [← c36744, ← c36745, ← c36746] at e_590_7
  have hr := e_590_7
  linear_combination hr

theorem publicBatchWrapper86_f11451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 35) = a (.wire 55 59) * a (.virt 10942) := by
  have c36747 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36748 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36749 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_8
  simp only [← c36747, ← c36748, ← c36749] at e_590_8
  have hr := e_590_8
  linear_combination hr

theorem publicBatchWrapper86_f11452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 39) = a (.wire 55 59) * a (.virt 10943) := by
  have c36750 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36751 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36752 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_9
  simp only [← c36750, ← c36751, ← c36752] at e_590_9
  have hr := e_590_9
  linear_combination hr

theorem publicBatchWrapper86_f11453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 43) = a (.wire 55 59) * a (.virt 10944) := by
  have c36753 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36754 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36755 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_10
  simp only [← c36753, ← c36754, ← c36755] at e_590_10
  have hr := e_590_10
  linear_combination hr

theorem publicBatchWrapper86_f11454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 47) = a (.wire 55 59) * a (.virt 10945) := by
  have c36756 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36757 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36758 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_11
  simp only [← c36756, ← c36757, ← c36758] at e_590_11
  have hr := e_590_11
  linear_combination hr

theorem publicBatchWrapper86_f11455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 51) = a (.wire 55 59) * a (.virt 10946) := by
  have c36759 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36760 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36761 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_12
  simp only [← c36759, ← c36760, ← c36761] at e_590_12
  have hr := e_590_12
  linear_combination hr

theorem publicBatchWrapper86_f11456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 55) = a (.wire 55 59) * a (.virt 10947) := by
  have c36762 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36763 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36764 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_13
  simp only [← c36762, ← c36763, ← c36764] at e_590_13
  have hr := e_590_13
  linear_combination hr

theorem publicBatchWrapper86_f11457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 59) = a (.wire 55 59) * a (.virt 10948) := by
  have c36765 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36766 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36767 := (publicBatchWrapper86_copies1148 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_590_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_14
  simp only [← c36765, ← c36766, ← c36767] at e_590_14
  have hr := e_590_14
  linear_combination hr

theorem publicBatchWrapper86_f11458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 63) = a (.wire 55 59) * a (.virt 10949) := by
  have c36768 := (publicBatchWrapper86_copies1149 a h).1
  have c36769 := (publicBatchWrapper86_copies1149 a h).2.1
  have c36770 := (publicBatchWrapper86_copies1149 a h).2.2.1
  have e_590_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_15
  simp only [← c36768, ← c36769, ← c36770] at e_590_15
  have hr := e_590_15
  linear_combination hr

theorem publicBatchWrapper86_f11459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 67) = a (.wire 55 59) * a (.virt 10950) := by
  have c36771 := (publicBatchWrapper86_copies1149 a h).2.2.2.1
  have c36772 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.1
  have c36773 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.1
  have e_590_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_16
  simp only [← c36771, ← c36772, ← c36773] at e_590_16
  have hr := e_590_16
  linear_combination hr

theorem publicBatchWrapper86_f11460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 71) = a (.wire 55 59) * a (.virt 10951) := by
  have c36774 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.1
  have c36775 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.1
  have c36776 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.1
  have e_590_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_17
  simp only [← c36774, ← c36775, ← c36776] at e_590_17
  have hr := e_590_17
  linear_combination hr

theorem publicBatchWrapper86_f11461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 75) = a (.wire 55 59) * a (.virt 10952) := by
  have c36777 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.1
  have c36778 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36779 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_18
  simp only [← c36777, ← c36778, ← c36779] at e_590_18
  have hr := e_590_18
  linear_combination hr

theorem publicBatchWrapper86_f11462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 590 79) = a (.wire 55 59) * a (.virt 10953) := by
  have c36780 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36781 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36782 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_590_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row590 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_590_19
  simp only [← c36780, ← c36781, ← c36782] at e_590_19
  have hr := e_590_19
  linear_combination hr

theorem publicBatchWrapper86_f11463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 3) = a (.wire 55 59) * a (.virt 10954) := by
  have c36783 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36784 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36785 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_0
  simp only [← c36783, ← c36784, ← c36785] at e_591_0
  have hr := e_591_0
  linear_combination hr

theorem publicBatchWrapper86_f11464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 7) = a (.wire 55 59) * a (.virt 10955) := by
  have c36786 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36787 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36788 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_1
  simp only [← c36786, ← c36787, ← c36788] at e_591_1
  have hr := e_591_1
  linear_combination hr

theorem publicBatchWrapper86_f11465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 11) = a (.wire 55 59) * a (.virt 10956) := by
  have c36789 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36790 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36791 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_2
  simp only [← c36789, ← c36790, ← c36791] at e_591_2
  have hr := e_591_2
  linear_combination hr

theorem publicBatchWrapper86_f11466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 15) = a (.wire 55 59) * a (.virt 10957) := by
  have c36792 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36793 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36794 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_3
  simp only [← c36792, ← c36793, ← c36794] at e_591_3
  have hr := e_591_3
  linear_combination hr

theorem publicBatchWrapper86_f11467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 19) = a (.wire 55 59) * a (.virt 10958) := by
  have c36795 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36796 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36797 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_4
  simp only [← c36795, ← c36796, ← c36797] at e_591_4
  have hr := e_591_4
  linear_combination hr

theorem publicBatchWrapper86_f11468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 23) = a (.wire 55 59) * a (.virt 10959) := by
  have c36798 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36799 := (publicBatchWrapper86_copies1149 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36800 := (publicBatchWrapper86_copies1150 a h).1
  have e_591_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_5
  simp only [← c36798, ← c36799, ← c36800] at e_591_5
  have hr := e_591_5
  linear_combination hr

theorem publicBatchWrapper86_f11469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 27) = a (.wire 55 59) * a (.virt 10960) := by
  have c36801 := (publicBatchWrapper86_copies1150 a h).2.1
  have c36802 := (publicBatchWrapper86_copies1150 a h).2.2.1
  have c36803 := (publicBatchWrapper86_copies1150 a h).2.2.2.1
  have e_591_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_6
  simp only [← c36801, ← c36802, ← c36803] at e_591_6
  have hr := e_591_6
  linear_combination hr

theorem publicBatchWrapper86_f11470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 31) = a (.wire 55 59) * a (.virt 10961) := by
  have c36804 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.1
  have c36805 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.1
  have c36806 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.1
  have e_591_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_7
  simp only [← c36804, ← c36805, ← c36806] at e_591_7
  have hr := e_591_7
  linear_combination hr

theorem publicBatchWrapper86_f11471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 35) = a (.wire 55 59) * a (.virt 10962) := by
  have c36807 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.1
  have c36808 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.1
  have c36809 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.1
  have e_591_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_8
  simp only [← c36807, ← c36808, ← c36809] at e_591_8
  have hr := e_591_8
  linear_combination hr

theorem publicBatchWrapper86_f11472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 39) = a (.wire 55 59) * a (.virt 10963) := by
  have c36810 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36811 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36812 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_9
  simp only [← c36810, ← c36811, ← c36812] at e_591_9
  have hr := e_591_9
  linear_combination hr

theorem publicBatchWrapper86_f11473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 43) = a (.wire 55 59) * a (.virt 10964) := by
  have c36813 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36814 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36815 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_10
  simp only [← c36813, ← c36814, ← c36815] at e_591_10
  have hr := e_591_10
  linear_combination hr

theorem publicBatchWrapper86_f11474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 47) = a (.wire 55 59) * a (.virt 10965) := by
  have c36816 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36817 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36818 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_11
  simp only [← c36816, ← c36817, ← c36818] at e_591_11
  have hr := e_591_11
  linear_combination hr

theorem publicBatchWrapper86_f11475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 51) = a (.wire 55 59) * a (.virt 10966) := by
  have c36819 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36820 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36821 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_12
  simp only [← c36819, ← c36820, ← c36821] at e_591_12
  have hr := e_591_12
  linear_combination hr

theorem publicBatchWrapper86_f11476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 55) = a (.wire 55 59) * a (.virt 10967) := by
  have c36822 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36823 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36824 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_13
  simp only [← c36822, ← c36823, ← c36824] at e_591_13
  have hr := e_591_13
  linear_combination hr

theorem publicBatchWrapper86_f11477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 59) = a (.wire 55 59) * a (.virt 10968) := by
  have c36825 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36826 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36827 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_14
  simp only [← c36825, ← c36826, ← c36827] at e_591_14
  have hr := e_591_14
  linear_combination hr

theorem publicBatchWrapper86_f11478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 63) = a (.wire 55 59) * a (.virt 10969) := by
  have c36828 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36829 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36830 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_591_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_15
  simp only [← c36828, ← c36829, ← c36830] at e_591_15
  have hr := e_591_15
  linear_combination hr

theorem publicBatchWrapper86_f11479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 67) = a (.wire 57 15) * a (.virt 11010) := by
  have c36831 := (publicBatchWrapper86_copies1150 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36832 := (publicBatchWrapper86_copies1151 a h).1
  have c36833 := (publicBatchWrapper86_copies1151 a h).2.1
  have e_591_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_16
  simp only [← c36831, ← c36832, ← c36833] at e_591_16
  have hr := e_591_16
  linear_combination hr

theorem publicBatchWrapper86_f11480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 71) = a (.wire 57 15) * a (.virt 11011) := by
  have c36834 := (publicBatchWrapper86_copies1151 a h).2.2.1
  have c36835 := (publicBatchWrapper86_copies1151 a h).2.2.2.1
  have c36836 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.1
  have e_591_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_17
  simp only [← c36834, ← c36835, ← c36836] at e_591_17
  have hr := e_591_17
  linear_combination hr

theorem publicBatchWrapper86_f11481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 75) = a (.wire 57 15) * a (.virt 11012) := by
  have c36837 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.1
  have c36838 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.1
  have c36839 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.1
  have e_591_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_18
  simp only [← c36837, ← c36838, ← c36839] at e_591_18
  have hr := e_591_18
  linear_combination hr

theorem publicBatchWrapper86_f11482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 591 79) = a (.wire 57 15) * a (.virt 11013) := by
  have c36840 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.1
  have c36841 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.1
  have c36842 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_591_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row591 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_591_19
  simp only [← c36840, ← c36841, ← c36842] at e_591_19
  have hr := e_591_19
  linear_combination hr

theorem publicBatchWrapper86_f11483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 3) = a (.wire 57 15) * a (.virt 11014) := by
  have c36843 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36844 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36845 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_0
  simp only [← c36843, ← c36844, ← c36845] at e_592_0
  have hr := e_592_0
  linear_combination hr

theorem publicBatchWrapper86_f11484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 7) = a (.wire 57 15) * a (.virt 11015) := by
  have c36846 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36847 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36848 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_1
  simp only [← c36846, ← c36847, ← c36848] at e_592_1
  have hr := e_592_1
  linear_combination hr

theorem publicBatchWrapper86_f11485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 11) = a (.wire 57 15) * a (.virt 11016) := by
  have c36849 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36850 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36851 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_2
  simp only [← c36849, ← c36850, ← c36851] at e_592_2
  have hr := e_592_2
  linear_combination hr

theorem publicBatchWrapper86_f11486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 15) = a (.wire 57 15) * a (.virt 11017) := by
  have c36852 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36853 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36854 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_3
  simp only [← c36852, ← c36853, ← c36854] at e_592_3
  have hr := e_592_3
  linear_combination hr

theorem publicBatchWrapper86_f11487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 19) = a (.wire 57 15) * a (.virt 11018) := by
  have c36855 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36856 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36857 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_4
  simp only [← c36855, ← c36856, ← c36857] at e_592_4
  have hr := e_592_4
  linear_combination hr

theorem publicBatchWrapper86_f11488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 23) = a (.wire 57 15) * a (.virt 11019) := by
  have c36858 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36859 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36860 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_5
  simp only [← c36858, ← c36859, ← c36860] at e_592_5
  have hr := e_592_5
  linear_combination hr

theorem publicBatchWrapper86_f11489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 27) = a (.wire 57 15) * a (.virt 11020) := by
  have c36861 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36862 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36863 := (publicBatchWrapper86_copies1151 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_592_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_6
  simp only [← c36861, ← c36862, ← c36863] at e_592_6
  have hr := e_592_6
  linear_combination hr

theorem publicBatchWrapper86_f11490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 31) = a (.wire 57 15) * a (.virt 11021) := by
  have c36864 := (publicBatchWrapper86_copies1152 a h).1
  have c36865 := (publicBatchWrapper86_copies1152 a h).2.1
  have c36866 := (publicBatchWrapper86_copies1152 a h).2.2.1
  have e_592_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_7
  simp only [← c36864, ← c36865, ← c36866] at e_592_7
  have hr := e_592_7
  linear_combination hr

theorem publicBatchWrapper86_f11491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 35) = a (.wire 57 15) * a (.virt 11022) := by
  have c36867 := (publicBatchWrapper86_copies1152 a h).2.2.2.1
  have c36868 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.1
  have c36869 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.1
  have e_592_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_8
  simp only [← c36867, ← c36868, ← c36869] at e_592_8
  have hr := e_592_8
  linear_combination hr

theorem publicBatchWrapper86_f11492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 39) = a (.wire 57 15) * a (.virt 11023) := by
  have c36870 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.1
  have c36871 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.1
  have c36872 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.1
  have e_592_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_9
  simp only [← c36870, ← c36871, ← c36872] at e_592_9
  have hr := e_592_9
  linear_combination hr

theorem publicBatchWrapper86_f11493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 43) = a (.wire 57 15) * a (.virt 11024) := by
  have c36873 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.1
  have c36874 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36875 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_10
  simp only [← c36873, ← c36874, ← c36875] at e_592_10
  have hr := e_592_10
  linear_combination hr

theorem publicBatchWrapper86_f11494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 47) = a (.wire 57 15) * a (.virt 11025) := by
  have c36876 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36877 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36878 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_11
  simp only [← c36876, ← c36877, ← c36878] at e_592_11
  have hr := e_592_11
  linear_combination hr

theorem publicBatchWrapper86_f11495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 51) = a (.wire 57 15) * a (.virt 11026) := by
  have c36879 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36880 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36881 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_12
  simp only [← c36879, ← c36880, ← c36881] at e_592_12
  have hr := e_592_12
  linear_combination hr

theorem publicBatchWrapper86_f11496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 55) = a (.wire 57 15) * a (.virt 11027) := by
  have c36882 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36883 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36884 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_13
  simp only [← c36882, ← c36883, ← c36884] at e_592_13
  have hr := e_592_13
  linear_combination hr

theorem publicBatchWrapper86_f11497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 59) = a (.wire 57 15) * a (.virt 11028) := by
  have c36885 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36886 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36887 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_14
  simp only [← c36885, ← c36886, ← c36887] at e_592_14
  have hr := e_592_14
  linear_combination hr

theorem publicBatchWrapper86_f11498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 63) = a (.wire 57 15) * a (.virt 11029) := by
  have c36888 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36889 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36890 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_15
  simp only [← c36888, ← c36889, ← c36890] at e_592_15
  have hr := e_592_15
  linear_combination hr

theorem publicBatchWrapper86_f11499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 67) = a (.wire 57 15) * a (.virt 11030) := by
  have c36891 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36892 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36893 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_592_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_16
  simp only [← c36891, ← c36892, ← c36893] at e_592_16
  have hr := e_592_16
  linear_combination hr

theorem publicBatchWrapper86_f11500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 71) = a (.wire 57 15) * a (.virt 11031) := by
  have c36894 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36895 := (publicBatchWrapper86_copies1152 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36896 := (publicBatchWrapper86_copies1153 a h).1
  have e_592_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_17
  simp only [← c36894, ← c36895, ← c36896] at e_592_17
  have hr := e_592_17
  linear_combination hr

theorem publicBatchWrapper86_f11501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 75) = a (.wire 57 15) * a (.virt 11032) := by
  have c36897 := (publicBatchWrapper86_copies1153 a h).2.1
  have c36898 := (publicBatchWrapper86_copies1153 a h).2.2.1
  have c36899 := (publicBatchWrapper86_copies1153 a h).2.2.2.1
  have e_592_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_18
  simp only [← c36897, ← c36898, ← c36899] at e_592_18
  have hr := e_592_18
  linear_combination hr

theorem publicBatchWrapper86_f11502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 592 79) = a (.wire 57 15) * a (.virt 11033) := by
  have c36900 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.1
  have c36901 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.1
  have c36902 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.1
  have e_592_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row592 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_592_19
  simp only [← c36900, ← c36901, ← c36902] at e_592_19
  have hr := e_592_19
  linear_combination hr

theorem publicBatchWrapper86_f11503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 3) = a (.wire 57 15) * a (.virt 11034) := by
  have c36903 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.1
  have c36904 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.1
  have c36905 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.1
  have e_593_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_0
  simp only [← c36903, ← c36904, ← c36905] at e_593_0
  have hr := e_593_0
  linear_combination hr

theorem publicBatchWrapper86_f11504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 7) = a (.wire 57 15) * a (.virt 11035) := by
  have c36906 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36907 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36908 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_1
  simp only [← c36906, ← c36907, ← c36908] at e_593_1
  have hr := e_593_1
  linear_combination hr

theorem publicBatchWrapper86_f11505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 11) = a (.wire 57 15) * a (.virt 11036) := by
  have c36909 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36910 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36911 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_2
  simp only [← c36909, ← c36910, ← c36911] at e_593_2
  have hr := e_593_2
  linear_combination hr

theorem publicBatchWrapper86_f11506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 15) = a (.wire 57 15) * a (.virt 11037) := by
  have c36912 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36913 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36914 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_3
  simp only [← c36912, ← c36913, ← c36914] at e_593_3
  have hr := e_593_3
  linear_combination hr

theorem publicBatchWrapper86_f11507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 19) = a (.wire 57 15) * a (.virt 11038) := by
  have c36915 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36916 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36917 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_4
  simp only [← c36915, ← c36916, ← c36917] at e_593_4
  have hr := e_593_4
  linear_combination hr

theorem publicBatchWrapper86_f11508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 23) = a (.wire 57 15) * a (.virt 11039) := by
  have c36918 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36919 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36920 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_5
  simp only [← c36918, ← c36919, ← c36920] at e_593_5
  have hr := e_593_5
  linear_combination hr

theorem publicBatchWrapper86_f11509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 27) = a (.wire 57 15) * a (.virt 11040) := by
  have c36921 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36922 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36923 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_6
  simp only [← c36921, ← c36922, ← c36923] at e_593_6
  have hr := e_593_6
  linear_combination hr

theorem publicBatchWrapper86_f11510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 31) = a (.wire 57 15) * a (.virt 11041) := by
  have c36924 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36925 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36926 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_7
  simp only [← c36924, ← c36925, ← c36926] at e_593_7
  have hr := e_593_7
  linear_combination hr

theorem publicBatchWrapper86_f11511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 35) = a (.wire 57 15) * a (.virt 11042) := by
  have c36927 := (publicBatchWrapper86_copies1153 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36928 := (publicBatchWrapper86_copies1154 a h).1
  have c36929 := (publicBatchWrapper86_copies1154 a h).2.1
  have e_593_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_8
  simp only [← c36927, ← c36928, ← c36929] at e_593_8
  have hr := e_593_8
  linear_combination hr

theorem publicBatchWrapper86_f11512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 39) = a (.wire 57 15) * a (.virt 11043) := by
  have c36930 := (publicBatchWrapper86_copies1154 a h).2.2.1
  have c36931 := (publicBatchWrapper86_copies1154 a h).2.2.2.1
  have c36932 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.1
  have e_593_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_9
  simp only [← c36930, ← c36931, ← c36932] at e_593_9
  have hr := e_593_9
  linear_combination hr

theorem publicBatchWrapper86_f11513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 43) = a (.wire 57 15) * a (.virt 11044) := by
  have c36933 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.1
  have c36934 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.1
  have c36935 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.1
  have e_593_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_10
  simp only [← c36933, ← c36934, ← c36935] at e_593_10
  have hr := e_593_10
  linear_combination hr

theorem publicBatchWrapper86_f11514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 47) = a (.wire 57 15) * a (.virt 11045) := by
  have c36936 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.1
  have c36937 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.1
  have c36938 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_593_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_11
  simp only [← c36936, ← c36937, ← c36938] at e_593_11
  have hr := e_593_11
  linear_combination hr

theorem publicBatchWrapper86_f11515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 51) = a (.wire 57 15) * a (.virt 11046) := by
  have c36939 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c36940 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36941 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_12
  simp only [← c36939, ← c36940, ← c36941] at e_593_12
  have hr := e_593_12
  linear_combination hr

theorem publicBatchWrapper86_f11516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 55) = a (.wire 57 15) * a (.virt 11047) := by
  have c36942 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36943 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36944 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_13
  simp only [← c36942, ← c36943, ← c36944] at e_593_13
  have hr := e_593_13
  linear_combination hr

theorem publicBatchWrapper86_f11517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 59) = a (.wire 57 15) * a (.virt 11048) := by
  have c36945 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36946 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36947 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_14
  simp only [← c36945, ← c36946, ← c36947] at e_593_14
  have hr := e_593_14
  linear_combination hr

theorem publicBatchWrapper86_f11518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 63) = a (.wire 57 15) * a (.virt 11049) := by
  have c36948 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36949 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36950 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_15
  simp only [← c36948, ← c36949, ← c36950] at e_593_15
  have hr := e_593_15
  linear_combination hr

theorem publicBatchWrapper86_f11519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 67) = a (.wire 57 15) * a (.virt 11050) := by
  have c36951 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36952 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36953 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_16
  simp only [← c36951, ← c36952, ← c36953] at e_593_16
  have hr := e_593_16
  linear_combination hr

theorem publicBatchWrapper86_f11520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 71) = a (.wire 57 15) * a (.virt 11051) := by
  have c36954 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36955 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36956 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_593_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_17
  simp only [← c36954, ← c36955, ← c36956] at e_593_17
  have hr := e_593_17
  linear_combination hr

theorem publicBatchWrapper86_f11521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 75) = a (.wire 57 15) * a (.virt 11052) := by
  have c36957 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36958 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36959 := (publicBatchWrapper86_copies1154 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_593_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_18
  simp only [← c36957, ← c36958, ← c36959] at e_593_18
  have hr := e_593_18
  linear_combination hr

theorem publicBatchWrapper86_f11522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 593 79) = a (.wire 57 15) * a (.virt 11053) := by
  have c36960 := (publicBatchWrapper86_copies1155 a h).1
  have c36961 := (publicBatchWrapper86_copies1155 a h).2.1
  have c36962 := (publicBatchWrapper86_copies1155 a h).2.2.1
  have e_593_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row593 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_593_19
  simp only [← c36960, ← c36961, ← c36962] at e_593_19
  have hr := e_593_19
  linear_combination hr

theorem publicBatchWrapper86_f11523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 3) = a (.wire 57 15) * a (.virt 11054) := by
  have c36963 := (publicBatchWrapper86_copies1155 a h).2.2.2.1
  have c36964 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.1
  have c36965 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.1
  have e_594_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_0
  simp only [← c36963, ← c36964, ← c36965] at e_594_0
  have hr := e_594_0
  linear_combination hr

theorem publicBatchWrapper86_f11524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 7) = a (.wire 57 15) * a (.virt 11055) := by
  have c36966 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.1
  have c36967 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.1
  have c36968 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.1
  have e_594_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_1
  simp only [← c36966, ← c36967, ← c36968] at e_594_1
  have hr := e_594_1
  linear_combination hr

theorem publicBatchWrapper86_f11525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 11) = a (.wire 57 15) * a (.virt 11056) := by
  have c36969 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.1
  have c36970 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.1
  have c36971 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_2
  simp only [← c36969, ← c36970, ← c36971] at e_594_2
  have hr := e_594_2
  linear_combination hr

theorem publicBatchWrapper86_f11526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 15) = a (.wire 57 15) * a (.virt 11057) := by
  have c36972 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36973 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36974 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_3
  simp only [← c36972, ← c36973, ← c36974] at e_594_3
  have hr := e_594_3
  linear_combination hr

theorem publicBatchWrapper86_f11527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 19) = a (.wire 57 15) * a (.virt 11058) := by
  have c36975 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36976 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36977 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_4
  simp only [← c36975, ← c36976, ← c36977] at e_594_4
  have hr := e_594_4
  linear_combination hr

theorem publicBatchWrapper86_f11528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 23) = a (.wire 57 15) * a (.virt 11059) := by
  have c36978 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36979 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36980 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_5
  simp only [← c36978, ← c36979, ← c36980] at e_594_5
  have hr := e_594_5
  linear_combination hr

theorem publicBatchWrapper86_f11529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 27) = a (.wire 57 15) * a (.virt 11060) := by
  have c36981 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36982 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36983 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_6
  simp only [← c36981, ← c36982, ← c36983] at e_594_6
  have hr := e_594_6
  linear_combination hr

theorem publicBatchWrapper86_f11530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 31) = a (.wire 57 15) * a (.virt 11061) := by
  have c36984 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36985 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36986 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_7
  simp only [← c36984, ← c36985, ← c36986] at e_594_7
  have hr := e_594_7
  linear_combination hr

theorem publicBatchWrapper86_f11531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 35) = a (.wire 57 15) * a (.virt 11062) := by
  have c36987 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36988 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36989 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_8
  simp only [← c36987, ← c36988, ← c36989] at e_594_8
  have hr := e_594_8
  linear_combination hr

theorem publicBatchWrapper86_f11532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 39) = a (.wire 57 15) * a (.virt 11063) := by
  have c36990 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c36991 := (publicBatchWrapper86_copies1155 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c36992 := (publicBatchWrapper86_copies1156 a h).1
  have e_594_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_9
  simp only [← c36990, ← c36991, ← c36992] at e_594_9
  have hr := e_594_9
  linear_combination hr

theorem publicBatchWrapper86_f11533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 43) = a (.wire 57 15) * a (.virt 11064) := by
  have c36993 := (publicBatchWrapper86_copies1156 a h).2.1
  have c36994 := (publicBatchWrapper86_copies1156 a h).2.2.1
  have c36995 := (publicBatchWrapper86_copies1156 a h).2.2.2.1
  have e_594_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_10
  simp only [← c36993, ← c36994, ← c36995] at e_594_10
  have hr := e_594_10
  linear_combination hr

theorem publicBatchWrapper86_f11534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 47) = a (.wire 57 15) * a (.virt 11065) := by
  have c36996 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.1
  have c36997 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.1
  have c36998 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.1
  have e_594_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_11
  simp only [← c36996, ← c36997, ← c36998] at e_594_11
  have hr := e_594_11
  linear_combination hr

theorem publicBatchWrapper86_f11535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 51) = a (.wire 57 15) * a (.virt 11066) := by
  have c36999 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.1
  have c37000 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.1
  have c37001 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.1
  have e_594_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_12
  simp only [← c36999, ← c37000, ← c37001] at e_594_12
  have hr := e_594_12
  linear_combination hr

theorem publicBatchWrapper86_f11536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 55) = a (.wire 57 15) * a (.virt 11067) := by
  have c37002 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37003 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37004 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_13
  simp only [← c37002, ← c37003, ← c37004] at e_594_13
  have hr := e_594_13
  linear_combination hr

theorem publicBatchWrapper86_f11537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 59) = a (.wire 57 15) * a (.virt 11068) := by
  have c37005 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37006 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37007 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_14
  simp only [← c37005, ← c37006, ← c37007] at e_594_14
  have hr := e_594_14
  linear_combination hr

theorem publicBatchWrapper86_f11538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 63) = a (.wire 57 15) * a (.virt 11069) := by
  have c37008 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37009 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37010 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_15
  simp only [← c37008, ← c37009, ← c37010] at e_594_15
  have hr := e_594_15
  linear_combination hr

theorem publicBatchWrapper86_f11539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 67) = a (.wire 57 15) * a (.virt 11070) := by
  have c37011 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37012 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37013 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_16
  simp only [← c37011, ← c37012, ← c37013] at e_594_16
  have hr := e_594_16
  linear_combination hr

theorem publicBatchWrapper86_f11540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 71) = a (.wire 57 15) * a (.virt 11071) := by
  have c37014 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37015 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37016 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_17
  simp only [← c37014, ← c37015, ← c37016] at e_594_17
  have hr := e_594_17
  linear_combination hr

theorem publicBatchWrapper86_f11541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 75) = a (.wire 57 15) * a (.virt 11072) := by
  have c37017 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37018 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37019 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_18
  simp only [← c37017, ← c37018, ← c37019] at e_594_18
  have hr := e_594_18
  linear_combination hr

theorem publicBatchWrapper86_f11542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 594 79) = a (.wire 57 15) * a (.virt 11073) := by
  have c37020 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37021 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37022 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_594_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row594 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_594_19
  simp only [← c37020, ← c37021, ← c37022] at e_594_19
  have hr := e_594_19
  linear_combination hr

theorem publicBatchWrapper86_f11543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 3) = a (.wire 57 15) * a (.virt 11074) := by
  have c37023 := (publicBatchWrapper86_copies1156 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37024 := (publicBatchWrapper86_copies1157 a h).1
  have c37025 := (publicBatchWrapper86_copies1157 a h).2.1
  have e_595_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_0
  simp only [← c37023, ← c37024, ← c37025] at e_595_0
  have hr := e_595_0
  linear_combination hr

theorem publicBatchWrapper86_f11544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 7) = a (.wire 57 15) * a (.virt 11075) := by
  have c37026 := (publicBatchWrapper86_copies1157 a h).2.2.1
  have c37027 := (publicBatchWrapper86_copies1157 a h).2.2.2.1
  have c37028 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.1
  have e_595_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_1
  simp only [← c37026, ← c37027, ← c37028] at e_595_1
  have hr := e_595_1
  linear_combination hr

theorem publicBatchWrapper86_f11545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 11) = a (.wire 57 15) * a (.virt 11076) := by
  have c37029 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.1
  have c37030 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.1
  have c37031 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.1
  have e_595_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_2
  simp only [← c37029, ← c37030, ← c37031] at e_595_2
  have hr := e_595_2
  linear_combination hr

theorem publicBatchWrapper86_f11546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 15) = a (.wire 57 15) * a (.virt 11077) := by
  have c37032 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.1
  have c37033 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.1
  have c37034 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_595_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_3
  simp only [← c37032, ← c37033, ← c37034] at e_595_3
  have hr := e_595_3
  linear_combination hr

theorem publicBatchWrapper86_f11547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 19) = a (.wire 57 15) * a (.virt 11078) := by
  have c37035 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37036 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37037 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_4
  simp only [← c37035, ← c37036, ← c37037] at e_595_4
  have hr := e_595_4
  linear_combination hr

theorem publicBatchWrapper86_f11548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 23) = a (.wire 57 15) * a (.virt 11079) := by
  have c37038 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37039 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37040 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_5
  simp only [← c37038, ← c37039, ← c37040] at e_595_5
  have hr := e_595_5
  linear_combination hr

theorem publicBatchWrapper86_f11549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 27) = a (.wire 57 15) * a (.virt 11080) := by
  have c37041 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37042 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37043 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_6
  simp only [← c37041, ← c37042, ← c37043] at e_595_6
  have hr := e_595_6
  linear_combination hr

theorem publicBatchWrapper86_f11550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 31) = a (.wire 57 15) * a (.virt 11081) := by
  have c37044 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37045 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37046 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_7
  simp only [← c37044, ← c37045, ← c37046] at e_595_7
  have hr := e_595_7
  linear_combination hr

theorem publicBatchWrapper86_f11551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 35) = a (.wire 57 15) * a (.virt 11082) := by
  have c37047 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37048 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37049 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_8
  simp only [← c37047, ← c37048, ← c37049] at e_595_8
  have hr := e_595_8
  linear_combination hr

theorem publicBatchWrapper86_f11552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 39) = a (.wire 57 15) * a (.virt 11083) := by
  have c37050 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37051 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37052 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_9
  simp only [← c37050, ← c37051, ← c37052] at e_595_9
  have hr := e_595_9
  linear_combination hr

theorem publicBatchWrapper86_f11553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 43) = a (.wire 57 15) * a (.virt 11084) := by
  have c37053 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37054 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37055 := (publicBatchWrapper86_copies1157 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_595_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_10
  simp only [← c37053, ← c37054, ← c37055] at e_595_10
  have hr := e_595_10
  linear_combination hr

theorem publicBatchWrapper86_f11554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 47) = a (.wire 57 15) * a (.virt 11085) := by
  have c37056 := (publicBatchWrapper86_copies1158 a h).1
  have c37057 := (publicBatchWrapper86_copies1158 a h).2.1
  have c37058 := (publicBatchWrapper86_copies1158 a h).2.2.1
  have e_595_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_11
  simp only [← c37056, ← c37057, ← c37058] at e_595_11
  have hr := e_595_11
  linear_combination hr

theorem publicBatchWrapper86_f11555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 51) = a (.wire 57 15) * a (.virt 11086) := by
  have c37059 := (publicBatchWrapper86_copies1158 a h).2.2.2.1
  have c37060 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.1
  have c37061 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.1
  have e_595_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_12
  simp only [← c37059, ← c37060, ← c37061] at e_595_12
  have hr := e_595_12
  linear_combination hr

theorem publicBatchWrapper86_f11556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 55) = a (.wire 57 15) * a (.virt 11087) := by
  have c37062 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.1
  have c37063 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.1
  have c37064 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.1
  have e_595_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_13
  simp only [← c37062, ← c37063, ← c37064] at e_595_13
  have hr := e_595_13
  linear_combination hr

theorem publicBatchWrapper86_f11557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 59) = a (.wire 57 15) * a (.virt 11088) := by
  have c37065 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.1
  have c37066 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37067 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_14
  simp only [← c37065, ← c37066, ← c37067] at e_595_14
  have hr := e_595_14
  linear_combination hr

theorem publicBatchWrapper86_f11558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 63) = a (.wire 57 15) * a (.virt 11089) := by
  have c37068 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37069 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37070 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_15
  simp only [← c37068, ← c37069, ← c37070] at e_595_15
  have hr := e_595_15
  linear_combination hr

theorem publicBatchWrapper86_f11559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 67) = a (.wire 57 15) * a (.virt 11090) := by
  have c37071 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37072 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37073 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_16
  simp only [← c37071, ← c37072, ← c37073] at e_595_16
  have hr := e_595_16
  linear_combination hr

theorem publicBatchWrapper86_f11560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 71) = a (.wire 57 15) * a (.virt 11091) := by
  have c37074 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37075 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37076 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_17
  simp only [← c37074, ← c37075, ← c37076] at e_595_17
  have hr := e_595_17
  linear_combination hr

theorem publicBatchWrapper86_f11561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 75) = a (.wire 57 15) * a (.virt 11092) := by
  have c37077 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37078 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37079 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_18
  simp only [← c37077, ← c37078, ← c37079] at e_595_18
  have hr := e_595_18
  linear_combination hr

theorem publicBatchWrapper86_f11562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 595 79) = a (.wire 57 15) * a (.virt 11093) := by
  have c37080 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37081 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37082 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_595_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row595 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_595_19
  simp only [← c37080, ← c37081, ← c37082] at e_595_19
  have hr := e_595_19
  linear_combination hr

theorem publicBatchWrapper86_f11563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 3) = a (.wire 57 15) * a (.virt 11094) := by
  have c37083 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37084 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37085 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_0
  simp only [← c37083, ← c37084, ← c37085] at e_596_0
  have hr := e_596_0
  linear_combination hr

theorem publicBatchWrapper86_f11564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 7) = a (.wire 57 15) * a (.virt 11095) := by
  have c37086 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37087 := (publicBatchWrapper86_copies1158 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37088 := (publicBatchWrapper86_copies1159 a h).1
  have e_596_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_1
  simp only [← c37086, ← c37087, ← c37088] at e_596_1
  have hr := e_596_1
  linear_combination hr

theorem publicBatchWrapper86_f11565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 11) = a (.wire 57 15) * a (.virt 11096) := by
  have c37089 := (publicBatchWrapper86_copies1159 a h).2.1
  have c37090 := (publicBatchWrapper86_copies1159 a h).2.2.1
  have c37091 := (publicBatchWrapper86_copies1159 a h).2.2.2.1
  have e_596_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_2
  simp only [← c37089, ← c37090, ← c37091] at e_596_2
  have hr := e_596_2
  linear_combination hr

theorem publicBatchWrapper86_f11566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 15) = a (.wire 57 15) * a (.virt 11097) := by
  have c37092 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.1
  have c37093 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.1
  have c37094 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.1
  have e_596_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_3
  simp only [← c37092, ← c37093, ← c37094] at e_596_3
  have hr := e_596_3
  linear_combination hr

theorem publicBatchWrapper86_f11567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 19) = a (.wire 57 15) * a (.virt 11098) := by
  have c37095 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.1
  have c37096 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.1
  have c37097 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.1
  have e_596_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_4
  simp only [← c37095, ← c37096, ← c37097] at e_596_4
  have hr := e_596_4
  linear_combination hr

theorem publicBatchWrapper86_f11568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 23) = a (.wire 57 15) * a (.virt 11099) := by
  have c37098 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37099 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37100 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_5
  simp only [← c37098, ← c37099, ← c37100] at e_596_5
  have hr := e_596_5
  linear_combination hr

theorem publicBatchWrapper86_f11569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 27) = a (.wire 57 15) * a (.virt 11100) := by
  have c37101 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37102 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37103 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_6
  simp only [← c37101, ← c37102, ← c37103] at e_596_6
  have hr := e_596_6
  linear_combination hr

theorem publicBatchWrapper86_f11570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 31) = a (.wire 57 15) * a (.virt 11101) := by
  have c37104 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37105 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37106 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_7
  simp only [← c37104, ← c37105, ← c37106] at e_596_7
  have hr := e_596_7
  linear_combination hr

theorem publicBatchWrapper86_f11571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 35) = a (.wire 57 15) * a (.virt 11102) := by
  have c37107 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37108 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37109 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_8
  simp only [← c37107, ← c37108, ← c37109] at e_596_8
  have hr := e_596_8
  linear_combination hr

theorem publicBatchWrapper86_f11572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 39) = a (.wire 57 15) * a (.virt 11103) := by
  have c37110 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37111 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37112 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_9
  simp only [← c37110, ← c37111, ← c37112] at e_596_9
  have hr := e_596_9
  linear_combination hr

theorem publicBatchWrapper86_f11573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 43) = a (.wire 57 15) * a (.virt 11104) := by
  have c37113 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37114 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37115 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_10
  simp only [← c37113, ← c37114, ← c37115] at e_596_10
  have hr := e_596_10
  linear_combination hr

theorem publicBatchWrapper86_f11574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 47) = a (.wire 57 15) * a (.virt 11105) := by
  have c37116 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37117 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37118 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_11
  simp only [← c37116, ← c37117, ← c37118] at e_596_11
  have hr := e_596_11
  linear_combination hr

theorem publicBatchWrapper86_f11575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 51) = a (.wire 57 15) * a (.virt 11106) := by
  have c37119 := (publicBatchWrapper86_copies1159 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37120 := (publicBatchWrapper86_copies1160 a h).1
  have c37121 := (publicBatchWrapper86_copies1160 a h).2.1
  have e_596_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_12
  simp only [← c37119, ← c37120, ← c37121] at e_596_12
  have hr := e_596_12
  linear_combination hr

theorem publicBatchWrapper86_f11576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 55) = a (.wire 57 15) * a (.virt 11107) := by
  have c37122 := (publicBatchWrapper86_copies1160 a h).2.2.1
  have c37123 := (publicBatchWrapper86_copies1160 a h).2.2.2.1
  have c37124 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.1
  have e_596_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_13
  simp only [← c37122, ← c37123, ← c37124] at e_596_13
  have hr := e_596_13
  linear_combination hr

theorem publicBatchWrapper86_f11577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 59) = a (.wire 57 15) * a (.virt 11108) := by
  have c37125 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.1
  have c37126 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.1
  have c37127 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.1
  have e_596_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_14
  simp only [← c37125, ← c37126, ← c37127] at e_596_14
  have hr := e_596_14
  linear_combination hr

theorem publicBatchWrapper86_f11578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 63) = a (.wire 57 15) * a (.virt 11109) := by
  have c37128 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.1
  have c37129 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.1
  have c37130 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_596_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_15
  simp only [← c37128, ← c37129, ← c37130] at e_596_15
  have hr := e_596_15
  linear_combination hr

theorem publicBatchWrapper86_f11579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 67) = a (.wire 57 15) * a (.virt 11110) := by
  have c37131 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37132 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37133 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_16
  simp only [← c37131, ← c37132, ← c37133] at e_596_16
  have hr := e_596_16
  linear_combination hr

theorem publicBatchWrapper86_f11580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 71) = a (.wire 57 15) * a (.virt 11111) := by
  have c37134 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37135 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37136 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_17
  simp only [← c37134, ← c37135, ← c37136] at e_596_17
  have hr := e_596_17
  linear_combination hr

theorem publicBatchWrapper86_f11581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 75) = a (.wire 57 15) * a (.virt 11112) := by
  have c37137 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37138 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37139 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_18
  simp only [← c37137, ← c37138, ← c37139] at e_596_18
  have hr := e_596_18
  linear_combination hr

theorem publicBatchWrapper86_f11582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 596 79) = a (.wire 57 15) * a (.virt 11113) := by
  have c37140 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37141 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37142 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_596_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row596 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_596_19
  simp only [← c37140, ← c37141, ← c37142] at e_596_19
  have hr := e_596_19
  linear_combination hr

theorem publicBatchWrapper86_f11583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 3) = a (.wire 57 15) * a (.virt 11114) := by
  have c37143 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37144 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37145 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_0
  simp only [← c37143, ← c37144, ← c37145] at e_597_0
  have hr := e_597_0
  linear_combination hr

theorem publicBatchWrapper86_f11584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 7) = a (.wire 57 15) * a (.virt 11115) := by
  have c37146 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37147 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37148 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_1
  simp only [← c37146, ← c37147, ← c37148] at e_597_1
  have hr := e_597_1
  linear_combination hr

theorem publicBatchWrapper86_f11585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 11) = a (.wire 57 15) * a (.virt 11116) := by
  have c37149 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37150 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37151 := (publicBatchWrapper86_copies1160 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_597_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_2
  simp only [← c37149, ← c37150, ← c37151] at e_597_2
  have hr := e_597_2
  linear_combination hr

theorem publicBatchWrapper86_f11586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 15) = a (.wire 57 15) * a (.virt 11117) := by
  have c37152 := (publicBatchWrapper86_copies1161 a h).1
  have c37153 := (publicBatchWrapper86_copies1161 a h).2.1
  have c37154 := (publicBatchWrapper86_copies1161 a h).2.2.1
  have e_597_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_3
  simp only [← c37152, ← c37153, ← c37154] at e_597_3
  have hr := e_597_3
  linear_combination hr

theorem publicBatchWrapper86_f11587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 19) = a (.wire 57 15) * a (.virt 11118) := by
  have c37155 := (publicBatchWrapper86_copies1161 a h).2.2.2.1
  have c37156 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.1
  have c37157 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.1
  have e_597_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_4
  simp only [← c37155, ← c37156, ← c37157] at e_597_4
  have hr := e_597_4
  linear_combination hr

theorem publicBatchWrapper86_f11588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 23) = a (.wire 57 15) * a (.virt 11119) := by
  have c37158 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.1
  have c37159 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.1
  have c37160 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.1
  have e_597_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_5
  simp only [← c37158, ← c37159, ← c37160] at e_597_5
  have hr := e_597_5
  linear_combination hr

theorem publicBatchWrapper86_f11589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 27) = a (.wire 57 15) * a (.virt 11120) := by
  have c37161 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.1
  have c37162 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37163 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_6
  simp only [← c37161, ← c37162, ← c37163] at e_597_6
  have hr := e_597_6
  linear_combination hr

theorem publicBatchWrapper86_f11590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 31) = a (.wire 57 15) * a (.virt 11121) := by
  have c37164 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37165 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37166 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_7
  simp only [← c37164, ← c37165, ← c37166] at e_597_7
  have hr := e_597_7
  linear_combination hr

theorem publicBatchWrapper86_f11591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 35) = a (.wire 57 15) * a (.virt 11122) := by
  have c37167 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37168 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37169 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_8
  simp only [← c37167, ← c37168, ← c37169] at e_597_8
  have hr := e_597_8
  linear_combination hr

theorem publicBatchWrapper86_f11592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 39) = a (.wire 57 15) * a (.virt 11123) := by
  have c37170 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37171 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37172 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_9
  simp only [← c37170, ← c37171, ← c37172] at e_597_9
  have hr := e_597_9
  linear_combination hr

theorem publicBatchWrapper86_f11593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 43) = a (.wire 57 15) * a (.virt 11124) := by
  have c37173 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37174 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37175 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_10
  simp only [← c37173, ← c37174, ← c37175] at e_597_10
  have hr := e_597_10
  linear_combination hr

theorem publicBatchWrapper86_f11594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 47) = a (.wire 57 15) * a (.virt 11125) := by
  have c37176 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37177 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37178 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_11
  simp only [← c37176, ← c37177, ← c37178] at e_597_11
  have hr := e_597_11
  linear_combination hr

theorem publicBatchWrapper86_f11595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 51) = a (.wire 57 15) * a (.virt 11126) := by
  have c37179 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37180 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37181 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_12
  simp only [← c37179, ← c37180, ← c37181] at e_597_12
  have hr := e_597_12
  linear_combination hr

theorem publicBatchWrapper86_f11596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 55) = a (.wire 57 15) * a (.virt 11127) := by
  have c37182 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37183 := (publicBatchWrapper86_copies1161 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37184 := (publicBatchWrapper86_copies1162 a h).1
  have e_597_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_13
  simp only [← c37182, ← c37183, ← c37184] at e_597_13
  have hr := e_597_13
  linear_combination hr

theorem publicBatchWrapper86_f11597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 59) = a (.wire 57 15) * a (.virt 11128) := by
  have c37185 := (publicBatchWrapper86_copies1162 a h).2.1
  have c37186 := (publicBatchWrapper86_copies1162 a h).2.2.1
  have c37187 := (publicBatchWrapper86_copies1162 a h).2.2.2.1
  have e_597_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_14
  simp only [← c37185, ← c37186, ← c37187] at e_597_14
  have hr := e_597_14
  linear_combination hr

theorem publicBatchWrapper86_f11598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 63) = a (.wire 57 15) * a (.virt 11129) := by
  have c37188 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.1
  have c37189 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.1
  have c37190 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.1
  have e_597_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_15
  simp only [← c37188, ← c37189, ← c37190] at e_597_15
  have hr := e_597_15
  linear_combination hr

theorem publicBatchWrapper86_f11599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 67) = a (.wire 57 15) * a (.virt 11130) := by
  have c37191 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.1
  have c37192 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.1
  have c37193 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.1
  have e_597_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_16
  simp only [← c37191, ← c37192, ← c37193] at e_597_16
  have hr := e_597_16
  linear_combination hr

theorem publicBatchWrapper86_f11600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 71) = a (.wire 57 15) * a (.virt 11131) := by
  have c37194 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37195 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37196 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_17
  simp only [← c37194, ← c37195, ← c37196] at e_597_17
  have hr := e_597_17
  linear_combination hr

theorem publicBatchWrapper86_f11601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 75) = a (.wire 57 15) * a (.virt 11132) := by
  have c37197 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37198 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37199 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_18
  simp only [← c37197, ← c37198, ← c37199] at e_597_18
  have hr := e_597_18
  linear_combination hr

theorem publicBatchWrapper86_f11602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 597 79) = a (.wire 57 15) * a (.virt 11133) := by
  have c37200 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37201 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37202 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_597_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row597 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_597_19
  simp only [← c37200, ← c37201, ← c37202] at e_597_19
  have hr := e_597_19
  linear_combination hr

theorem publicBatchWrapper86_f11603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 3) = a (.wire 57 15) * a (.virt 11134) := by
  have c37203 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37204 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37205 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_0
  simp only [← c37203, ← c37204, ← c37205] at e_598_0
  have hr := e_598_0
  linear_combination hr

theorem publicBatchWrapper86_f11604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 7) = a (.wire 57 15) * a (.virt 11135) := by
  have c37206 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37207 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37208 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_1
  simp only [← c37206, ← c37207, ← c37208] at e_598_1
  have hr := e_598_1
  linear_combination hr

theorem publicBatchWrapper86_f11605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 11) = a (.wire 57 15) * a (.virt 11136) := by
  have c37209 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37210 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37211 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_2
  simp only [← c37209, ← c37210, ← c37211] at e_598_2
  have hr := e_598_2
  linear_combination hr

theorem publicBatchWrapper86_f11606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 15) = a (.wire 57 15) * a (.virt 11137) := by
  have c37212 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37213 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37214 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_3
  simp only [← c37212, ← c37213, ← c37214] at e_598_3
  have hr := e_598_3
  linear_combination hr

theorem publicBatchWrapper86_f11607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 19) = a (.wire 57 15) * a (.virt 11138) := by
  have c37215 := (publicBatchWrapper86_copies1162 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37216 := (publicBatchWrapper86_copies1163 a h).1
  have c37217 := (publicBatchWrapper86_copies1163 a h).2.1
  have e_598_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_4
  simp only [← c37215, ← c37216, ← c37217] at e_598_4
  have hr := e_598_4
  linear_combination hr

theorem publicBatchWrapper86_f11608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 23) = a (.wire 57 15) * a (.virt 11139) := by
  have c37218 := (publicBatchWrapper86_copies1163 a h).2.2.1
  have c37219 := (publicBatchWrapper86_copies1163 a h).2.2.2.1
  have c37220 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.1
  have e_598_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_5
  simp only [← c37218, ← c37219, ← c37220] at e_598_5
  have hr := e_598_5
  linear_combination hr

theorem publicBatchWrapper86_f11609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 27) = a (.wire 57 15) * a (.virt 11140) := by
  have c37221 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.1
  have c37222 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.1
  have c37223 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.1
  have e_598_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_6
  simp only [← c37221, ← c37222, ← c37223] at e_598_6
  have hr := e_598_6
  linear_combination hr

theorem publicBatchWrapper86_f11610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 31) = a (.wire 57 15) * a (.virt 11141) := by
  have c37224 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.1
  have c37225 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.1
  have c37226 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_598_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_7
  simp only [← c37224, ← c37225, ← c37226] at e_598_7
  have hr := e_598_7
  linear_combination hr

theorem publicBatchWrapper86_f11611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 35) = a (.wire 57 15) * a (.virt 11142) := by
  have c37227 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37228 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37229 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_8
  simp only [← c37227, ← c37228, ← c37229] at e_598_8
  have hr := e_598_8
  linear_combination hr

theorem publicBatchWrapper86_f11612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 39) = a (.wire 57 15) * a (.virt 11143) := by
  have c37230 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37231 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37232 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_9
  simp only [← c37230, ← c37231, ← c37232] at e_598_9
  have hr := e_598_9
  linear_combination hr

theorem publicBatchWrapper86_f11613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 43) = a (.wire 57 15) * a (.virt 11144) := by
  have c37233 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37234 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37235 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_10
  simp only [← c37233, ← c37234, ← c37235] at e_598_10
  have hr := e_598_10
  linear_combination hr

theorem publicBatchWrapper86_f11614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 47) = a (.wire 57 15) * a (.virt 11145) := by
  have c37236 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37237 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37238 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_11
  simp only [← c37236, ← c37237, ← c37238] at e_598_11
  have hr := e_598_11
  linear_combination hr

theorem publicBatchWrapper86_f11615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 51) = a (.wire 57 15) * a (.virt 11146) := by
  have c37239 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37240 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37241 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_12
  simp only [← c37239, ← c37240, ← c37241] at e_598_12
  have hr := e_598_12
  linear_combination hr

theorem publicBatchWrapper86_f11616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 55) = a (.wire 57 15) * a (.virt 11147) := by
  have c37242 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37243 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37244 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_13
  simp only [← c37242, ← c37243, ← c37244] at e_598_13
  have hr := e_598_13
  linear_combination hr

theorem publicBatchWrapper86_f11617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 59) = a (.wire 57 15) * a (.virt 11148) := by
  have c37245 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37246 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37247 := (publicBatchWrapper86_copies1163 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_598_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_14
  simp only [← c37245, ← c37246, ← c37247] at e_598_14
  have hr := e_598_14
  linear_combination hr

theorem publicBatchWrapper86_f11618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 63) = a (.wire 57 15) * a (.virt 11149) := by
  have c37248 := (publicBatchWrapper86_copies1164 a h).1
  have c37249 := (publicBatchWrapper86_copies1164 a h).2.1
  have c37250 := (publicBatchWrapper86_copies1164 a h).2.2.1
  have e_598_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_15
  simp only [← c37248, ← c37249, ← c37250] at e_598_15
  have hr := e_598_15
  linear_combination hr

theorem publicBatchWrapper86_f11619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 67) = a (.wire 57 15) * a (.virt 11150) := by
  have c37251 := (publicBatchWrapper86_copies1164 a h).2.2.2.1
  have c37252 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.1
  have c37253 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.1
  have e_598_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_16
  simp only [← c37251, ← c37252, ← c37253] at e_598_16
  have hr := e_598_16
  linear_combination hr

theorem publicBatchWrapper86_f11620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 71) = a (.wire 57 15) * a (.virt 11151) := by
  have c37254 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.1
  have c37255 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.1
  have c37256 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.1
  have e_598_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_17
  simp only [← c37254, ← c37255, ← c37256] at e_598_17
  have hr := e_598_17
  linear_combination hr

theorem publicBatchWrapper86_f11621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 75) = a (.wire 57 15) * a (.virt 11152) := by
  have c37257 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.1
  have c37258 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37259 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_18
  simp only [← c37257, ← c37258, ← c37259] at e_598_18
  have hr := e_598_18
  linear_combination hr

theorem publicBatchWrapper86_f11622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 598 79) = a (.wire 57 15) * a (.virt 11153) := by
  have c37260 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37261 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37262 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_598_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row598 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_598_19
  simp only [← c37260, ← c37261, ← c37262] at e_598_19
  have hr := e_598_19
  linear_combination hr

theorem publicBatchWrapper86_f11623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 3) = a (.wire 57 15) * a (.virt 11154) := by
  have c37263 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37264 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37265 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_0
  simp only [← c37263, ← c37264, ← c37265] at e_599_0
  have hr := e_599_0
  linear_combination hr

theorem publicBatchWrapper86_f11624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 7) = a (.wire 57 15) * a (.virt 11155) := by
  have c37266 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37267 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37268 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_1
  simp only [← c37266, ← c37267, ← c37268] at e_599_1
  have hr := e_599_1
  linear_combination hr

theorem publicBatchWrapper86_f11625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 11) = a (.wire 57 15) * a (.virt 11156) := by
  have c37269 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37270 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37271 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_2
  simp only [← c37269, ← c37270, ← c37271] at e_599_2
  have hr := e_599_2
  linear_combination hr

theorem publicBatchWrapper86_f11626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 15) = a (.wire 57 15) * a (.virt 11157) := by
  have c37272 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37273 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37274 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_3
  simp only [← c37272, ← c37273, ← c37274] at e_599_3
  have hr := e_599_3
  linear_combination hr

theorem publicBatchWrapper86_f11627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 19) = a (.wire 57 15) * a (.virt 11158) := by
  have c37275 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37276 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37277 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_4
  simp only [← c37275, ← c37276, ← c37277] at e_599_4
  have hr := e_599_4
  linear_combination hr

theorem publicBatchWrapper86_f11628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 23) = a (.wire 57 15) * a (.virt 11159) := by
  have c37278 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37279 := (publicBatchWrapper86_copies1164 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37280 := (publicBatchWrapper86_copies1165 a h).1
  have e_599_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_5
  simp only [← c37278, ← c37279, ← c37280] at e_599_5
  have hr := e_599_5
  linear_combination hr

theorem publicBatchWrapper86_f11629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 27) = a (.wire 57 15) * a (.virt 11160) := by
  have c37281 := (publicBatchWrapper86_copies1165 a h).2.1
  have c37282 := (publicBatchWrapper86_copies1165 a h).2.2.1
  have c37283 := (publicBatchWrapper86_copies1165 a h).2.2.2.1
  have e_599_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_6
  simp only [← c37281, ← c37282, ← c37283] at e_599_6
  have hr := e_599_6
  linear_combination hr

theorem publicBatchWrapper86_f11630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 31) = a (.wire 57 15) * a (.virt 11161) := by
  have c37284 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.1
  have c37285 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.1
  have c37286 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.1
  have e_599_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_7
  simp only [← c37284, ← c37285, ← c37286] at e_599_7
  have hr := e_599_7
  linear_combination hr

theorem publicBatchWrapper86_f11631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 35) = a (.wire 57 15) * a (.virt 11162) := by
  have c37287 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.1
  have c37288 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.1
  have c37289 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.1
  have e_599_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_8
  simp only [← c37287, ← c37288, ← c37289] at e_599_8
  have hr := e_599_8
  linear_combination hr

theorem publicBatchWrapper86_f11632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 39) = a (.wire 57 15) * a (.virt 11163) := by
  have c37290 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37291 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37292 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_9
  simp only [← c37290, ← c37291, ← c37292] at e_599_9
  have hr := e_599_9
  linear_combination hr

theorem publicBatchWrapper86_f11633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 43) = a (.wire 57 15) * a (.virt 11164) := by
  have c37293 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37294 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37295 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_10
  simp only [← c37293, ← c37294, ← c37295] at e_599_10
  have hr := e_599_10
  linear_combination hr

theorem publicBatchWrapper86_f11634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 47) = a (.wire 57 15) * a (.virt 11165) := by
  have c37296 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37297 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37298 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_11
  simp only [← c37296, ← c37297, ← c37298] at e_599_11
  have hr := e_599_11
  linear_combination hr

theorem publicBatchWrapper86_f11635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 51) = a (.wire 57 15) * a (.virt 11166) := by
  have c37299 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37300 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37301 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_12
  simp only [← c37299, ← c37300, ← c37301] at e_599_12
  have hr := e_599_12
  linear_combination hr

theorem publicBatchWrapper86_f11636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 55) = a (.wire 57 15) * a (.virt 11167) := by
  have c37302 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37303 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37304 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_13
  simp only [← c37302, ← c37303, ← c37304] at e_599_13
  have hr := e_599_13
  linear_combination hr

theorem publicBatchWrapper86_f11637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 59) = a (.wire 57 15) * a (.virt 11168) := by
  have c37305 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37306 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37307 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_14
  simp only [← c37305, ← c37306, ← c37307] at e_599_14
  have hr := e_599_14
  linear_combination hr

theorem publicBatchWrapper86_f11638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 63) = a (.wire 57 15) * a (.virt 11169) := by
  have c37308 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37309 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37310 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_599_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_15
  simp only [← c37308, ← c37309, ← c37310] at e_599_15
  have hr := e_599_15
  linear_combination hr

theorem publicBatchWrapper86_f11639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 67) = a (.wire 57 51) * a (.virt 11210) := by
  have c37311 := (publicBatchWrapper86_copies1165 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37312 := (publicBatchWrapper86_copies1166 a h).1
  have c37313 := (publicBatchWrapper86_copies1166 a h).2.1
  have e_599_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_16
  simp only [← c37311, ← c37312, ← c37313] at e_599_16
  have hr := e_599_16
  linear_combination hr

theorem publicBatchWrapper86_f11640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 71) = a (.wire 57 51) * a (.virt 11211) := by
  have c37314 := (publicBatchWrapper86_copies1166 a h).2.2.1
  have c37315 := (publicBatchWrapper86_copies1166 a h).2.2.2.1
  have c37316 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.1
  have e_599_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_17
  simp only [← c37314, ← c37315, ← c37316] at e_599_17
  have hr := e_599_17
  linear_combination hr

theorem publicBatchWrapper86_f11641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 75) = a (.wire 57 51) * a (.virt 11212) := by
  have c37317 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.1
  have c37318 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.1
  have c37319 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.1
  have e_599_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_18
  simp only [← c37317, ← c37318, ← c37319] at e_599_18
  have hr := e_599_18
  linear_combination hr

theorem publicBatchWrapper86_f11642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 599 79) = a (.wire 57 51) * a (.virt 11213) := by
  have c37320 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.1
  have c37321 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.1
  have c37322 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_599_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row599 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_599_19
  simp only [← c37320, ← c37321, ← c37322] at e_599_19
  have hr := e_599_19
  linear_combination hr

theorem publicBatchWrapper86_f11643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 3) = a (.wire 57 51) * a (.virt 11214) := by
  have c37323 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37324 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37325 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_0
  simp only [← c37323, ← c37324, ← c37325] at e_600_0
  have hr := e_600_0
  linear_combination hr

theorem publicBatchWrapper86_f11644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 7) = a (.wire 57 51) * a (.virt 11215) := by
  have c37326 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37327 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37328 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_1
  simp only [← c37326, ← c37327, ← c37328] at e_600_1
  have hr := e_600_1
  linear_combination hr

theorem publicBatchWrapper86_f11645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 11) = a (.wire 57 51) * a (.virt 11216) := by
  have c37329 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37330 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37331 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_2
  simp only [← c37329, ← c37330, ← c37331] at e_600_2
  have hr := e_600_2
  linear_combination hr

theorem publicBatchWrapper86_f11646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 15) = a (.wire 57 51) * a (.virt 11217) := by
  have c37332 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37333 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37334 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_3
  simp only [← c37332, ← c37333, ← c37334] at e_600_3
  have hr := e_600_3
  linear_combination hr

theorem publicBatchWrapper86_f11647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 19) = a (.wire 57 51) * a (.virt 11218) := by
  have c37335 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37336 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37337 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_4
  simp only [← c37335, ← c37336, ← c37337] at e_600_4
  have hr := e_600_4
  linear_combination hr

theorem publicBatchWrapper86_f11648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 23) = a (.wire 57 51) * a (.virt 11219) := by
  have c37338 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37339 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37340 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_5
  simp only [← c37338, ← c37339, ← c37340] at e_600_5
  have hr := e_600_5
  linear_combination hr

theorem publicBatchWrapper86_f11649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 27) = a (.wire 57 51) * a (.virt 11220) := by
  have c37341 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37342 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37343 := (publicBatchWrapper86_copies1166 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_600_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_6
  simp only [← c37341, ← c37342, ← c37343] at e_600_6
  have hr := e_600_6
  linear_combination hr

theorem publicBatchWrapper86_f11650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 31) = a (.wire 57 51) * a (.virt 11221) := by
  have c37344 := (publicBatchWrapper86_copies1167 a h).1
  have c37345 := (publicBatchWrapper86_copies1167 a h).2.1
  have c37346 := (publicBatchWrapper86_copies1167 a h).2.2.1
  have e_600_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_7
  simp only [← c37344, ← c37345, ← c37346] at e_600_7
  have hr := e_600_7
  linear_combination hr

theorem publicBatchWrapper86_f11651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 35) = a (.wire 57 51) * a (.virt 11222) := by
  have c37347 := (publicBatchWrapper86_copies1167 a h).2.2.2.1
  have c37348 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.1
  have c37349 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.1
  have e_600_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_8
  simp only [← c37347, ← c37348, ← c37349] at e_600_8
  have hr := e_600_8
  linear_combination hr

theorem publicBatchWrapper86_f11652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 39) = a (.wire 57 51) * a (.virt 11223) := by
  have c37350 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.1
  have c37351 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.1
  have c37352 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.1
  have e_600_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_9
  simp only [← c37350, ← c37351, ← c37352] at e_600_9
  have hr := e_600_9
  linear_combination hr

theorem publicBatchWrapper86_f11653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 43) = a (.wire 57 51) * a (.virt 11224) := by
  have c37353 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.1
  have c37354 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37355 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_10
  simp only [← c37353, ← c37354, ← c37355] at e_600_10
  have hr := e_600_10
  linear_combination hr

theorem publicBatchWrapper86_f11654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 47) = a (.wire 57 51) * a (.virt 11225) := by
  have c37356 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37357 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37358 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_11
  simp only [← c37356, ← c37357, ← c37358] at e_600_11
  have hr := e_600_11
  linear_combination hr

theorem publicBatchWrapper86_f11655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 51) = a (.wire 57 51) * a (.virt 11226) := by
  have c37359 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37360 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37361 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_12
  simp only [← c37359, ← c37360, ← c37361] at e_600_12
  have hr := e_600_12
  linear_combination hr

theorem publicBatchWrapper86_f11656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 55) = a (.wire 57 51) * a (.virt 11227) := by
  have c37362 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37363 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37364 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_13
  simp only [← c37362, ← c37363, ← c37364] at e_600_13
  have hr := e_600_13
  linear_combination hr

theorem publicBatchWrapper86_f11657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 59) = a (.wire 57 51) * a (.virt 11228) := by
  have c37365 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37366 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37367 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_14
  simp only [← c37365, ← c37366, ← c37367] at e_600_14
  have hr := e_600_14
  linear_combination hr

theorem publicBatchWrapper86_f11658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 63) = a (.wire 57 51) * a (.virt 11229) := by
  have c37368 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37369 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37370 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_15
  simp only [← c37368, ← c37369, ← c37370] at e_600_15
  have hr := e_600_15
  linear_combination hr

theorem publicBatchWrapper86_f11659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 67) = a (.wire 57 51) * a (.virt 11230) := by
  have c37371 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37372 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37373 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_600_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_16
  simp only [← c37371, ← c37372, ← c37373] at e_600_16
  have hr := e_600_16
  linear_combination hr

theorem publicBatchWrapper86_f11660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 71) = a (.wire 57 51) * a (.virt 11231) := by
  have c37374 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37375 := (publicBatchWrapper86_copies1167 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37376 := (publicBatchWrapper86_copies1168 a h).1
  have e_600_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_17
  simp only [← c37374, ← c37375, ← c37376] at e_600_17
  have hr := e_600_17
  linear_combination hr

theorem publicBatchWrapper86_f11661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 75) = a (.wire 57 51) * a (.virt 11232) := by
  have c37377 := (publicBatchWrapper86_copies1168 a h).2.1
  have c37378 := (publicBatchWrapper86_copies1168 a h).2.2.1
  have c37379 := (publicBatchWrapper86_copies1168 a h).2.2.2.1
  have e_600_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_18
  simp only [← c37377, ← c37378, ← c37379] at e_600_18
  have hr := e_600_18
  linear_combination hr

theorem publicBatchWrapper86_f11662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 600 79) = a (.wire 57 51) * a (.virt 11233) := by
  have c37380 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.1
  have c37381 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.1
  have c37382 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.1
  have e_600_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row600 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_600_19
  simp only [← c37380, ← c37381, ← c37382] at e_600_19
  have hr := e_600_19
  linear_combination hr

theorem publicBatchWrapper86_f11663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 3) = a (.wire 57 51) * a (.virt 11234) := by
  have c37383 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.1
  have c37384 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.1
  have c37385 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.1
  have e_601_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_0
  simp only [← c37383, ← c37384, ← c37385] at e_601_0
  have hr := e_601_0
  linear_combination hr

theorem publicBatchWrapper86_f11664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 7) = a (.wire 57 51) * a (.virt 11235) := by
  have c37386 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37387 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37388 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_1
  simp only [← c37386, ← c37387, ← c37388] at e_601_1
  have hr := e_601_1
  linear_combination hr

theorem publicBatchWrapper86_f11665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 11) = a (.wire 57 51) * a (.virt 11236) := by
  have c37389 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37390 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37391 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_2
  simp only [← c37389, ← c37390, ← c37391] at e_601_2
  have hr := e_601_2
  linear_combination hr

theorem publicBatchWrapper86_f11666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 15) = a (.wire 57 51) * a (.virt 11237) := by
  have c37392 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37393 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37394 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_3
  simp only [← c37392, ← c37393, ← c37394] at e_601_3
  have hr := e_601_3
  linear_combination hr

theorem publicBatchWrapper86_f11667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 19) = a (.wire 57 51) * a (.virt 11238) := by
  have c37395 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37396 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37397 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_4
  simp only [← c37395, ← c37396, ← c37397] at e_601_4
  have hr := e_601_4
  linear_combination hr

theorem publicBatchWrapper86_f11668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 23) = a (.wire 57 51) * a (.virt 11239) := by
  have c37398 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37399 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37400 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_5
  simp only [← c37398, ← c37399, ← c37400] at e_601_5
  have hr := e_601_5
  linear_combination hr

theorem publicBatchWrapper86_f11669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 27) = a (.wire 57 51) * a (.virt 11240) := by
  have c37401 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37402 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37403 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_6
  simp only [← c37401, ← c37402, ← c37403] at e_601_6
  have hr := e_601_6
  linear_combination hr

theorem publicBatchWrapper86_f11670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 31) = a (.wire 57 51) * a (.virt 11241) := by
  have c37404 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37405 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37406 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_7
  simp only [← c37404, ← c37405, ← c37406] at e_601_7
  have hr := e_601_7
  linear_combination hr

theorem publicBatchWrapper86_f11671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 35) = a (.wire 57 51) * a (.virt 11242) := by
  have c37407 := (publicBatchWrapper86_copies1168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37408 := (publicBatchWrapper86_copies1169 a h).1
  have c37409 := (publicBatchWrapper86_copies1169 a h).2.1
  have e_601_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_8
  simp only [← c37407, ← c37408, ← c37409] at e_601_8
  have hr := e_601_8
  linear_combination hr

theorem publicBatchWrapper86_f11672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 39) = a (.wire 57 51) * a (.virt 11243) := by
  have c37410 := (publicBatchWrapper86_copies1169 a h).2.2.1
  have c37411 := (publicBatchWrapper86_copies1169 a h).2.2.2.1
  have c37412 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.1
  have e_601_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_9
  simp only [← c37410, ← c37411, ← c37412] at e_601_9
  have hr := e_601_9
  linear_combination hr

theorem publicBatchWrapper86_f11673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 43) = a (.wire 57 51) * a (.virt 11244) := by
  have c37413 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.1
  have c37414 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.1
  have c37415 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.1
  have e_601_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_10
  simp only [← c37413, ← c37414, ← c37415] at e_601_10
  have hr := e_601_10
  linear_combination hr

theorem publicBatchWrapper86_f11674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 47) = a (.wire 57 51) * a (.virt 11245) := by
  have c37416 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.1
  have c37417 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.1
  have c37418 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_601_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_11
  simp only [← c37416, ← c37417, ← c37418] at e_601_11
  have hr := e_601_11
  linear_combination hr

theorem publicBatchWrapper86_f11675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 51) = a (.wire 57 51) * a (.virt 11246) := by
  have c37419 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37420 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37421 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_12
  simp only [← c37419, ← c37420, ← c37421] at e_601_12
  have hr := e_601_12
  linear_combination hr

theorem publicBatchWrapper86_f11676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 55) = a (.wire 57 51) * a (.virt 11247) := by
  have c37422 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37423 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37424 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_13
  simp only [← c37422, ← c37423, ← c37424] at e_601_13
  have hr := e_601_13
  linear_combination hr

theorem publicBatchWrapper86_f11677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 59) = a (.wire 57 51) * a (.virt 11248) := by
  have c37425 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37426 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37427 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_14
  simp only [← c37425, ← c37426, ← c37427] at e_601_14
  have hr := e_601_14
  linear_combination hr

theorem publicBatchWrapper86_f11678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 63) = a (.wire 57 51) * a (.virt 11249) := by
  have c37428 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37429 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37430 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_15
  simp only [← c37428, ← c37429, ← c37430] at e_601_15
  have hr := e_601_15
  linear_combination hr

theorem publicBatchWrapper86_f11679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 67) = a (.wire 57 51) * a (.virt 11250) := by
  have c37431 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37432 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37433 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_16
  simp only [← c37431, ← c37432, ← c37433] at e_601_16
  have hr := e_601_16
  linear_combination hr

theorem publicBatchWrapper86_f11680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 71) = a (.wire 57 51) * a (.virt 11251) := by
  have c37434 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37435 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37436 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_601_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_17
  simp only [← c37434, ← c37435, ← c37436] at e_601_17
  have hr := e_601_17
  linear_combination hr

theorem publicBatchWrapper86_f11681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 75) = a (.wire 57 51) * a (.virt 11252) := by
  have c37437 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37438 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37439 := (publicBatchWrapper86_copies1169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_601_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_18
  simp only [← c37437, ← c37438, ← c37439] at e_601_18
  have hr := e_601_18
  linear_combination hr

theorem publicBatchWrapper86_f11682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 601 79) = a (.wire 57 51) * a (.virt 11253) := by
  have c37440 := (publicBatchWrapper86_copies1170 a h).1
  have c37441 := (publicBatchWrapper86_copies1170 a h).2.1
  have c37442 := (publicBatchWrapper86_copies1170 a h).2.2.1
  have e_601_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row601 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_601_19
  simp only [← c37440, ← c37441, ← c37442] at e_601_19
  have hr := e_601_19
  linear_combination hr

theorem publicBatchWrapper86_f11683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 3) = a (.wire 57 51) * a (.virt 11254) := by
  have c37443 := (publicBatchWrapper86_copies1170 a h).2.2.2.1
  have c37444 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.1
  have c37445 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.1
  have e_602_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_0
  simp only [← c37443, ← c37444, ← c37445] at e_602_0
  have hr := e_602_0
  linear_combination hr

theorem publicBatchWrapper86_f11684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 7) = a (.wire 57 51) * a (.virt 11255) := by
  have c37446 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.1
  have c37447 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.1
  have c37448 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.1
  have e_602_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_1
  simp only [← c37446, ← c37447, ← c37448] at e_602_1
  have hr := e_602_1
  linear_combination hr

theorem publicBatchWrapper86_f11685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 11) = a (.wire 57 51) * a (.virt 11256) := by
  have c37449 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.1
  have c37450 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37451 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_2
  simp only [← c37449, ← c37450, ← c37451] at e_602_2
  have hr := e_602_2
  linear_combination hr

theorem publicBatchWrapper86_f11686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 15) = a (.wire 57 51) * a (.virt 11257) := by
  have c37452 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37453 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37454 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_3
  simp only [← c37452, ← c37453, ← c37454] at e_602_3
  have hr := e_602_3
  linear_combination hr

theorem publicBatchWrapper86_f11687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 19) = a (.wire 57 51) * a (.virt 11258) := by
  have c37455 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37456 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37457 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_4
  simp only [← c37455, ← c37456, ← c37457] at e_602_4
  have hr := e_602_4
  linear_combination hr

theorem publicBatchWrapper86_f11688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 23) = a (.wire 57 51) * a (.virt 11259) := by
  have c37458 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37459 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37460 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_5
  simp only [← c37458, ← c37459, ← c37460] at e_602_5
  have hr := e_602_5
  linear_combination hr

theorem publicBatchWrapper86_f11689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 27) = a (.wire 57 51) * a (.virt 11260) := by
  have c37461 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37462 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37463 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_6
  simp only [← c37461, ← c37462, ← c37463] at e_602_6
  have hr := e_602_6
  linear_combination hr

theorem publicBatchWrapper86_f11690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 31) = a (.wire 57 51) * a (.virt 11261) := by
  have c37464 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37465 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37466 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_7
  simp only [← c37464, ← c37465, ← c37466] at e_602_7
  have hr := e_602_7
  linear_combination hr

theorem publicBatchWrapper86_f11691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 35) = a (.wire 57 51) * a (.virt 11262) := by
  have c37467 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37468 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37469 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_8
  simp only [← c37467, ← c37468, ← c37469] at e_602_8
  have hr := e_602_8
  linear_combination hr

theorem publicBatchWrapper86_f11692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 39) = a (.wire 57 51) * a (.virt 11263) := by
  have c37470 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37471 := (publicBatchWrapper86_copies1170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37472 := (publicBatchWrapper86_copies1171 a h).1
  have e_602_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_9
  simp only [← c37470, ← c37471, ← c37472] at e_602_9
  have hr := e_602_9
  linear_combination hr

theorem publicBatchWrapper86_f11693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 43) = a (.wire 57 51) * a (.virt 11264) := by
  have c37473 := (publicBatchWrapper86_copies1171 a h).2.1
  have c37474 := (publicBatchWrapper86_copies1171 a h).2.2.1
  have c37475 := (publicBatchWrapper86_copies1171 a h).2.2.2.1
  have e_602_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_10
  simp only [← c37473, ← c37474, ← c37475] at e_602_10
  have hr := e_602_10
  linear_combination hr

theorem publicBatchWrapper86_f11694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 47) = a (.wire 57 51) * a (.virt 11265) := by
  have c37476 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.1
  have c37477 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.1
  have c37478 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.1
  have e_602_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_11
  simp only [← c37476, ← c37477, ← c37478] at e_602_11
  have hr := e_602_11
  linear_combination hr

theorem publicBatchWrapper86_f11695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 51) = a (.wire 57 51) * a (.virt 11266) := by
  have c37479 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.1
  have c37480 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.1
  have c37481 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.1
  have e_602_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_12
  simp only [← c37479, ← c37480, ← c37481] at e_602_12
  have hr := e_602_12
  linear_combination hr

theorem publicBatchWrapper86_f11696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 55) = a (.wire 57 51) * a (.virt 11267) := by
  have c37482 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.1
  have c37483 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37484 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_13
  simp only [← c37482, ← c37483, ← c37484] at e_602_13
  have hr := e_602_13
  linear_combination hr

theorem publicBatchWrapper86_f11697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 59) = a (.wire 57 51) * a (.virt 11268) := by
  have c37485 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37486 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37487 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_14
  simp only [← c37485, ← c37486, ← c37487] at e_602_14
  have hr := e_602_14
  linear_combination hr

theorem publicBatchWrapper86_f11698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 63) = a (.wire 57 51) * a (.virt 11269) := by
  have c37488 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37489 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37490 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_15
  simp only [← c37488, ← c37489, ← c37490] at e_602_15
  have hr := e_602_15
  linear_combination hr

theorem publicBatchWrapper86_f11699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 67) = a (.wire 57 51) * a (.virt 11270) := by
  have c37491 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37492 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37493 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_16
  simp only [← c37491, ← c37492, ← c37493] at e_602_16
  have hr := e_602_16
  linear_combination hr

theorem publicBatchWrapper86_f11700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 71) = a (.wire 57 51) * a (.virt 11271) := by
  have c37494 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37495 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37496 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_17
  simp only [← c37494, ← c37495, ← c37496] at e_602_17
  have hr := e_602_17
  linear_combination hr

theorem publicBatchWrapper86_f11701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 75) = a (.wire 57 51) * a (.virt 11272) := by
  have c37497 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37498 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37499 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_18
  simp only [← c37497, ← c37498, ← c37499] at e_602_18
  have hr := e_602_18
  linear_combination hr

theorem publicBatchWrapper86_f11702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 602 79) = a (.wire 57 51) * a (.virt 11273) := by
  have c37500 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37501 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37502 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_602_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row602 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_602_19
  simp only [← c37500, ← c37501, ← c37502] at e_602_19
  have hr := e_602_19
  linear_combination hr

theorem publicBatchWrapper86_f11703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 3) = a (.wire 57 51) * a (.virt 11274) := by
  have c37503 := (publicBatchWrapper86_copies1171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c37504 := (publicBatchWrapper86_copies1172 a h).1
  have c37505 := (publicBatchWrapper86_copies1172 a h).2.1
  have e_603_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_0
  simp only [← c37503, ← c37504, ← c37505] at e_603_0
  have hr := e_603_0
  linear_combination hr

theorem publicBatchWrapper86_f11704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 7) = a (.wire 57 51) * a (.virt 11275) := by
  have c37506 := (publicBatchWrapper86_copies1172 a h).2.2.1
  have c37507 := (publicBatchWrapper86_copies1172 a h).2.2.2.1
  have c37508 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.1
  have e_603_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_1
  simp only [← c37506, ← c37507, ← c37508] at e_603_1
  have hr := e_603_1
  linear_combination hr

theorem publicBatchWrapper86_f11705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 11) = a (.wire 57 51) * a (.virt 11276) := by
  have c37509 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.1
  have c37510 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.1
  have c37511 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.1
  have e_603_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_2
  simp only [← c37509, ← c37510, ← c37511] at e_603_2
  have hr := e_603_2
  linear_combination hr

theorem publicBatchWrapper86_f11706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 15) = a (.wire 57 51) * a (.virt 11277) := by
  have c37512 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.1
  have c37513 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.1
  have c37514 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_603_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_3
  simp only [← c37512, ← c37513, ← c37514] at e_603_3
  have hr := e_603_3
  linear_combination hr

theorem publicBatchWrapper86_f11707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 19) = a (.wire 57 51) * a (.virt 11278) := by
  have c37515 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c37516 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37517 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_4
  simp only [← c37515, ← c37516, ← c37517] at e_603_4
  have hr := e_603_4
  linear_combination hr

theorem publicBatchWrapper86_f11708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 23) = a (.wire 57 51) * a (.virt 11279) := by
  have c37518 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37519 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37520 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_5
  simp only [← c37518, ← c37519, ← c37520] at e_603_5
  have hr := e_603_5
  linear_combination hr

theorem publicBatchWrapper86_f11709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 27) = a (.wire 57 51) * a (.virt 11280) := by
  have c37521 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37522 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37523 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_6
  simp only [← c37521, ← c37522, ← c37523] at e_603_6
  have hr := e_603_6
  linear_combination hr

theorem publicBatchWrapper86_f11710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 603 31) = a (.wire 57 51) * a (.virt 11281) := by
  have c37524 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37525 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c37526 := (publicBatchWrapper86_copies1172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_603_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row603 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_603_7
  simp only [← c37524, ← c37525, ← c37526] at e_603_7
  have hr := e_603_7
  linear_combination hr

end Plonky2Spec.Generated
