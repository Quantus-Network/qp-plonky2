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

theorem publicBatchWrapper86_f711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15606)) (a (.virt 200)) (a (.virt 17840)) (a (.virt 17841)) := by
  have c5404 := (publicBatchWrapper86_copies168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5405 := (publicBatchWrapper86_copies168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5406 := (publicBatchWrapper86_copies168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5407 := (publicBatchWrapper86_copies168 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5408 := (publicBatchWrapper86_copies169 a h).1
  have c5409 := (publicBatchWrapper86_copies169 a h).2.1
  have c5410 := (publicBatchWrapper86_copies169 a h).2.2.1
  have c5411 := (publicBatchWrapper86_copies169 a h).2.2.2.1
  have c5412 := (publicBatchWrapper86_copies169 a h).2.2.2.2.1
  have c5413 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.1
  have c5414 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.1
  have c5415 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.1
  have c5416 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.1
  have c5417 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_78_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row78 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_78_16
  simp only [← c5407, ← c5408, ← c5409] at e_78_16
  have e_78_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row78 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_78_17
  simp only [← c5410, ← c5411, ← c5412] at e_78_17
  have e_79_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_4
  simp only [← c5404, k3, ← c5405, k3, ← c5406] at e_79_4
  have e_79_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_5
  simp only [← c5413, ← c5414, k3, ← c5415] at e_79_5
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_78_16
    linear_combination c5416.trans k2 - hc
  · have hc := e_79_5
    simp only [e_79_4, e_78_17] at hc
    linear_combination c5417.trans k2 - hc

theorem publicBatchWrapper86_f712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15607)) (a (.virt 200)) (a (.virt 17842)) (a (.virt 17843)) := by
  have c5418 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5419 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5420 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5421 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5422 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5423 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5424 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5425 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5426 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5427 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5428 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5429 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5430 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5431 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_78_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row78 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_78_18
  simp only [← c5421, ← c5422, ← c5423] at e_78_18
  have e_78_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row78 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_78_19
  simp only [← c5424, ← c5425, ← c5426] at e_78_19
  have e_79_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_6
  simp only [← c5418, k3, ← c5419, k3, ← c5420] at e_79_6
  have e_79_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_7
  simp only [← c5427, ← c5428, k3, ← c5429] at e_79_7
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_78_18
    linear_combination c5430.trans k2 - hc
  · have hc := e_79_7
    simp only [e_79_6, e_78_19] at hc
    linear_combination c5431.trans k2 - hc

theorem publicBatchWrapper86_f713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15608)) (a (.virt 200)) (a (.virt 17844)) (a (.virt 17845)) := by
  have c5432 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5433 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5434 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5435 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5436 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5437 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5438 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5439 := (publicBatchWrapper86_copies169 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5440 := (publicBatchWrapper86_copies170 a h).1
  have c5441 := (publicBatchWrapper86_copies170 a h).2.1
  have c5442 := (publicBatchWrapper86_copies170 a h).2.2.1
  have c5443 := (publicBatchWrapper86_copies170 a h).2.2.2.1
  have c5444 := (publicBatchWrapper86_copies170 a h).2.2.2.2.1
  have c5445 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_79_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_8
  simp only [← c5432, k3, ← c5433, k3, ← c5434] at e_79_8
  have e_79_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_9
  simp only [← c5441, ← c5442, k3, ← c5443] at e_79_9
  have e_80_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_0
  simp only [← c5435, ← c5436, ← c5437] at e_80_0
  have e_80_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_1
  simp only [← c5438, ← c5439, ← c5440] at e_80_1
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_80_0
    linear_combination c5444.trans k2 - hc
  · have hc := e_79_9
    simp only [e_79_8, e_80_1] at hc
    linear_combination c5445.trans k2 - hc

theorem publicBatchWrapper86_f714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 80 11) = band (a (.virt 17838)) (a (.virt 17840)) := by
  have c5446 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.1
  have c5447 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.1
  have c5448 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.1
  have e_80_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_2
  simp only [← c5446, ← c5447, ← c5448] at e_80_2
  have hr := e_80_2
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 80 15) = band (a (.virt 17842)) (a (.virt 17844)) := by
  have c5449 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.1
  have c5450 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5451 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_80_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_3
  simp only [← c5449, ← c5450, ← c5451] at e_80_3
  have hr := e_80_3
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 80 19) = band (a (.wire 80 11)) (a (.wire 80 15)) := by
  have c5452 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5453 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5454 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_80_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_4
  simp only [← c5452, ← c5453, ← c5454] at e_80_4
  have hr := e_80_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 79 43) = bnot (a (.wire 80 19)) := by
  have c5455 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5456 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5457 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_79_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_10
  simp only [← c5455, k3, ← c5456, k3, ← c5457] at e_79_10
  have hr := e_79_10
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper86_f718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15805)) (a (.virt 200)) (a (.virt 17846)) (a (.virt 17847)) := by
  have c5458 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5459 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5460 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5461 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5462 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5463 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5464 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5465 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5466 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5467 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5468 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5469 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5470 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5471 := (publicBatchWrapper86_copies170 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_79_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_11
  simp only [← c5458, k3, ← c5459, k3, ← c5460] at e_79_11
  have e_79_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_12
  simp only [← c5467, ← c5468, k3, ← c5469] at e_79_12
  have e_80_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_5
  simp only [← c5461, ← c5462, ← c5463] at e_80_5
  have e_80_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_6
  simp only [← c5464, ← c5465, ← c5466] at e_80_6
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_80_5
    linear_combination c5470.trans k2 - hc
  · have hc := e_79_12
    simp only [e_79_11, e_80_6] at hc
    linear_combination c5471.trans k2 - hc

theorem publicBatchWrapper86_f719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15806)) (a (.virt 200)) (a (.virt 17848)) (a (.virt 17849)) := by
  have c5472 := (publicBatchWrapper86_copies171 a h).1
  have c5473 := (publicBatchWrapper86_copies171 a h).2.1
  have c5474 := (publicBatchWrapper86_copies171 a h).2.2.1
  have c5475 := (publicBatchWrapper86_copies171 a h).2.2.2.1
  have c5476 := (publicBatchWrapper86_copies171 a h).2.2.2.2.1
  have c5477 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.1
  have c5478 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.1
  have c5479 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.1
  have c5480 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.1
  have c5481 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.1
  have c5482 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5483 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5484 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5485 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_79_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_13
  simp only [← c5472, k3, ← c5473, k3, ← c5474] at e_79_13
  have e_79_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_14
  simp only [← c5481, ← c5482, k3, ← c5483] at e_79_14
  have e_80_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_7
  simp only [← c5475, ← c5476, ← c5477] at e_80_7
  have e_80_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_8
  simp only [← c5478, ← c5479, ← c5480] at e_80_8
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_80_7
    linear_combination c5484.trans k2 - hc
  · have hc := e_79_14
    simp only [e_79_13, e_80_8] at hc
    linear_combination c5485.trans k2 - hc

theorem publicBatchWrapper86_f720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15807)) (a (.virt 200)) (a (.virt 17850)) (a (.virt 17851)) := by
  have c5486 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5487 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5488 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5489 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5490 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5491 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5492 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5493 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5494 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5495 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5496 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5497 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5498 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5499 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_79_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_15
  simp only [← c5486, k3, ← c5487, k3, ← c5488] at e_79_15
  have e_79_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_16
  simp only [← c5495, ← c5496, k3, ← c5497] at e_79_16
  have e_80_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_9
  simp only [← c5489, ← c5490, ← c5491] at e_80_9
  have e_80_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_10
  simp only [← c5492, ← c5493, ← c5494] at e_80_10
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_80_9
    linear_combination c5498.trans k2 - hc
  · have hc := e_79_16
    simp only [e_79_15, e_80_10] at hc
    linear_combination c5499.trans k2 - hc

theorem publicBatchWrapper86_f721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15808)) (a (.virt 200)) (a (.virt 17852)) (a (.virt 17853)) := by
  have c5500 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5501 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5502 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5503 := (publicBatchWrapper86_copies171 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5504 := (publicBatchWrapper86_copies172 a h).1
  have c5505 := (publicBatchWrapper86_copies172 a h).2.1
  have c5506 := (publicBatchWrapper86_copies172 a h).2.2.1
  have c5507 := (publicBatchWrapper86_copies172 a h).2.2.2.1
  have c5508 := (publicBatchWrapper86_copies172 a h).2.2.2.2.1
  have c5509 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.1
  have c5510 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.1
  have c5511 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.1
  have c5512 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.1
  have c5513 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_79_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_17
  simp only [← c5500, k3, ← c5501, k3, ← c5502] at e_79_17
  have e_79_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_18
  simp only [← c5509, ← c5510, k3, ← c5511] at e_79_18
  have e_80_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_11
  simp only [← c5503, ← c5504, ← c5505] at e_80_11
  have e_80_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_12
  simp only [← c5506, ← c5507, ← c5508] at e_80_12
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_80_11
    linear_combination c5512.trans k2 - hc
  · have hc := e_79_18
    simp only [e_79_17, e_80_12] at hc
    linear_combination c5513.trans k2 - hc

theorem publicBatchWrapper86_f722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 80 55) = band (a (.virt 17846)) (a (.virt 17848)) := by
  have c5514 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5515 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5516 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_80_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_13
  simp only [← c5514, ← c5515, ← c5516] at e_80_13
  have hr := e_80_13
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 80 59) = band (a (.virt 17850)) (a (.virt 17852)) := by
  have c5517 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5518 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5519 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_80_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_14
  simp only [← c5517, ← c5518, ← c5519] at e_80_14
  have hr := e_80_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 80 63) = band (a (.wire 80 55)) (a (.wire 80 59)) := by
  have c5520 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5521 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5522 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_80_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_15
  simp only [← c5520, ← c5521, ← c5522] at e_80_15
  have hr := e_80_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 79 79) = bnot (a (.wire 80 63)) := by
  have c5523 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5524 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5525 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_79_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row79 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_79_19
  simp only [← c5523, k3, ← c5524, k3, ← c5525] at e_79_19
  have hr := e_79_19
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper86_f726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16005)) (a (.virt 200)) (a (.virt 17854)) (a (.virt 17855)) := by
  have c5526 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5527 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5528 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5529 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5530 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5531 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5532 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5533 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5534 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5535 := (publicBatchWrapper86_copies172 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5536 := (publicBatchWrapper86_copies173 a h).1
  have c5537 := (publicBatchWrapper86_copies173 a h).2.1
  have c5538 := (publicBatchWrapper86_copies173 a h).2.2.1
  have c5539 := (publicBatchWrapper86_copies173 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_80_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_16
  simp only [← c5529, ← c5530, ← c5531] at e_80_16
  have e_80_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_17
  simp only [← c5532, ← c5533, ← c5534] at e_80_17
  have e_81_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_0
  simp only [← c5526, k3, ← c5527, k3, ← c5528] at e_81_0
  have e_81_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_1
  simp only [← c5535, ← c5536, k3, ← c5537] at e_81_1
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_80_16
    linear_combination c5538.trans k2 - hc
  · have hc := e_81_1
    simp only [e_81_0, e_80_17] at hc
    linear_combination c5539.trans k2 - hc

theorem publicBatchWrapper86_f727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16006)) (a (.virt 200)) (a (.virt 17856)) (a (.virt 17857)) := by
  have c5540 := (publicBatchWrapper86_copies173 a h).2.2.2.2.1
  have c5541 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.1
  have c5542 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.1
  have c5543 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.1
  have c5544 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.1
  have c5545 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.1
  have c5546 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5547 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5548 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5549 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5550 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5551 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5552 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5553 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_80_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_18
  simp only [← c5543, ← c5544, ← c5545] at e_80_18
  have e_80_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row80 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_80_19
  simp only [← c5546, ← c5547, ← c5548] at e_80_19
  have e_81_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_2
  simp only [← c5540, k3, ← c5541, k3, ← c5542] at e_81_2
  have e_81_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_3
  simp only [← c5549, ← c5550, k3, ← c5551] at e_81_3
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_80_18
    linear_combination c5552.trans k2 - hc
  · have hc := e_81_3
    simp only [e_81_2, e_80_19] at hc
    linear_combination c5553.trans k2 - hc

theorem publicBatchWrapper86_f728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16007)) (a (.virt 200)) (a (.virt 17858)) (a (.virt 17859)) := by
  have c5554 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5555 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5556 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5557 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5558 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5559 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5560 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5561 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5562 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5563 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5564 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5565 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5566 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5567 := (publicBatchWrapper86_copies173 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_4
  simp only [← c5554, k3, ← c5555, k3, ← c5556] at e_81_4
  have e_81_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_5
  simp only [← c5563, ← c5564, k3, ← c5565] at e_81_5
  have e_82_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_0
  simp only [← c5557, ← c5558, ← c5559] at e_82_0
  have e_82_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_1
  simp only [← c5560, ← c5561, ← c5562] at e_82_1
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_82_0
    linear_combination c5566.trans k2 - hc
  · have hc := e_81_5
    simp only [e_81_4, e_82_1] at hc
    linear_combination c5567.trans k2 - hc

theorem publicBatchWrapper86_f729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16008)) (a (.virt 200)) (a (.virt 17860)) (a (.virt 17861)) := by
  have c5568 := (publicBatchWrapper86_copies174 a h).1
  have c5569 := (publicBatchWrapper86_copies174 a h).2.1
  have c5570 := (publicBatchWrapper86_copies174 a h).2.2.1
  have c5571 := (publicBatchWrapper86_copies174 a h).2.2.2.1
  have c5572 := (publicBatchWrapper86_copies174 a h).2.2.2.2.1
  have c5573 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.1
  have c5574 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.1
  have c5575 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.1
  have c5576 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.1
  have c5577 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.1
  have c5578 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5579 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5580 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5581 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_6
  simp only [← c5568, k3, ← c5569, k3, ← c5570] at e_81_6
  have e_81_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_7
  simp only [← c5577, ← c5578, k3, ← c5579] at e_81_7
  have e_82_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_2
  simp only [← c5571, ← c5572, ← c5573] at e_82_2
  have e_82_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_3
  simp only [← c5574, ← c5575, ← c5576] at e_82_3
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_82_2
    linear_combination c5580.trans k2 - hc
  · have hc := e_81_7
    simp only [e_81_6, e_82_3] at hc
    linear_combination c5581.trans k2 - hc

theorem publicBatchWrapper86_f730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 82 19) = band (a (.virt 17854)) (a (.virt 17856)) := by
  have c5582 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5583 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5584 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_4
  simp only [← c5582, ← c5583, ← c5584] at e_82_4
  have hr := e_82_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 82 23) = band (a (.virt 17858)) (a (.virt 17860)) := by
  have c5585 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5586 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5587 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_5
  simp only [← c5585, ← c5586, ← c5587] at e_82_5
  have hr := e_82_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 82 27) = band (a (.wire 82 19)) (a (.wire 82 23)) := by
  have c5588 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5589 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5590 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_6
  simp only [← c5588, ← c5589, ← c5590] at e_82_6
  have hr := e_82_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 81 35) = bnot (a (.wire 82 27)) := by
  have c5591 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5592 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5593 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_8
  simp only [← c5591, k3, ← c5592, k3, ← c5593] at e_81_8
  have hr := e_81_8
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper86_f734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16205)) (a (.virt 200)) (a (.virt 17862)) (a (.virt 17863)) := by
  have c5594 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5595 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5596 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5597 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5598 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5599 := (publicBatchWrapper86_copies174 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5600 := (publicBatchWrapper86_copies175 a h).1
  have c5601 := (publicBatchWrapper86_copies175 a h).2.1
  have c5602 := (publicBatchWrapper86_copies175 a h).2.2.1
  have c5603 := (publicBatchWrapper86_copies175 a h).2.2.2.1
  have c5604 := (publicBatchWrapper86_copies175 a h).2.2.2.2.1
  have c5605 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.1
  have c5606 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.1
  have c5607 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_9
  simp only [← c5594, k3, ← c5595, k3, ← c5596] at e_81_9
  have e_81_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_10
  simp only [← c5603, ← c5604, k3, ← c5605] at e_81_10
  have e_82_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_7
  simp only [← c5597, ← c5598, ← c5599] at e_82_7
  have e_82_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_8
  simp only [← c5600, ← c5601, ← c5602] at e_82_8
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_82_7
    linear_combination c5606.trans k2 - hc
  · have hc := e_81_10
    simp only [e_81_9, e_82_8] at hc
    linear_combination c5607.trans k2 - hc

theorem publicBatchWrapper86_f735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16206)) (a (.virt 200)) (a (.virt 17864)) (a (.virt 17865)) := by
  have c5608 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.1
  have c5609 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.1
  have c5610 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5611 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5612 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5613 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5614 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5615 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5616 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5617 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5618 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5619 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5620 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5621 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_11
  simp only [← c5608, k3, ← c5609, k3, ← c5610] at e_81_11
  have e_81_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_12
  simp only [← c5617, ← c5618, k3, ← c5619] at e_81_12
  have e_82_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_9
  simp only [← c5611, ← c5612, ← c5613] at e_82_9
  have e_82_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_10
  simp only [← c5614, ← c5615, ← c5616] at e_82_10
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_82_9
    linear_combination c5620.trans k2 - hc
  · have hc := e_81_12
    simp only [e_81_11, e_82_10] at hc
    linear_combination c5621.trans k2 - hc

theorem publicBatchWrapper86_f736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16207)) (a (.virt 200)) (a (.virt 17866)) (a (.virt 17867)) := by
  have c5622 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5623 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5624 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5625 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5626 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5627 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5628 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5629 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5630 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5631 := (publicBatchWrapper86_copies175 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5632 := (publicBatchWrapper86_copies176 a h).1
  have c5633 := (publicBatchWrapper86_copies176 a h).2.1
  have c5634 := (publicBatchWrapper86_copies176 a h).2.2.1
  have c5635 := (publicBatchWrapper86_copies176 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_13
  simp only [← c5622, k3, ← c5623, k3, ← c5624] at e_81_13
  have e_81_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_14
  simp only [← c5631, ← c5632, k3, ← c5633] at e_81_14
  have e_82_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_11
  simp only [← c5625, ← c5626, ← c5627] at e_82_11
  have e_82_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_12
  simp only [← c5628, ← c5629, ← c5630] at e_82_12
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_82_11
    linear_combination c5634.trans k2 - hc
  · have hc := e_81_14
    simp only [e_81_13, e_82_12] at hc
    linear_combination c5635.trans k2 - hc

theorem publicBatchWrapper86_f737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16208)) (a (.virt 200)) (a (.virt 17868)) (a (.virt 17869)) := by
  have c5636 := (publicBatchWrapper86_copies176 a h).2.2.2.2.1
  have c5637 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.1
  have c5638 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.1
  have c5639 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.1
  have c5640 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.1
  have c5641 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.1
  have c5642 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5643 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5644 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5645 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5646 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5647 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5648 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5649 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_15
  simp only [← c5636, k3, ← c5637, k3, ← c5638] at e_81_15
  have e_81_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_16
  simp only [← c5645, ← c5646, k3, ← c5647] at e_81_16
  have e_82_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_13
  simp only [← c5639, ← c5640, ← c5641] at e_82_13
  have e_82_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_14
  simp only [← c5642, ← c5643, ← c5644] at e_82_14
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_82_13
    linear_combination c5648.trans k2 - hc
  · have hc := e_81_16
    simp only [e_81_15, e_82_14] at hc
    linear_combination c5649.trans k2 - hc

theorem publicBatchWrapper86_f738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 82 63) = band (a (.virt 17862)) (a (.virt 17864)) := by
  have c5650 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5651 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5652 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_15
  simp only [← c5650, ← c5651, ← c5652] at e_82_15
  have hr := e_82_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 82 67) = band (a (.virt 17866)) (a (.virt 17868)) := by
  have c5653 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5654 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5655 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_16
  simp only [← c5653, ← c5654, ← c5655] at e_82_16
  have hr := e_82_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 82 71) = band (a (.wire 82 63)) (a (.wire 82 67)) := by
  have c5656 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5657 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5658 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_82_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_17
  simp only [← c5656, ← c5657, ← c5658] at e_82_17
  have hr := e_82_17
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 81 71) = bnot (a (.wire 82 71)) := by
  have c5659 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5660 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5661 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_17
  simp only [← c5659, k3, ← c5660, k3, ← c5661] at e_81_17
  have hr := e_81_17
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper86_f742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16405)) (a (.virt 200)) (a (.virt 17870)) (a (.virt 17871)) := by
  have c5662 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5663 := (publicBatchWrapper86_copies176 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5664 := (publicBatchWrapper86_copies177 a h).1
  have c5665 := (publicBatchWrapper86_copies177 a h).2.1
  have c5666 := (publicBatchWrapper86_copies177 a h).2.2.1
  have c5667 := (publicBatchWrapper86_copies177 a h).2.2.2.1
  have c5668 := (publicBatchWrapper86_copies177 a h).2.2.2.2.1
  have c5669 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.1
  have c5670 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.1
  have c5671 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.1
  have c5672 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.1
  have c5673 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.1
  have c5674 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5675 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_81_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_18
  simp only [← c5662, k3, ← c5663, k3, ← c5664] at e_81_18
  have e_81_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row81 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_81_19
  simp only [← c5671, ← c5672, k3, ← c5673] at e_81_19
  have e_82_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_18
  simp only [← c5665, ← c5666, ← c5667] at e_82_18
  have e_82_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row82 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_82_19
  simp only [← c5668, ← c5669, ← c5670] at e_82_19
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_82_18
    linear_combination c5674.trans k2 - hc
  · have hc := e_81_19
    simp only [e_81_18, e_82_19] at hc
    linear_combination c5675.trans k2 - hc

theorem publicBatchWrapper86_f743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16406)) (a (.virt 200)) (a (.virt 17872)) (a (.virt 17873)) := by
  have c5676 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5677 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5678 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5679 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5680 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5681 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5682 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5683 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5684 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5685 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5686 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5687 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5688 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5689 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_0
  simp only [← c5676, k3, ← c5677, k3, ← c5678] at e_83_0
  have e_83_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_1
  simp only [← c5685, ← c5686, k3, ← c5687] at e_83_1
  have e_84_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_0
  simp only [← c5679, ← c5680, ← c5681] at e_84_0
  have e_84_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_1
  simp only [← c5682, ← c5683, ← c5684] at e_84_1
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_84_0
    linear_combination c5688.trans k2 - hc
  · have hc := e_83_1
    simp only [e_83_0, e_84_1] at hc
    linear_combination c5689.trans k2 - hc

theorem publicBatchWrapper86_f744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16407)) (a (.virt 200)) (a (.virt 17874)) (a (.virt 17875)) := by
  have c5690 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5691 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5692 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5693 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5694 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5695 := (publicBatchWrapper86_copies177 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5696 := (publicBatchWrapper86_copies178 a h).1
  have c5697 := (publicBatchWrapper86_copies178 a h).2.1
  have c5698 := (publicBatchWrapper86_copies178 a h).2.2.1
  have c5699 := (publicBatchWrapper86_copies178 a h).2.2.2.1
  have c5700 := (publicBatchWrapper86_copies178 a h).2.2.2.2.1
  have c5701 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.1
  have c5702 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.1
  have c5703 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_2
  simp only [← c5690, k3, ← c5691, k3, ← c5692] at e_83_2
  have e_83_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_3
  simp only [← c5699, ← c5700, k3, ← c5701] at e_83_3
  have e_84_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_2
  simp only [← c5693, ← c5694, ← c5695] at e_84_2
  have e_84_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_3
  simp only [← c5696, ← c5697, ← c5698] at e_84_3
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_84_2
    linear_combination c5702.trans k2 - hc
  · have hc := e_83_3
    simp only [e_83_2, e_84_3] at hc
    linear_combination c5703.trans k2 - hc

theorem publicBatchWrapper86_f745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16408)) (a (.virt 200)) (a (.virt 17876)) (a (.virt 17877)) := by
  have c5704 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.1
  have c5705 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.1
  have c5706 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5707 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5708 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5709 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5710 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5711 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5712 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5713 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5714 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5715 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5716 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5717 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_4
  simp only [← c5704, k3, ← c5705, k3, ← c5706] at e_83_4
  have e_83_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_5
  simp only [← c5713, ← c5714, k3, ← c5715] at e_83_5
  have e_84_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_4
  simp only [← c5707, ← c5708, ← c5709] at e_84_4
  have e_84_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_5
  simp only [← c5710, ← c5711, ← c5712] at e_84_5
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_84_4
    linear_combination c5716.trans k2 - hc
  · have hc := e_83_5
    simp only [e_83_4, e_84_5] at hc
    linear_combination c5717.trans k2 - hc

theorem publicBatchWrapper86_f746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 84 27) = band (a (.virt 17870)) (a (.virt 17872)) := by
  have c5718 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5719 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5720 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_84_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_6
  simp only [← c5718, ← c5719, ← c5720] at e_84_6
  have hr := e_84_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 84 31) = band (a (.virt 17874)) (a (.virt 17876)) := by
  have c5721 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5722 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5723 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_84_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_7
  simp only [← c5721, ← c5722, ← c5723] at e_84_7
  have hr := e_84_7
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 84 35) = band (a (.wire 84 27)) (a (.wire 84 31)) := by
  have c5724 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5725 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5726 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_84_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_8
  simp only [← c5724, ← c5725, ← c5726] at e_84_8
  have hr := e_84_8
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 83 27) = bnot (a (.wire 84 35)) := by
  have c5727 := (publicBatchWrapper86_copies178 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5728 := (publicBatchWrapper86_copies179 a h).1
  have c5729 := (publicBatchWrapper86_copies179 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_6
  simp only [← c5727, k3, ← c5728, k3, ← c5729] at e_83_6
  have hr := e_83_6
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper86_f750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16605)) (a (.virt 200)) (a (.virt 17878)) (a (.virt 17879)) := by
  have c5730 := (publicBatchWrapper86_copies179 a h).2.2.1
  have c5731 := (publicBatchWrapper86_copies179 a h).2.2.2.1
  have c5732 := (publicBatchWrapper86_copies179 a h).2.2.2.2.1
  have c5733 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.1
  have c5734 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.1
  have c5735 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.1
  have c5736 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.1
  have c5737 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.1
  have c5738 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5739 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5740 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5741 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5742 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5743 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_7
  simp only [← c5730, k3, ← c5731, k3, ← c5732] at e_83_7
  have e_83_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_8
  simp only [← c5739, ← c5740, k3, ← c5741] at e_83_8
  have e_84_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_9
  simp only [← c5733, ← c5734, ← c5735] at e_84_9
  have e_84_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_10
  simp only [← c5736, ← c5737, ← c5738] at e_84_10
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_84_9
    linear_combination c5742.trans k2 - hc
  · have hc := e_83_8
    simp only [e_83_7, e_84_10] at hc
    linear_combination c5743.trans k2 - hc

theorem publicBatchWrapper86_f751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16606)) (a (.virt 200)) (a (.virt 17880)) (a (.virt 17881)) := by
  have c5744 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5745 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5746 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5747 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5748 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5749 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5750 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5751 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5752 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5753 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5754 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5755 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5756 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5757 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_9
  simp only [← c5744, k3, ← c5745, k3, ← c5746] at e_83_9
  have e_83_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_10
  simp only [← c5753, ← c5754, k3, ← c5755] at e_83_10
  have e_84_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_11
  simp only [← c5747, ← c5748, ← c5749] at e_84_11
  have e_84_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_12
  simp only [← c5750, ← c5751, ← c5752] at e_84_12
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_84_11
    linear_combination c5756.trans k2 - hc
  · have hc := e_83_10
    simp only [e_83_9, e_84_12] at hc
    linear_combination c5757.trans k2 - hc

theorem publicBatchWrapper86_f752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16607)) (a (.virt 200)) (a (.virt 17882)) (a (.virt 17883)) := by
  have c5758 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5759 := (publicBatchWrapper86_copies179 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5760 := (publicBatchWrapper86_copies180 a h).1
  have c5761 := (publicBatchWrapper86_copies180 a h).2.1
  have c5762 := (publicBatchWrapper86_copies180 a h).2.2.1
  have c5763 := (publicBatchWrapper86_copies180 a h).2.2.2.1
  have c5764 := (publicBatchWrapper86_copies180 a h).2.2.2.2.1
  have c5765 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.1
  have c5766 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.1
  have c5767 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.1
  have c5768 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.1
  have c5769 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.1
  have c5770 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5771 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_11
  simp only [← c5758, k3, ← c5759, k3, ← c5760] at e_83_11
  have e_83_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_12
  simp only [← c5767, ← c5768, k3, ← c5769] at e_83_12
  have e_84_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_13
  simp only [← c5761, ← c5762, ← c5763] at e_84_13
  have e_84_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_14
  simp only [← c5764, ← c5765, ← c5766] at e_84_14
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_84_13
    linear_combination c5770.trans k2 - hc
  · have hc := e_83_12
    simp only [e_83_11, e_84_14] at hc
    linear_combination c5771.trans k2 - hc

theorem publicBatchWrapper86_f753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16608)) (a (.virt 200)) (a (.virt 17884)) (a (.virt 17885)) := by
  have c5772 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5773 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5774 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5775 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5776 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5777 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5778 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5779 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5780 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5781 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5782 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5783 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5784 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5785 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_13
  simp only [← c5772, k3, ← c5773, k3, ← c5774] at e_83_13
  have e_83_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_14
  simp only [← c5781, ← c5782, k3, ← c5783] at e_83_14
  have e_84_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_15
  simp only [← c5775, ← c5776, ← c5777] at e_84_15
  have e_84_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_16
  simp only [← c5778, ← c5779, ← c5780] at e_84_16
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_84_15
    linear_combination c5784.trans k2 - hc
  · have hc := e_83_14
    simp only [e_83_13, e_84_16] at hc
    linear_combination c5785.trans k2 - hc

theorem publicBatchWrapper86_f754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 84 71) = band (a (.virt 17878)) (a (.virt 17880)) := by
  have c5786 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5787 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5788 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_84_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_17
  simp only [← c5786, ← c5787, ← c5788] at e_84_17
  have hr := e_84_17
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 84 75) = band (a (.virt 17882)) (a (.virt 17884)) := by
  have c5789 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5790 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5791 := (publicBatchWrapper86_copies180 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_84_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_18
  simp only [← c5789, ← c5790, ← c5791] at e_84_18
  have hr := e_84_18
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 84 79) = band (a (.wire 84 71)) (a (.wire 84 75)) := by
  have c5792 := (publicBatchWrapper86_copies181 a h).1
  have c5793 := (publicBatchWrapper86_copies181 a h).2.1
  have c5794 := (publicBatchWrapper86_copies181 a h).2.2.1
  have e_84_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row84 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_84_19
  simp only [← c5792, ← c5793, ← c5794] at e_84_19
  have hr := e_84_19
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 83 63) = bnot (a (.wire 84 79)) := by
  have c5795 := (publicBatchWrapper86_copies181 a h).2.2.2.1
  have c5796 := (publicBatchWrapper86_copies181 a h).2.2.2.2.1
  have c5797 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_15
  simp only [← c5795, k3, ← c5796, k3, ← c5797] at e_83_15
  have hr := e_83_15
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper86_f758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16805)) (a (.virt 200)) (a (.virt 17886)) (a (.virt 17887)) := by
  have c5798 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.1
  have c5799 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.1
  have c5800 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.1
  have c5801 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.1
  have c5802 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5803 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5804 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5805 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5806 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5807 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5808 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5809 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5810 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5811 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_16
  simp only [← c5798, k3, ← c5799, k3, ← c5800] at e_83_16
  have e_83_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_17
  simp only [← c5807, ← c5808, k3, ← c5809] at e_83_17
  have e_85_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_0
  simp only [← c5801, ← c5802, ← c5803] at e_85_0
  have e_85_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_1
  simp only [← c5804, ← c5805, ← c5806] at e_85_1
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_85_0
    linear_combination c5810.trans k2 - hc
  · have hc := e_83_17
    simp only [e_83_16, e_85_1] at hc
    linear_combination c5811.trans k2 - hc

theorem publicBatchWrapper86_f759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16806)) (a (.virt 200)) (a (.virt 17888)) (a (.virt 17889)) := by
  have c5812 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5813 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5814 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5815 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5816 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5817 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5818 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5819 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5820 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5821 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5822 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5823 := (publicBatchWrapper86_copies181 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5824 := (publicBatchWrapper86_copies182 a h).1
  have c5825 := (publicBatchWrapper86_copies182 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_83_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_18
  simp only [← c5812, k3, ← c5813, k3, ← c5814] at e_83_18
  have e_83_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row83 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_83_19
  simp only [← c5821, ← c5822, k3, ← c5823] at e_83_19
  have e_85_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_2
  simp only [← c5815, ← c5816, ← c5817] at e_85_2
  have e_85_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_3
  simp only [← c5818, ← c5819, ← c5820] at e_85_3
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_85_2
    linear_combination c5824.trans k2 - hc
  · have hc := e_83_19
    simp only [e_83_18, e_85_3] at hc
    linear_combination c5825.trans k2 - hc

theorem publicBatchWrapper86_f760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16807)) (a (.virt 200)) (a (.virt 17890)) (a (.virt 17891)) := by
  have c5826 := (publicBatchWrapper86_copies182 a h).2.2.1
  have c5827 := (publicBatchWrapper86_copies182 a h).2.2.2.1
  have c5828 := (publicBatchWrapper86_copies182 a h).2.2.2.2.1
  have c5829 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.1
  have c5830 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.1
  have c5831 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.1
  have c5832 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.1
  have c5833 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.1
  have c5834 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5835 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5836 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5837 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5838 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5839 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_85_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_4
  simp only [← c5829, ← c5830, ← c5831] at e_85_4
  have e_85_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_5
  simp only [← c5832, ← c5833, ← c5834] at e_85_5
  have e_86_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_0
  simp only [← c5826, k3, ← c5827, k3, ← c5828] at e_86_0
  have e_86_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_1
  simp only [← c5835, ← c5836, k3, ← c5837] at e_86_1
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_85_4
    linear_combination c5838.trans k2 - hc
  · have hc := e_86_1
    simp only [e_86_0, e_85_5] at hc
    linear_combination c5839.trans k2 - hc

theorem publicBatchWrapper86_f761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16808)) (a (.virt 200)) (a (.virt 17892)) (a (.virt 17893)) := by
  have c5840 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5841 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5842 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5843 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5844 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5845 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5846 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5847 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5848 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5849 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5850 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5851 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5852 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5853 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_85_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_6
  simp only [← c5843, ← c5844, ← c5845] at e_85_6
  have e_85_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_7
  simp only [← c5846, ← c5847, ← c5848] at e_85_7
  have e_86_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_2
  simp only [← c5840, k3, ← c5841, k3, ← c5842] at e_86_2
  have e_86_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_3
  simp only [← c5849, ← c5850, k3, ← c5851] at e_86_3
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_85_6
    linear_combination c5852.trans k2 - hc
  · have hc := e_86_3
    simp only [e_86_2, e_85_7] at hc
    linear_combination c5853.trans k2 - hc

theorem publicBatchWrapper86_f762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 85 35) = band (a (.virt 17886)) (a (.virt 17888)) := by
  have c5854 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5855 := (publicBatchWrapper86_copies182 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5856 := (publicBatchWrapper86_copies183 a h).1
  have e_85_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_8
  simp only [← c5854, ← c5855, ← c5856] at e_85_8
  have hr := e_85_8
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 85 39) = band (a (.virt 17890)) (a (.virt 17892)) := by
  have c5857 := (publicBatchWrapper86_copies183 a h).2.1
  have c5858 := (publicBatchWrapper86_copies183 a h).2.2.1
  have c5859 := (publicBatchWrapper86_copies183 a h).2.2.2.1
  have e_85_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_9
  simp only [← c5857, ← c5858, ← c5859] at e_85_9
  have hr := e_85_9
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 85 43) = band (a (.wire 85 35)) (a (.wire 85 39)) := by
  have c5860 := (publicBatchWrapper86_copies183 a h).2.2.2.2.1
  have c5861 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.1
  have c5862 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.1
  have e_85_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_10
  simp only [← c5860, ← c5861, ← c5862] at e_85_10
  have hr := e_85_10
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 19) = bnot (a (.wire 85 43)) := by
  have c5863 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.1
  have c5864 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.1
  have c5865 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_86_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_4
  simp only [← c5863, k3, ← c5864, k3, ← c5865] at e_86_4
  have hr := e_86_4
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper86_f766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17005)) (a (.virt 200)) (a (.virt 17894)) (a (.virt 17895)) := by
  have c5866 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5867 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5868 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5869 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5870 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5871 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5872 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5873 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5874 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5875 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5876 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5877 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5878 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5879 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_85_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_11
  simp only [← c5869, ← c5870, ← c5871] at e_85_11
  have e_85_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_12
  simp only [← c5872, ← c5873, ← c5874] at e_85_12
  have e_86_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_5
  simp only [← c5866, k3, ← c5867, k3, ← c5868] at e_86_5
  have e_86_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_6
  simp only [← c5875, ← c5876, k3, ← c5877] at e_86_6
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_85_11
    linear_combination c5878.trans k2 - hc
  · have hc := e_86_6
    simp only [e_86_5, e_85_12] at hc
    linear_combination c5879.trans k2 - hc

theorem publicBatchWrapper86_f767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17006)) (a (.virt 200)) (a (.virt 17896)) (a (.virt 17897)) := by
  have c5880 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5881 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5882 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5883 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5884 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5885 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5886 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5887 := (publicBatchWrapper86_copies183 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5888 := (publicBatchWrapper86_copies184 a h).1
  have c5889 := (publicBatchWrapper86_copies184 a h).2.1
  have c5890 := (publicBatchWrapper86_copies184 a h).2.2.1
  have c5891 := (publicBatchWrapper86_copies184 a h).2.2.2.1
  have c5892 := (publicBatchWrapper86_copies184 a h).2.2.2.2.1
  have c5893 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_85_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_13
  simp only [← c5883, ← c5884, ← c5885] at e_85_13
  have e_85_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_14
  simp only [← c5886, ← c5887, ← c5888] at e_85_14
  have e_86_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_7
  simp only [← c5880, k3, ← c5881, k3, ← c5882] at e_86_7
  have e_86_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_8
  simp only [← c5889, ← c5890, k3, ← c5891] at e_86_8
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_85_13
    linear_combination c5892.trans k2 - hc
  · have hc := e_86_8
    simp only [e_86_7, e_85_14] at hc
    linear_combination c5893.trans k2 - hc

theorem publicBatchWrapper86_f768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17007)) (a (.virt 200)) (a (.virt 17898)) (a (.virt 17899)) := by
  have c5894 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.1
  have c5895 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.1
  have c5896 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.1
  have c5897 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.1
  have c5898 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5899 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5900 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5901 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5902 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5903 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5904 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5905 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5906 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5907 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_85_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_15
  simp only [← c5897, ← c5898, ← c5899] at e_85_15
  have e_85_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_16
  simp only [← c5900, ← c5901, ← c5902] at e_85_16
  have e_86_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_9
  simp only [← c5894, k3, ← c5895, k3, ← c5896] at e_86_9
  have e_86_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_10
  simp only [← c5903, ← c5904, k3, ← c5905] at e_86_10
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_85_15
    linear_combination c5906.trans k2 - hc
  · have hc := e_86_10
    simp only [e_86_9, e_85_16] at hc
    linear_combination c5907.trans k2 - hc

theorem publicBatchWrapper86_f769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17008)) (a (.virt 200)) (a (.virt 17900)) (a (.virt 17901)) := by
  have c5908 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5909 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5910 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5911 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5912 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5913 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5914 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5915 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5916 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5917 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5918 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5919 := (publicBatchWrapper86_copies184 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5920 := (publicBatchWrapper86_copies185 a h).1
  have c5921 := (publicBatchWrapper86_copies185 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_85_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_17
  simp only [← c5911, ← c5912, ← c5913] at e_85_17
  have e_85_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_18
  simp only [← c5914, ← c5915, ← c5916] at e_85_18
  have e_86_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_11
  simp only [← c5908, k3, ← c5909, k3, ← c5910] at e_86_11
  have e_86_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_12
  simp only [← c5917, ← c5918, k3, ← c5919] at e_86_12
  simp only [k2]
  refine ⟨?_, ?_⟩
  · have hc := e_85_17
    linear_combination c5920.trans k2 - hc
  · have hc := e_86_12
    simp only [e_86_11, e_85_18] at hc
    linear_combination c5921.trans k2 - hc

theorem publicBatchWrapper86_f770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 85 79) = band (a (.virt 17894)) (a (.virt 17896)) := by
  have c5922 := (publicBatchWrapper86_copies185 a h).2.2.1
  have c5923 := (publicBatchWrapper86_copies185 a h).2.2.2.1
  have c5924 := (publicBatchWrapper86_copies185 a h).2.2.2.2.1
  have e_85_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row85 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_85_19
  simp only [← c5922, ← c5923, ← c5924] at e_85_19
  have hr := e_85_19
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 3) = band (a (.virt 17898)) (a (.virt 17900)) := by
  have c5925 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.1
  have c5926 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.1
  have c5927 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.1
  have e_87_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_0
  simp only [← c5925, ← c5926, ← c5927] at e_87_0
  have hr := e_87_0
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 7) = band (a (.wire 85 79)) (a (.wire 87 3)) := by
  have c5928 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.1
  have c5929 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.1
  have c5930 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_87_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_1
  simp only [← c5928, ← c5929, ← c5930] at e_87_1
  have hr := e_87_1
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 55) = bnot (a (.wire 87 7)) := by
  have c5931 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5932 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5933 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_86_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_13
  simp only [← c5931, k3, ← c5932, k3, ← c5933] at e_86_13
  have hr := e_86_13
  simp only [bnot]
  linear_combination hr

theorem publicBatchWrapper86_f774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 59) = a (.virt 1) - a (.virt 17206) := by
  have c5934 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5935 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5936 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_86_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_14
  simp only [← c5934, ← c5935, k3, ← c5936] at e_86_14
  have hr := e_86_14
  linear_combination hr

theorem publicBatchWrapper86_f775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 11) = a (.wire 1 35) * a (.wire 86 59) := by
  have c5937 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5938 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5939 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_2
  simp only [← c5937, ← c5938, ← c5939] at e_87_2
  have hr := e_87_2
  linear_combination hr

theorem publicBatchWrapper86_f776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 11) = a (.virt 200) := by
  have c5940 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c5940

theorem publicBatchWrapper86_f777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 63) = a (.virt 2) - a (.virt 17207) := by
  have c5941 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5942 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5943 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_86_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_15
  simp only [← c5941, ← c5942, k3, ← c5943] at e_86_15
  have hr := e_86_15
  linear_combination hr

theorem publicBatchWrapper86_f778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 15) = a (.wire 1 35) * a (.wire 86 63) := by
  have c5944 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5945 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5946 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_3
  simp only [← c5944, ← c5945, ← c5946] at e_87_3
  have hr := e_87_3
  linear_combination hr

theorem publicBatchWrapper86_f779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 15) = a (.virt 200) := by
  have c5947 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c5947

theorem publicBatchWrapper86_f780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 67) = a (.virt 3) - a (.virt 17208) := by
  have c5948 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5949 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5950 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_86_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_16
  simp only [← c5948, ← c5949, k3, ← c5950] at e_86_16
  have hr := e_86_16
  linear_combination hr

theorem publicBatchWrapper86_f781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 19) = a (.wire 1 35) * a (.wire 86 67) := by
  have c5951 := (publicBatchWrapper86_copies185 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5952 := (publicBatchWrapper86_copies186 a h).1
  have c5953 := (publicBatchWrapper86_copies186 a h).2.1
  have e_87_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_4
  simp only [← c5951, ← c5952, ← c5953] at e_87_4
  have hr := e_87_4
  linear_combination hr

theorem publicBatchWrapper86_f782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 19) = a (.virt 200) := by
  have c5954 := (publicBatchWrapper86_copies186 a h).2.2.1
  exact c5954

theorem publicBatchWrapper86_f783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 71) = a (.virt 4) - a (.virt 17209) := by
  have c5955 := (publicBatchWrapper86_copies186 a h).2.2.2.1
  have c5956 := (publicBatchWrapper86_copies186 a h).2.2.2.2.1
  have c5957 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_86_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_17
  simp only [← c5955, ← c5956, k3, ← c5957] at e_86_17
  have hr := e_86_17
  linear_combination hr

theorem publicBatchWrapper86_f784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 23) = a (.wire 1 35) * a (.wire 86 71) := by
  have c5958 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.1
  have c5959 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.1
  have c5960 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.1
  have e_87_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_5
  simp only [← c5958, ← c5959, ← c5960] at e_87_5
  have hr := e_87_5
  linear_combination hr

theorem publicBatchWrapper86_f785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 23) = a (.virt 200) := by
  have c5961 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.1
  exact c5961

theorem publicBatchWrapper86_f786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 75) = a (.virt 5) - a (.virt 17210) := by
  have c5962 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5963 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c5964 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_86_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_18
  simp only [← c5962, ← c5963, k3, ← c5964] at e_86_18
  have hr := e_86_18
  linear_combination hr

theorem publicBatchWrapper86_f787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 27) = a (.wire 1 35) * a (.wire 86 75) := by
  have c5965 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5966 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5967 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_6
  simp only [← c5965, ← c5966, ← c5967] at e_87_6
  have hr := e_87_6
  linear_combination hr

theorem publicBatchWrapper86_f788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 27) = a (.virt 200) := by
  have c5968 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c5968

theorem publicBatchWrapper86_f789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 79) = a (.virt 6) - a (.virt 17211) := by
  have c5969 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5970 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5971 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_86_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row86 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_86_19
  simp only [← c5969, ← c5970, k3, ← c5971] at e_86_19
  have hr := e_86_19
  linear_combination hr

theorem publicBatchWrapper86_f790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 31) = a (.wire 1 35) * a (.wire 86 79) := by
  have c5972 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5973 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5974 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_7
  simp only [← c5972, ← c5973, ← c5974] at e_87_7
  have hr := e_87_7
  linear_combination hr

theorem publicBatchWrapper86_f791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 31) = a (.virt 200) := by
  have c5975 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c5975

theorem publicBatchWrapper86_f792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 3) = a (.virt 7) - a (.virt 17212) := by
  have c5976 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5977 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5978 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_0
  simp only [← c5976, ← c5977, k3, ← c5978] at e_88_0
  have hr := e_88_0
  linear_combination hr

theorem publicBatchWrapper86_f793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 35) = a (.wire 1 35) * a (.wire 88 3) := by
  have c5979 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5980 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5981 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_8
  simp only [← c5979, ← c5980, ← c5981] at e_87_8
  have hr := e_87_8
  linear_combination hr

theorem publicBatchWrapper86_f794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 35) = a (.virt 200) := by
  have c5982 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c5982

theorem publicBatchWrapper86_f795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 7) = a (.virt 203) - a (.virt 17206) := by
  have c5983 := (publicBatchWrapper86_copies186 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c5984 := (publicBatchWrapper86_copies187 a h).1
  have c5985 := (publicBatchWrapper86_copies187 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_1
  simp only [← c5983, ← c5984, k3, ← c5985] at e_88_1
  have hr := e_88_1
  linear_combination hr

theorem publicBatchWrapper86_f796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 39) = a (.wire 1 71) * a (.wire 88 7) := by
  have c5986 := (publicBatchWrapper86_copies187 a h).2.2.1
  have c5987 := (publicBatchWrapper86_copies187 a h).2.2.2.1
  have c5988 := (publicBatchWrapper86_copies187 a h).2.2.2.2.1
  have e_87_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_9
  simp only [← c5986, ← c5987, ← c5988] at e_87_9
  have hr := e_87_9
  linear_combination hr

theorem publicBatchWrapper86_f797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 39) = a (.virt 200) := by
  have c5989 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.1
  exact c5989

theorem publicBatchWrapper86_f798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 11) = a (.virt 204) - a (.virt 17207) := by
  have c5990 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.1
  have c5991 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.1
  have c5992 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_2
  simp only [← c5990, ← c5991, k3, ← c5992] at e_88_2
  have hr := e_88_2
  linear_combination hr

theorem publicBatchWrapper86_f799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 43) = a (.wire 1 71) * a (.wire 88 11) := by
  have c5993 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.1
  have c5994 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.1
  have c5995 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_10
  simp only [← c5993, ← c5994, ← c5995] at e_87_10
  have hr := e_87_10
  linear_combination hr

theorem publicBatchWrapper86_f800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 43) = a (.virt 200) := by
  have c5996 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c5996

theorem publicBatchWrapper86_f801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 15) = a (.virt 205) - a (.virt 17208) := by
  have c5997 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5998 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c5999 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_3
  simp only [← c5997, ← c5998, k3, ← c5999] at e_88_3
  have hr := e_88_3
  linear_combination hr

theorem publicBatchWrapper86_f802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 47) = a (.wire 1 71) * a (.wire 88 15) := by
  have c6000 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6001 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6002 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_11
  simp only [← c6000, ← c6001, ← c6002] at e_87_11
  have hr := e_87_11
  linear_combination hr

theorem publicBatchWrapper86_f803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 47) = a (.virt 200) := by
  have c6003 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6003

theorem publicBatchWrapper86_f804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 19) = a (.virt 206) - a (.virt 17209) := by
  have c6004 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6005 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6006 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_4
  simp only [← c6004, ← c6005, k3, ← c6006] at e_88_4
  have hr := e_88_4
  linear_combination hr

theorem publicBatchWrapper86_f805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 51) = a (.wire 1 71) * a (.wire 88 19) := by
  have c6007 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6008 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6009 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_12
  simp only [← c6007, ← c6008, ← c6009] at e_87_12
  have hr := e_87_12
  linear_combination hr

theorem publicBatchWrapper86_f806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 51) = a (.virt 200) := by
  have c6010 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6010

theorem publicBatchWrapper86_f807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 23) = a (.virt 207) - a (.virt 17210) := by
  have c6011 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6012 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6013 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_5
  simp only [← c6011, ← c6012, k3, ← c6013] at e_88_5
  have hr := e_88_5
  linear_combination hr

theorem publicBatchWrapper86_f808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 55) = a (.wire 1 71) * a (.wire 88 23) := by
  have c6014 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6015 := (publicBatchWrapper86_copies187 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6016 := (publicBatchWrapper86_copies188 a h).1
  have e_87_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_13
  simp only [← c6014, ← c6015, ← c6016] at e_87_13
  have hr := e_87_13
  linear_combination hr

theorem publicBatchWrapper86_f809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 55) = a (.virt 200) := by
  have c6017 := (publicBatchWrapper86_copies188 a h).2.1
  exact c6017

theorem publicBatchWrapper86_f810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 27) = a (.virt 208) - a (.virt 17211) := by
  have c6018 := (publicBatchWrapper86_copies188 a h).2.2.1
  have c6019 := (publicBatchWrapper86_copies188 a h).2.2.2.1
  have c6020 := (publicBatchWrapper86_copies188 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_6
  simp only [← c6018, ← c6019, k3, ← c6020] at e_88_6
  have hr := e_88_6
  linear_combination hr

theorem publicBatchWrapper86_f811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 59) = a (.wire 1 71) * a (.wire 88 27) := by
  have c6021 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.1
  have c6022 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.1
  have c6023 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.1
  have e_87_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_14
  simp only [← c6021, ← c6022, ← c6023] at e_87_14
  have hr := e_87_14
  linear_combination hr

theorem publicBatchWrapper86_f812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 59) = a (.virt 200) := by
  have c6024 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.1
  exact c6024

theorem publicBatchWrapper86_f813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 31) = a (.virt 209) - a (.virt 17212) := by
  have c6025 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.1
  have c6026 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6027 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_7
  simp only [← c6025, ← c6026, k3, ← c6027] at e_88_7
  have hr := e_88_7
  linear_combination hr

theorem publicBatchWrapper86_f814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 63) = a (.wire 1 71) * a (.wire 88 31) := by
  have c6028 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6029 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6030 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_15
  simp only [← c6028, ← c6029, ← c6030] at e_87_15
  have hr := e_87_15
  linear_combination hr

theorem publicBatchWrapper86_f815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 63) = a (.virt 200) := by
  have c6031 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6031

theorem publicBatchWrapper86_f816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 35) = a (.virt 403) - a (.virt 17206) := by
  have c6032 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6033 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6034 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_8
  simp only [← c6032, ← c6033, k3, ← c6034] at e_88_8
  have hr := e_88_8
  linear_combination hr

theorem publicBatchWrapper86_f817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 67) = a (.wire 3 27) * a (.wire 88 35) := by
  have c6035 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6036 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6037 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_16
  simp only [← c6035, ← c6036, ← c6037] at e_87_16
  have hr := e_87_16
  linear_combination hr

theorem publicBatchWrapper86_f818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 67) = a (.virt 200) := by
  have c6038 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6038

theorem publicBatchWrapper86_f819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 39) = a (.virt 404) - a (.virt 17207) := by
  have c6039 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6040 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6041 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_9
  simp only [← c6039, ← c6040, k3, ← c6041] at e_88_9
  have hr := e_88_9
  linear_combination hr

theorem publicBatchWrapper86_f820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 71) = a (.wire 3 27) * a (.wire 88 39) := by
  have c6042 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6043 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6044 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_87_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_17
  simp only [← c6042, ← c6043, ← c6044] at e_87_17
  have hr := e_87_17
  linear_combination hr

theorem publicBatchWrapper86_f821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 71) = a (.virt 200) := by
  have c6045 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6045

theorem publicBatchWrapper86_f822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 43) = a (.virt 405) - a (.virt 17208) := by
  have c6046 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6047 := (publicBatchWrapper86_copies188 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6048 := (publicBatchWrapper86_copies189 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_10
  simp only [← c6046, ← c6047, k3, ← c6048] at e_88_10
  have hr := e_88_10
  linear_combination hr

theorem publicBatchWrapper86_f823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 75) = a (.wire 3 27) * a (.wire 88 43) := by
  have c6049 := (publicBatchWrapper86_copies189 a h).2.1
  have c6050 := (publicBatchWrapper86_copies189 a h).2.2.1
  have c6051 := (publicBatchWrapper86_copies189 a h).2.2.2.1
  have e_87_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_18
  simp only [← c6049, ← c6050, ← c6051] at e_87_18
  have hr := e_87_18
  linear_combination hr

theorem publicBatchWrapper86_f824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 75) = a (.virt 200) := by
  have c6052 := (publicBatchWrapper86_copies189 a h).2.2.2.2.1
  exact c6052

theorem publicBatchWrapper86_f825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 47) = a (.virt 406) - a (.virt 17209) := by
  have c6053 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.1
  have c6054 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.1
  have c6055 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_11
  simp only [← c6053, ← c6054, k3, ← c6055] at e_88_11
  have hr := e_88_11
  linear_combination hr

theorem publicBatchWrapper86_f826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 79) = a (.wire 3 27) * a (.wire 88 47) := by
  have c6056 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.1
  have c6057 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.1
  have c6058 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_87_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row87 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_87_19
  simp only [← c6056, ← c6057, ← c6058] at e_87_19
  have hr := e_87_19
  linear_combination hr

theorem publicBatchWrapper86_f827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 79) = a (.virt 200) := by
  have c6059 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c6059

theorem publicBatchWrapper86_f828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 51) = a (.virt 407) - a (.virt 17210) := by
  have c6060 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6061 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6062 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_12
  simp only [← c6060, ← c6061, k3, ← c6062] at e_88_12
  have hr := e_88_12
  linear_combination hr

theorem publicBatchWrapper86_f829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 3) = a (.wire 3 27) * a (.wire 88 51) := by
  have c6063 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6064 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6065 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_0
  simp only [← c6063, ← c6064, ← c6065] at e_89_0
  have hr := e_89_0
  linear_combination hr

theorem publicBatchWrapper86_f830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 3) = a (.virt 200) := by
  have c6066 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6066

theorem publicBatchWrapper86_f831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 55) = a (.virt 408) - a (.virt 17211) := by
  have c6067 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6068 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6069 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_13
  simp only [← c6067, ← c6068, k3, ← c6069] at e_88_13
  have hr := e_88_13
  linear_combination hr

theorem publicBatchWrapper86_f832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 7) = a (.wire 3 27) * a (.wire 88 55) := by
  have c6070 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6071 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6072 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_1
  simp only [← c6070, ← c6071, ← c6072] at e_89_1
  have hr := e_89_1
  linear_combination hr

theorem publicBatchWrapper86_f833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 7) = a (.virt 200) := by
  have c6073 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6073

theorem publicBatchWrapper86_f834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 59) = a (.virt 409) - a (.virt 17212) := by
  have c6074 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6075 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6076 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_14
  simp only [← c6074, ← c6075, k3, ← c6076] at e_88_14
  have hr := e_88_14
  linear_combination hr

theorem publicBatchWrapper86_f835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 11) = a (.wire 3 27) * a (.wire 88 59) := by
  have c6077 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6078 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6079 := (publicBatchWrapper86_copies189 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_89_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_2
  simp only [← c6077, ← c6078, ← c6079] at e_89_2
  have hr := e_89_2
  linear_combination hr

theorem publicBatchWrapper86_f836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 11) = a (.virt 200) := by
  have c6080 := (publicBatchWrapper86_copies190 a h).1
  exact c6080

theorem publicBatchWrapper86_f837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 63) = a (.virt 603) - a (.virt 17206) := by
  have c6081 := (publicBatchWrapper86_copies190 a h).2.1
  have c6082 := (publicBatchWrapper86_copies190 a h).2.2.1
  have c6083 := (publicBatchWrapper86_copies190 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_15
  simp only [← c6081, ← c6082, k3, ← c6083] at e_88_15
  have hr := e_88_15
  linear_combination hr

theorem publicBatchWrapper86_f838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 15) = a (.wire 3 63) * a (.wire 88 63) := by
  have c6084 := (publicBatchWrapper86_copies190 a h).2.2.2.2.1
  have c6085 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.1
  have c6086 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.1
  have e_89_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_3
  simp only [← c6084, ← c6085, ← c6086] at e_89_3
  have hr := e_89_3
  linear_combination hr

theorem publicBatchWrapper86_f839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 15) = a (.virt 200) := by
  have c6087 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.1
  exact c6087

theorem publicBatchWrapper86_f840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 67) = a (.virt 604) - a (.virt 17207) := by
  have c6088 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.1
  have c6089 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.1
  have c6090 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_16
  simp only [← c6088, ← c6089, k3, ← c6090] at e_88_16
  have hr := e_88_16
  linear_combination hr

theorem publicBatchWrapper86_f841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 19) = a (.wire 3 63) * a (.wire 88 67) := by
  have c6091 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6092 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6093 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_4
  simp only [← c6091, ← c6092, ← c6093] at e_89_4
  have hr := e_89_4
  linear_combination hr

theorem publicBatchWrapper86_f842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 19) = a (.virt 200) := by
  have c6094 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6094

theorem publicBatchWrapper86_f843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 71) = a (.virt 605) - a (.virt 17208) := by
  have c6095 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6096 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6097 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_17
  simp only [← c6095, ← c6096, k3, ← c6097] at e_88_17
  have hr := e_88_17
  linear_combination hr

theorem publicBatchWrapper86_f844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 23) = a (.wire 3 63) * a (.wire 88 71) := by
  have c6098 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6099 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6100 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_5
  simp only [← c6098, ← c6099, ← c6100] at e_89_5
  have hr := e_89_5
  linear_combination hr

theorem publicBatchWrapper86_f845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 23) = a (.virt 200) := by
  have c6101 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6101

theorem publicBatchWrapper86_f846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 75) = a (.virt 606) - a (.virt 17209) := by
  have c6102 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6103 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6104 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_18
  simp only [← c6102, ← c6103, k3, ← c6104] at e_88_18
  have hr := e_88_18
  linear_combination hr

theorem publicBatchWrapper86_f847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 27) = a (.wire 3 63) * a (.wire 88 75) := by
  have c6105 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6106 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6107 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_6
  simp only [← c6105, ← c6106, ← c6107] at e_89_6
  have hr := e_89_6
  linear_combination hr

theorem publicBatchWrapper86_f848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 27) = a (.virt 200) := by
  have c6108 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6108

theorem publicBatchWrapper86_f849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 88 79) = a (.virt 607) - a (.virt 17210) := by
  have c6109 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6110 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6111 := (publicBatchWrapper86_copies190 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_88_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row88 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_88_19
  simp only [← c6109, ← c6110, k3, ← c6111] at e_88_19
  have hr := e_88_19
  linear_combination hr

theorem publicBatchWrapper86_f850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 31) = a (.wire 3 63) * a (.wire 88 79) := by
  have c6112 := (publicBatchWrapper86_copies191 a h).1
  have c6113 := (publicBatchWrapper86_copies191 a h).2.1
  have c6114 := (publicBatchWrapper86_copies191 a h).2.2.1
  have e_89_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_7
  simp only [← c6112, ← c6113, ← c6114] at e_89_7
  have hr := e_89_7
  linear_combination hr

theorem publicBatchWrapper86_f851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 31) = a (.virt 200) := by
  have c6115 := (publicBatchWrapper86_copies191 a h).2.2.2.1
  exact c6115

theorem publicBatchWrapper86_f852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 3) = a (.virt 608) - a (.virt 17211) := by
  have c6116 := (publicBatchWrapper86_copies191 a h).2.2.2.2.1
  have c6117 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.1
  have c6118 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_0
  simp only [← c6116, ← c6117, k3, ← c6118] at e_90_0
  have hr := e_90_0
  linear_combination hr

theorem publicBatchWrapper86_f853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 35) = a (.wire 3 63) * a (.wire 90 3) := by
  have c6119 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.1
  have c6120 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.1
  have c6121 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.1
  have e_89_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_8
  simp only [← c6119, ← c6120, ← c6121] at e_89_8
  have hr := e_89_8
  linear_combination hr

theorem publicBatchWrapper86_f854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 35) = a (.virt 200) := by
  have c6122 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c6122

theorem publicBatchWrapper86_f855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 7) = a (.virt 609) - a (.virt 17212) := by
  have c6123 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6124 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6125 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_1
  simp only [← c6123, ← c6124, k3, ← c6125] at e_90_1
  have hr := e_90_1
  linear_combination hr

theorem publicBatchWrapper86_f856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 39) = a (.wire 3 63) * a (.wire 90 7) := by
  have c6126 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6127 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6128 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_9
  simp only [← c6126, ← c6127, ← c6128] at e_89_9
  have hr := e_89_9
  linear_combination hr

theorem publicBatchWrapper86_f857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 39) = a (.virt 200) := by
  have c6129 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6129

theorem publicBatchWrapper86_f858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 11) = a (.virt 803) - a (.virt 17206) := by
  have c6130 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6131 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6132 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_2
  simp only [← c6130, ← c6131, k3, ← c6132] at e_90_2
  have hr := e_90_2
  linear_combination hr

theorem publicBatchWrapper86_f859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 43) = a (.wire 6 19) * a (.wire 90 11) := by
  have c6133 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6134 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6135 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_10
  simp only [← c6133, ← c6134, ← c6135] at e_89_10
  have hr := e_89_10
  linear_combination hr

theorem publicBatchWrapper86_f860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 43) = a (.virt 200) := by
  have c6136 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6136

theorem publicBatchWrapper86_f861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 15) = a (.virt 804) - a (.virt 17207) := by
  have c6137 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6138 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6139 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_3
  simp only [← c6137, ← c6138, k3, ← c6139] at e_90_3
  have hr := e_90_3
  linear_combination hr

theorem publicBatchWrapper86_f862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 47) = a (.wire 6 19) * a (.wire 90 15) := by
  have c6140 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6141 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6142 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_11
  simp only [← c6140, ← c6141, ← c6142] at e_89_11
  have hr := e_89_11
  linear_combination hr

theorem publicBatchWrapper86_f863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 47) = a (.virt 200) := by
  have c6143 := (publicBatchWrapper86_copies191 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c6143

theorem publicBatchWrapper86_f864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 19) = a (.virt 805) - a (.virt 17208) := by
  have c6144 := (publicBatchWrapper86_copies192 a h).1
  have c6145 := (publicBatchWrapper86_copies192 a h).2.1
  have c6146 := (publicBatchWrapper86_copies192 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_4
  simp only [← c6144, ← c6145, k3, ← c6146] at e_90_4
  have hr := e_90_4
  linear_combination hr

theorem publicBatchWrapper86_f865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 51) = a (.wire 6 19) * a (.wire 90 19) := by
  have c6147 := (publicBatchWrapper86_copies192 a h).2.2.2.1
  have c6148 := (publicBatchWrapper86_copies192 a h).2.2.2.2.1
  have c6149 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.1
  have e_89_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_12
  simp only [← c6147, ← c6148, ← c6149] at e_89_12
  have hr := e_89_12
  linear_combination hr

theorem publicBatchWrapper86_f866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 51) = a (.virt 200) := by
  have c6150 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.1
  exact c6150

theorem publicBatchWrapper86_f867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 23) = a (.virt 806) - a (.virt 17209) := by
  have c6151 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.1
  have c6152 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.1
  have c6153 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_5
  simp only [← c6151, ← c6152, k3, ← c6153] at e_90_5
  have hr := e_90_5
  linear_combination hr

theorem publicBatchWrapper86_f868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 55) = a (.wire 6 19) * a (.wire 90 23) := by
  have c6154 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6155 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6156 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_13
  simp only [← c6154, ← c6155, ← c6156] at e_89_13
  have hr := e_89_13
  linear_combination hr

theorem publicBatchWrapper86_f869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 55) = a (.virt 200) := by
  have c6157 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6157

theorem publicBatchWrapper86_f870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 27) = a (.virt 807) - a (.virt 17210) := by
  have c6158 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6159 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6160 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_6
  simp only [← c6158, ← c6159, k3, ← c6160] at e_90_6
  have hr := e_90_6
  linear_combination hr

theorem publicBatchWrapper86_f871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 59) = a (.wire 6 19) * a (.wire 90 27) := by
  have c6161 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6162 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6163 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_14
  simp only [← c6161, ← c6162, ← c6163] at e_89_14
  have hr := e_89_14
  linear_combination hr

theorem publicBatchWrapper86_f872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 59) = a (.virt 200) := by
  have c6164 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6164

theorem publicBatchWrapper86_f873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 31) = a (.virt 808) - a (.virt 17211) := by
  have c6165 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6166 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6167 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_7
  simp only [← c6165, ← c6166, k3, ← c6167] at e_90_7
  have hr := e_90_7
  linear_combination hr

theorem publicBatchWrapper86_f874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 63) = a (.wire 6 19) * a (.wire 90 31) := by
  have c6168 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6169 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6170 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_15
  simp only [← c6168, ← c6169, ← c6170] at e_89_15
  have hr := e_89_15
  linear_combination hr

theorem publicBatchWrapper86_f875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 63) = a (.virt 200) := by
  have c6171 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6171

theorem publicBatchWrapper86_f876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 35) = a (.virt 809) - a (.virt 17212) := by
  have c6172 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6173 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6174 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_8
  simp only [← c6172, ← c6173, k3, ← c6174] at e_90_8
  have hr := e_90_8
  linear_combination hr

theorem publicBatchWrapper86_f877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 67) = a (.wire 6 19) * a (.wire 90 35) := by
  have c6175 := (publicBatchWrapper86_copies192 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6176 := (publicBatchWrapper86_copies193 a h).1
  have c6177 := (publicBatchWrapper86_copies193 a h).2.1
  have e_89_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_16
  simp only [← c6175, ← c6176, ← c6177] at e_89_16
  have hr := e_89_16
  linear_combination hr

theorem publicBatchWrapper86_f878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 67) = a (.virt 200) := by
  have c6178 := (publicBatchWrapper86_copies193 a h).2.2.1
  exact c6178

theorem publicBatchWrapper86_f879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 39) = a (.virt 1003) - a (.virt 17206) := by
  have c6179 := (publicBatchWrapper86_copies193 a h).2.2.2.1
  have c6180 := (publicBatchWrapper86_copies193 a h).2.2.2.2.1
  have c6181 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_9
  simp only [← c6179, ← c6180, k3, ← c6181] at e_90_9
  have hr := e_90_9
  linear_combination hr

theorem publicBatchWrapper86_f880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 71) = a (.wire 6 55) * a (.wire 90 39) := by
  have c6182 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.1
  have c6183 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.1
  have c6184 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.1
  have e_89_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_17
  simp only [← c6182, ← c6183, ← c6184] at e_89_17
  have hr := e_89_17
  linear_combination hr

theorem publicBatchWrapper86_f881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 71) = a (.virt 200) := by
  have c6185 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.1
  exact c6185

theorem publicBatchWrapper86_f882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 43) = a (.virt 1004) - a (.virt 17207) := by
  have c6186 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6187 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6188 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_10
  simp only [← c6186, ← c6187, k3, ← c6188] at e_90_10
  have hr := e_90_10
  linear_combination hr

theorem publicBatchWrapper86_f883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 75) = a (.wire 6 55) * a (.wire 90 43) := by
  have c6189 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6190 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6191 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_18
  simp only [← c6189, ← c6190, ← c6191] at e_89_18
  have hr := e_89_18
  linear_combination hr

theorem publicBatchWrapper86_f884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 75) = a (.virt 200) := by
  have c6192 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6192

theorem publicBatchWrapper86_f885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 47) = a (.virt 1005) - a (.virt 17208) := by
  have c6193 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6194 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6195 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_11
  simp only [← c6193, ← c6194, k3, ← c6195] at e_90_11
  have hr := e_90_11
  linear_combination hr

theorem publicBatchWrapper86_f886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 79) = a (.wire 6 55) * a (.wire 90 47) := by
  have c6196 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6197 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6198 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_89_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row89 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_89_19
  simp only [← c6196, ← c6197, ← c6198] at e_89_19
  have hr := e_89_19
  linear_combination hr

theorem publicBatchWrapper86_f887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 89 79) = a (.virt 200) := by
  have c6199 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6199

theorem publicBatchWrapper86_f888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 51) = a (.virt 1006) - a (.virt 17209) := by
  have c6200 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6201 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6202 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_12
  simp only [← c6200, ← c6201, k3, ← c6202] at e_90_12
  have hr := e_90_12
  linear_combination hr

theorem publicBatchWrapper86_f889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 3) = a (.wire 6 55) * a (.wire 90 51) := by
  have c6203 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6204 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6205 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_0
  simp only [← c6203, ← c6204, ← c6205] at e_91_0
  have hr := e_91_0
  linear_combination hr

theorem publicBatchWrapper86_f890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 3) = a (.virt 200) := by
  have c6206 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6206

theorem publicBatchWrapper86_f891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 55) = a (.virt 1007) - a (.virt 17210) := by
  have c6207 := (publicBatchWrapper86_copies193 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6208 := (publicBatchWrapper86_copies194 a h).1
  have c6209 := (publicBatchWrapper86_copies194 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_13
  simp only [← c6207, ← c6208, k3, ← c6209] at e_90_13
  have hr := e_90_13
  linear_combination hr

theorem publicBatchWrapper86_f892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 7) = a (.wire 6 55) * a (.wire 90 55) := by
  have c6210 := (publicBatchWrapper86_copies194 a h).2.2.1
  have c6211 := (publicBatchWrapper86_copies194 a h).2.2.2.1
  have c6212 := (publicBatchWrapper86_copies194 a h).2.2.2.2.1
  have e_91_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_1
  simp only [← c6210, ← c6211, ← c6212] at e_91_1
  have hr := e_91_1
  linear_combination hr

theorem publicBatchWrapper86_f893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 7) = a (.virt 200) := by
  have c6213 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.1
  exact c6213

theorem publicBatchWrapper86_f894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 59) = a (.virt 1008) - a (.virt 17211) := by
  have c6214 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.1
  have c6215 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.1
  have c6216 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_14
  simp only [← c6214, ← c6215, k3, ← c6216] at e_90_14
  have hr := e_90_14
  linear_combination hr

theorem publicBatchWrapper86_f895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 11) = a (.wire 6 55) * a (.wire 90 59) := by
  have c6217 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.1
  have c6218 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6219 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_2
  simp only [← c6217, ← c6218, ← c6219] at e_91_2
  have hr := e_91_2
  linear_combination hr

theorem publicBatchWrapper86_f896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 11) = a (.virt 200) := by
  have c6220 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6220

theorem publicBatchWrapper86_f897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 63) = a (.virt 1009) - a (.virt 17212) := by
  have c6221 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6222 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6223 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_15
  simp only [← c6221, ← c6222, k3, ← c6223] at e_90_15
  have hr := e_90_15
  linear_combination hr

theorem publicBatchWrapper86_f898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 15) = a (.wire 6 55) * a (.wire 90 63) := by
  have c6224 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6225 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6226 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_3
  simp only [← c6224, ← c6225, ← c6226] at e_91_3
  have hr := e_91_3
  linear_combination hr

theorem publicBatchWrapper86_f899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 15) = a (.virt 200) := by
  have c6227 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6227

theorem publicBatchWrapper86_f900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 67) = a (.virt 1203) - a (.virt 17206) := by
  have c6228 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6229 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6230 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_16
  simp only [← c6228, ← c6229, k3, ← c6230] at e_90_16
  have hr := e_90_16
  linear_combination hr

theorem publicBatchWrapper86_f901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 19) = a (.wire 8 11) * a (.wire 90 67) := by
  have c6231 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6232 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6233 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_4
  simp only [← c6231, ← c6232, ← c6233] at e_91_4
  have hr := e_91_4
  linear_combination hr

theorem publicBatchWrapper86_f902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 19) = a (.virt 200) := by
  have c6234 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6234

theorem publicBatchWrapper86_f903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 71) = a (.virt 1204) - a (.virt 17207) := by
  have c6235 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6236 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6237 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_17
  simp only [← c6235, ← c6236, k3, ← c6237] at e_90_17
  have hr := e_90_17
  linear_combination hr

theorem publicBatchWrapper86_f904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 23) = a (.wire 8 11) * a (.wire 90 71) := by
  have c6238 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6239 := (publicBatchWrapper86_copies194 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6240 := (publicBatchWrapper86_copies195 a h).1
  have e_91_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_5
  simp only [← c6238, ← c6239, ← c6240] at e_91_5
  have hr := e_91_5
  linear_combination hr

theorem publicBatchWrapper86_f905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 23) = a (.virt 200) := by
  have c6241 := (publicBatchWrapper86_copies195 a h).2.1
  exact c6241

theorem publicBatchWrapper86_f906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 75) = a (.virt 1205) - a (.virt 17208) := by
  have c6242 := (publicBatchWrapper86_copies195 a h).2.2.1
  have c6243 := (publicBatchWrapper86_copies195 a h).2.2.2.1
  have c6244 := (publicBatchWrapper86_copies195 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_18
  simp only [← c6242, ← c6243, k3, ← c6244] at e_90_18
  have hr := e_90_18
  linear_combination hr

theorem publicBatchWrapper86_f907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 27) = a (.wire 8 11) * a (.wire 90 75) := by
  have c6245 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.1
  have c6246 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.1
  have c6247 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.1
  have e_91_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_6
  simp only [← c6245, ← c6246, ← c6247] at e_91_6
  have hr := e_91_6
  linear_combination hr

theorem publicBatchWrapper86_f908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 27) = a (.virt 200) := by
  have c6248 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.1
  exact c6248

theorem publicBatchWrapper86_f909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 90 79) = a (.virt 1206) - a (.virt 17209) := by
  have c6249 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.1
  have c6250 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6251 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_90_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row90 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_90_19
  simp only [← c6249, ← c6250, k3, ← c6251] at e_90_19
  have hr := e_90_19
  linear_combination hr

theorem publicBatchWrapper86_f910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 31) = a (.wire 8 11) * a (.wire 90 79) := by
  have c6252 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6253 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6254 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_7
  simp only [← c6252, ← c6253, ← c6254] at e_91_7
  have hr := e_91_7
  linear_combination hr

theorem publicBatchWrapper86_f911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 31) = a (.virt 200) := by
  have c6255 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6255

theorem publicBatchWrapper86_f912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 3) = a (.virt 1207) - a (.virt 17210) := by
  have c6256 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6257 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6258 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_0
  simp only [← c6256, ← c6257, k3, ← c6258] at e_92_0
  have hr := e_92_0
  linear_combination hr

theorem publicBatchWrapper86_f913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 35) = a (.wire 8 11) * a (.wire 92 3) := by
  have c6259 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6260 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6261 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_8
  simp only [← c6259, ← c6260, ← c6261] at e_91_8
  have hr := e_91_8
  linear_combination hr

theorem publicBatchWrapper86_f914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 35) = a (.virt 200) := by
  have c6262 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6262

theorem publicBatchWrapper86_f915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 7) = a (.virt 1208) - a (.virt 17211) := by
  have c6263 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6264 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6265 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_1
  simp only [← c6263, ← c6264, k3, ← c6265] at e_92_1
  have hr := e_92_1
  linear_combination hr

theorem publicBatchWrapper86_f916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 39) = a (.wire 8 11) * a (.wire 92 7) := by
  have c6266 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6267 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6268 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_9
  simp only [← c6266, ← c6267, ← c6268] at e_91_9
  have hr := e_91_9
  linear_combination hr

theorem publicBatchWrapper86_f917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 39) = a (.virt 200) := by
  have c6269 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6269

theorem publicBatchWrapper86_f918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 11) = a (.virt 1209) - a (.virt 17212) := by
  have c6270 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6271 := (publicBatchWrapper86_copies195 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6272 := (publicBatchWrapper86_copies196 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_2
  simp only [← c6270, ← c6271, k3, ← c6272] at e_92_2
  have hr := e_92_2
  linear_combination hr

theorem publicBatchWrapper86_f919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 43) = a (.wire 8 11) * a (.wire 92 11) := by
  have c6273 := (publicBatchWrapper86_copies196 a h).2.1
  have c6274 := (publicBatchWrapper86_copies196 a h).2.2.1
  have c6275 := (publicBatchWrapper86_copies196 a h).2.2.2.1
  have e_91_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_10
  simp only [← c6273, ← c6274, ← c6275] at e_91_10
  have hr := e_91_10
  linear_combination hr

theorem publicBatchWrapper86_f920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 43) = a (.virt 200) := by
  have c6276 := (publicBatchWrapper86_copies196 a h).2.2.2.2.1
  exact c6276

theorem publicBatchWrapper86_f921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 15) = a (.virt 1403) - a (.virt 17206) := by
  have c6277 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.1
  have c6278 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.1
  have c6279 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_3
  simp only [← c6277, ← c6278, k3, ← c6279] at e_92_3
  have hr := e_92_3
  linear_combination hr

theorem publicBatchWrapper86_f922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 47) = a (.wire 8 47) * a (.wire 92 15) := by
  have c6280 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.1
  have c6281 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.1
  have c6282 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_91_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_11
  simp only [← c6280, ← c6281, ← c6282] at e_91_11
  have hr := e_91_11
  linear_combination hr

theorem publicBatchWrapper86_f923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 47) = a (.virt 200) := by
  have c6283 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c6283

theorem publicBatchWrapper86_f924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 19) = a (.virt 1404) - a (.virt 17207) := by
  have c6284 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6285 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6286 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_4
  simp only [← c6284, ← c6285, k3, ← c6286] at e_92_4
  have hr := e_92_4
  linear_combination hr

theorem publicBatchWrapper86_f925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 51) = a (.wire 8 47) * a (.wire 92 19) := by
  have c6287 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6288 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6289 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_12
  simp only [← c6287, ← c6288, ← c6289] at e_91_12
  have hr := e_91_12
  linear_combination hr

theorem publicBatchWrapper86_f926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 51) = a (.virt 200) := by
  have c6290 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6290

theorem publicBatchWrapper86_f927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 23) = a (.virt 1405) - a (.virt 17208) := by
  have c6291 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6292 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6293 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_5
  simp only [← c6291, ← c6292, k3, ← c6293] at e_92_5
  have hr := e_92_5
  linear_combination hr

theorem publicBatchWrapper86_f928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 55) = a (.wire 8 47) * a (.wire 92 23) := by
  have c6294 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6295 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6296 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_13
  simp only [← c6294, ← c6295, ← c6296] at e_91_13
  have hr := e_91_13
  linear_combination hr

theorem publicBatchWrapper86_f929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 55) = a (.virt 200) := by
  have c6297 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6297

theorem publicBatchWrapper86_f930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 27) = a (.virt 1406) - a (.virt 17209) := by
  have c6298 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6299 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6300 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_6
  simp only [← c6298, ← c6299, k3, ← c6300] at e_92_6
  have hr := e_92_6
  linear_combination hr

theorem publicBatchWrapper86_f931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 59) = a (.wire 8 47) * a (.wire 92 27) := by
  have c6301 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6302 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6303 := (publicBatchWrapper86_copies196 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_91_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_14
  simp only [← c6301, ← c6302, ← c6303] at e_91_14
  have hr := e_91_14
  linear_combination hr

theorem publicBatchWrapper86_f932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 59) = a (.virt 200) := by
  have c6304 := (publicBatchWrapper86_copies197 a h).1
  exact c6304

theorem publicBatchWrapper86_f933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 31) = a (.virt 1407) - a (.virt 17210) := by
  have c6305 := (publicBatchWrapper86_copies197 a h).2.1
  have c6306 := (publicBatchWrapper86_copies197 a h).2.2.1
  have c6307 := (publicBatchWrapper86_copies197 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_7
  simp only [← c6305, ← c6306, k3, ← c6307] at e_92_7
  have hr := e_92_7
  linear_combination hr

theorem publicBatchWrapper86_f934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 63) = a (.wire 8 47) * a (.wire 92 31) := by
  have c6308 := (publicBatchWrapper86_copies197 a h).2.2.2.2.1
  have c6309 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.1
  have c6310 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.1
  have e_91_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_15
  simp only [← c6308, ← c6309, ← c6310] at e_91_15
  have hr := e_91_15
  linear_combination hr

theorem publicBatchWrapper86_f935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 63) = a (.virt 200) := by
  have c6311 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.1
  exact c6311

theorem publicBatchWrapper86_f936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 35) = a (.virt 1408) - a (.virt 17211) := by
  have c6312 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.1
  have c6313 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.1
  have c6314 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_8
  simp only [← c6312, ← c6313, k3, ← c6314] at e_92_8
  have hr := e_92_8
  linear_combination hr

theorem publicBatchWrapper86_f937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 67) = a (.wire 8 47) * a (.wire 92 35) := by
  have c6315 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6316 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6317 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_16
  simp only [← c6315, ← c6316, ← c6317] at e_91_16
  have hr := e_91_16
  linear_combination hr

theorem publicBatchWrapper86_f938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 67) = a (.virt 200) := by
  have c6318 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6318

theorem publicBatchWrapper86_f939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 39) = a (.virt 1409) - a (.virt 17212) := by
  have c6319 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6320 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6321 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_9
  simp only [← c6319, ← c6320, k3, ← c6321] at e_92_9
  have hr := e_92_9
  linear_combination hr

theorem publicBatchWrapper86_f940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 71) = a (.wire 8 47) * a (.wire 92 39) := by
  have c6322 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6323 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6324 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_17
  simp only [← c6322, ← c6323, ← c6324] at e_91_17
  have hr := e_91_17
  linear_combination hr

theorem publicBatchWrapper86_f941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 71) = a (.virt 200) := by
  have c6325 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6325

theorem publicBatchWrapper86_f942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 43) = a (.virt 1603) - a (.virt 17206) := by
  have c6326 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6327 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6328 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_10
  simp only [← c6326, ← c6327, k3, ← c6328] at e_92_10
  have hr := e_92_10
  linear_combination hr

theorem publicBatchWrapper86_f943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 75) = a (.wire 10 3) * a (.wire 92 43) := by
  have c6329 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6330 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6331 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_91_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_18
  simp only [← c6329, ← c6330, ← c6331] at e_91_18
  have hr := e_91_18
  linear_combination hr

theorem publicBatchWrapper86_f944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 75) = a (.virt 200) := by
  have c6332 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6332

theorem publicBatchWrapper86_f945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 47) = a (.virt 1604) - a (.virt 17207) := by
  have c6333 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6334 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6335 := (publicBatchWrapper86_copies197 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_11
  simp only [← c6333, ← c6334, k3, ← c6335] at e_92_11
  have hr := e_92_11
  linear_combination hr

theorem publicBatchWrapper86_f946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 79) = a (.wire 10 3) * a (.wire 92 47) := by
  have c6336 := (publicBatchWrapper86_copies198 a h).1
  have c6337 := (publicBatchWrapper86_copies198 a h).2.1
  have c6338 := (publicBatchWrapper86_copies198 a h).2.2.1
  have e_91_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row91 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_91_19
  simp only [← c6336, ← c6337, ← c6338] at e_91_19
  have hr := e_91_19
  linear_combination hr

theorem publicBatchWrapper86_f947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 91 79) = a (.virt 200) := by
  have c6339 := (publicBatchWrapper86_copies198 a h).2.2.2.1
  exact c6339

theorem publicBatchWrapper86_f948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 51) = a (.virt 1605) - a (.virt 17208) := by
  have c6340 := (publicBatchWrapper86_copies198 a h).2.2.2.2.1
  have c6341 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.1
  have c6342 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_12
  simp only [← c6340, ← c6341, k3, ← c6342] at e_92_12
  have hr := e_92_12
  linear_combination hr

theorem publicBatchWrapper86_f949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 3) = a (.wire 10 3) * a (.wire 92 51) := by
  have c6343 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.1
  have c6344 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.1
  have c6345 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.1
  have e_93_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_0
  simp only [← c6343, ← c6344, ← c6345] at e_93_0
  have hr := e_93_0
  linear_combination hr

theorem publicBatchWrapper86_f950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 3) = a (.virt 200) := by
  have c6346 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c6346

theorem publicBatchWrapper86_f951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 55) = a (.virt 1606) - a (.virt 17209) := by
  have c6347 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6348 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6349 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_13
  simp only [← c6347, ← c6348, k3, ← c6349] at e_92_13
  have hr := e_92_13
  linear_combination hr

theorem publicBatchWrapper86_f952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 7) = a (.wire 10 3) * a (.wire 92 55) := by
  have c6350 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6351 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6352 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_1
  simp only [← c6350, ← c6351, ← c6352] at e_93_1
  have hr := e_93_1
  linear_combination hr

theorem publicBatchWrapper86_f953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 7) = a (.virt 200) := by
  have c6353 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6353

theorem publicBatchWrapper86_f954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 59) = a (.virt 1607) - a (.virt 17210) := by
  have c6354 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6355 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6356 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_14
  simp only [← c6354, ← c6355, k3, ← c6356] at e_92_14
  have hr := e_92_14
  linear_combination hr

theorem publicBatchWrapper86_f955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 11) = a (.wire 10 3) * a (.wire 92 59) := by
  have c6357 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6358 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6359 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_2
  simp only [← c6357, ← c6358, ← c6359] at e_93_2
  have hr := e_93_2
  linear_combination hr

theorem publicBatchWrapper86_f956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 11) = a (.virt 200) := by
  have c6360 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6360

theorem publicBatchWrapper86_f957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 63) = a (.virt 1608) - a (.virt 17211) := by
  have c6361 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6362 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6363 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_15
  simp only [← c6361, ← c6362, k3, ← c6363] at e_92_15
  have hr := e_92_15
  linear_combination hr

theorem publicBatchWrapper86_f958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 15) = a (.wire 10 3) * a (.wire 92 63) := by
  have c6364 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6365 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6366 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_3
  simp only [← c6364, ← c6365, ← c6366] at e_93_3
  have hr := e_93_3
  linear_combination hr

theorem publicBatchWrapper86_f959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 15) = a (.virt 200) := by
  have c6367 := (publicBatchWrapper86_copies198 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c6367

theorem publicBatchWrapper86_f960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 67) = a (.virt 1609) - a (.virt 17212) := by
  have c6368 := (publicBatchWrapper86_copies199 a h).1
  have c6369 := (publicBatchWrapper86_copies199 a h).2.1
  have c6370 := (publicBatchWrapper86_copies199 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_16
  simp only [← c6368, ← c6369, k3, ← c6370] at e_92_16
  have hr := e_92_16
  linear_combination hr

theorem publicBatchWrapper86_f961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 19) = a (.wire 10 3) * a (.wire 92 67) := by
  have c6371 := (publicBatchWrapper86_copies199 a h).2.2.2.1
  have c6372 := (publicBatchWrapper86_copies199 a h).2.2.2.2.1
  have c6373 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.1
  have e_93_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_4
  simp only [← c6371, ← c6372, ← c6373] at e_93_4
  have hr := e_93_4
  linear_combination hr

theorem publicBatchWrapper86_f962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 19) = a (.virt 200) := by
  have c6374 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.1
  exact c6374

theorem publicBatchWrapper86_f963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 71) = a (.virt 1803) - a (.virt 17206) := by
  have c6375 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.1
  have c6376 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.1
  have c6377 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_17
  simp only [← c6375, ← c6376, k3, ← c6377] at e_92_17
  have hr := e_92_17
  linear_combination hr

theorem publicBatchWrapper86_f964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 23) = a (.wire 10 39) * a (.wire 92 71) := by
  have c6378 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6379 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6380 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_5
  simp only [← c6378, ← c6379, ← c6380] at e_93_5
  have hr := e_93_5
  linear_combination hr

theorem publicBatchWrapper86_f965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 23) = a (.virt 200) := by
  have c6381 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6381

theorem publicBatchWrapper86_f966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 75) = a (.virt 1804) - a (.virt 17207) := by
  have c6382 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6383 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6384 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_18
  simp only [← c6382, ← c6383, k3, ← c6384] at e_92_18
  have hr := e_92_18
  linear_combination hr

theorem publicBatchWrapper86_f967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 27) = a (.wire 10 39) * a (.wire 92 75) := by
  have c6385 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6386 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6387 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_6
  simp only [← c6385, ← c6386, ← c6387] at e_93_6
  have hr := e_93_6
  linear_combination hr

theorem publicBatchWrapper86_f968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 27) = a (.virt 200) := by
  have c6388 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6388

theorem publicBatchWrapper86_f969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 92 79) = a (.virt 1805) - a (.virt 17208) := by
  have c6389 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6390 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6391 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_92_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row92 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_92_19
  simp only [← c6389, ← c6390, k3, ← c6391] at e_92_19
  have hr := e_92_19
  linear_combination hr

theorem publicBatchWrapper86_f970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 31) = a (.wire 10 39) * a (.wire 92 79) := by
  have c6392 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6393 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6394 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_7
  simp only [← c6392, ← c6393, ← c6394] at e_93_7
  have hr := e_93_7
  linear_combination hr

theorem publicBatchWrapper86_f971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 31) = a (.virt 200) := by
  have c6395 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6395

theorem publicBatchWrapper86_f972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 3) = a (.virt 1806) - a (.virt 17209) := by
  have c6396 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6397 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6398 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_0
  simp only [← c6396, ← c6397, k3, ← c6398] at e_94_0
  have hr := e_94_0
  linear_combination hr

theorem publicBatchWrapper86_f973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 35) = a (.wire 10 39) * a (.wire 94 3) := by
  have c6399 := (publicBatchWrapper86_copies199 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6400 := (publicBatchWrapper86_copies200 a h).1
  have c6401 := (publicBatchWrapper86_copies200 a h).2.1
  have e_93_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_8
  simp only [← c6399, ← c6400, ← c6401] at e_93_8
  have hr := e_93_8
  linear_combination hr

theorem publicBatchWrapper86_f974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 35) = a (.virt 200) := by
  have c6402 := (publicBatchWrapper86_copies200 a h).2.2.1
  exact c6402

theorem publicBatchWrapper86_f975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 7) = a (.virt 1807) - a (.virt 17210) := by
  have c6403 := (publicBatchWrapper86_copies200 a h).2.2.2.1
  have c6404 := (publicBatchWrapper86_copies200 a h).2.2.2.2.1
  have c6405 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_1
  simp only [← c6403, ← c6404, k3, ← c6405] at e_94_1
  have hr := e_94_1
  linear_combination hr

theorem publicBatchWrapper86_f976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 39) = a (.wire 10 39) * a (.wire 94 7) := by
  have c6406 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.1
  have c6407 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.1
  have c6408 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.1
  have e_93_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_9
  simp only [← c6406, ← c6407, ← c6408] at e_93_9
  have hr := e_93_9
  linear_combination hr

theorem publicBatchWrapper86_f977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 39) = a (.virt 200) := by
  have c6409 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.1
  exact c6409

theorem publicBatchWrapper86_f978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 11) = a (.virt 1808) - a (.virt 17211) := by
  have c6410 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6411 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6412 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_2
  simp only [← c6410, ← c6411, k3, ← c6412] at e_94_2
  have hr := e_94_2
  linear_combination hr

theorem publicBatchWrapper86_f979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 43) = a (.wire 10 39) * a (.wire 94 11) := by
  have c6413 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6414 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6415 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_10
  simp only [← c6413, ← c6414, ← c6415] at e_93_10
  have hr := e_93_10
  linear_combination hr

theorem publicBatchWrapper86_f980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 43) = a (.virt 200) := by
  have c6416 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6416

theorem publicBatchWrapper86_f981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 15) = a (.virt 1809) - a (.virt 17212) := by
  have c6417 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6418 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6419 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_3
  simp only [← c6417, ← c6418, k3, ← c6419] at e_94_3
  have hr := e_94_3
  linear_combination hr

theorem publicBatchWrapper86_f982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 47) = a (.wire 10 39) * a (.wire 94 15) := by
  have c6420 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6421 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6422 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_11
  simp only [← c6420, ← c6421, ← c6422] at e_93_11
  have hr := e_93_11
  linear_combination hr

theorem publicBatchWrapper86_f983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 47) = a (.virt 200) := by
  have c6423 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6423

theorem publicBatchWrapper86_f984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 19) = a (.virt 2003) - a (.virt 17206) := by
  have c6424 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6425 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6426 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_4
  simp only [← c6424, ← c6425, k3, ← c6426] at e_94_4
  have hr := e_94_4
  linear_combination hr

theorem publicBatchWrapper86_f985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 51) = a (.wire 10 75) * a (.wire 94 19) := by
  have c6427 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6428 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6429 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_12
  simp only [← c6427, ← c6428, ← c6429] at e_93_12
  have hr := e_93_12
  linear_combination hr

theorem publicBatchWrapper86_f986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 51) = a (.virt 200) := by
  have c6430 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6430

theorem publicBatchWrapper86_f987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 23) = a (.virt 2004) - a (.virt 17207) := by
  have c6431 := (publicBatchWrapper86_copies200 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6432 := (publicBatchWrapper86_copies201 a h).1
  have c6433 := (publicBatchWrapper86_copies201 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_5
  simp only [← c6431, ← c6432, k3, ← c6433] at e_94_5
  have hr := e_94_5
  linear_combination hr

theorem publicBatchWrapper86_f988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 55) = a (.wire 10 75) * a (.wire 94 23) := by
  have c6434 := (publicBatchWrapper86_copies201 a h).2.2.1
  have c6435 := (publicBatchWrapper86_copies201 a h).2.2.2.1
  have c6436 := (publicBatchWrapper86_copies201 a h).2.2.2.2.1
  have e_93_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_13
  simp only [← c6434, ← c6435, ← c6436] at e_93_13
  have hr := e_93_13
  linear_combination hr

theorem publicBatchWrapper86_f989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 55) = a (.virt 200) := by
  have c6437 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.1
  exact c6437

theorem publicBatchWrapper86_f990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 27) = a (.virt 2005) - a (.virt 17208) := by
  have c6438 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.1
  have c6439 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.1
  have c6440 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_6
  simp only [← c6438, ← c6439, k3, ← c6440] at e_94_6
  have hr := e_94_6
  linear_combination hr

theorem publicBatchWrapper86_f991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 59) = a (.wire 10 75) * a (.wire 94 27) := by
  have c6441 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.1
  have c6442 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6443 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_14
  simp only [← c6441, ← c6442, ← c6443] at e_93_14
  have hr := e_93_14
  linear_combination hr

theorem publicBatchWrapper86_f992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 59) = a (.virt 200) := by
  have c6444 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6444

theorem publicBatchWrapper86_f993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 31) = a (.virt 2006) - a (.virt 17209) := by
  have c6445 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6446 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6447 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_7
  simp only [← c6445, ← c6446, k3, ← c6447] at e_94_7
  have hr := e_94_7
  linear_combination hr

theorem publicBatchWrapper86_f994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 63) = a (.wire 10 75) * a (.wire 94 31) := by
  have c6448 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6449 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6450 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_15
  simp only [← c6448, ← c6449, ← c6450] at e_93_15
  have hr := e_93_15
  linear_combination hr

theorem publicBatchWrapper86_f995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 63) = a (.virt 200) := by
  have c6451 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6451

theorem publicBatchWrapper86_f996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 35) = a (.virt 2007) - a (.virt 17210) := by
  have c6452 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6453 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6454 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_8
  simp only [← c6452, ← c6453, k3, ← c6454] at e_94_8
  have hr := e_94_8
  linear_combination hr

theorem publicBatchWrapper86_f997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 67) = a (.wire 10 75) * a (.wire 94 35) := by
  have c6455 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6456 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6457 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_16
  simp only [← c6455, ← c6456, ← c6457] at e_93_16
  have hr := e_93_16
  linear_combination hr

theorem publicBatchWrapper86_f998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 67) = a (.virt 200) := by
  have c6458 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6458

theorem publicBatchWrapper86_f999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 39) = a (.virt 2008) - a (.virt 17211) := by
  have c6459 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6460 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6461 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_9
  simp only [← c6459, ← c6460, k3, ← c6461] at e_94_9
  have hr := e_94_9
  linear_combination hr

theorem publicBatchWrapper86_f1000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 71) = a (.wire 10 75) * a (.wire 94 39) := by
  have c6462 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6463 := (publicBatchWrapper86_copies201 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6464 := (publicBatchWrapper86_copies202 a h).1
  have e_93_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_17
  simp only [← c6462, ← c6463, ← c6464] at e_93_17
  have hr := e_93_17
  linear_combination hr

theorem publicBatchWrapper86_f1001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 71) = a (.virt 200) := by
  have c6465 := (publicBatchWrapper86_copies202 a h).2.1
  exact c6465

theorem publicBatchWrapper86_f1002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 43) = a (.virt 2009) - a (.virt 17212) := by
  have c6466 := (publicBatchWrapper86_copies202 a h).2.2.1
  have c6467 := (publicBatchWrapper86_copies202 a h).2.2.2.1
  have c6468 := (publicBatchWrapper86_copies202 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_10
  simp only [← c6466, ← c6467, k3, ← c6468] at e_94_10
  have hr := e_94_10
  linear_combination hr

theorem publicBatchWrapper86_f1003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 75) = a (.wire 10 75) * a (.wire 94 43) := by
  have c6469 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.1
  have c6470 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.1
  have c6471 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.1
  have e_93_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_18
  simp only [← c6469, ← c6470, ← c6471] at e_93_18
  have hr := e_93_18
  linear_combination hr

theorem publicBatchWrapper86_f1004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 75) = a (.virt 200) := by
  have c6472 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.1
  exact c6472

theorem publicBatchWrapper86_f1005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 47) = a (.virt 2203) - a (.virt 17206) := by
  have c6473 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.1
  have c6474 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6475 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_11
  simp only [← c6473, ← c6474, k3, ← c6475] at e_94_11
  have hr := e_94_11
  linear_combination hr

theorem publicBatchWrapper86_f1006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 79) = a (.wire 12 31) * a (.wire 94 47) := by
  have c6476 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6477 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6478 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_93_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row93 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_93_19
  simp only [← c6476, ← c6477, ← c6478] at e_93_19
  have hr := e_93_19
  linear_combination hr

theorem publicBatchWrapper86_f1007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 93 79) = a (.virt 200) := by
  have c6479 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6479

theorem publicBatchWrapper86_f1008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 51) = a (.virt 2204) - a (.virt 17207) := by
  have c6480 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6481 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6482 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_12
  simp only [← c6480, ← c6481, k3, ← c6482] at e_94_12
  have hr := e_94_12
  linear_combination hr

theorem publicBatchWrapper86_f1009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 3) = a (.wire 12 31) * a (.wire 94 51) := by
  have c6483 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6484 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6485 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_0
  simp only [← c6483, ← c6484, ← c6485] at e_95_0
  have hr := e_95_0
  linear_combination hr

theorem publicBatchWrapper86_f1010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 3) = a (.virt 200) := by
  have c6486 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6486

theorem publicBatchWrapper86_f1011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 55) = a (.virt 2205) - a (.virt 17208) := by
  have c6487 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6488 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6489 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_13
  simp only [← c6487, ← c6488, k3, ← c6489] at e_94_13
  have hr := e_94_13
  linear_combination hr

theorem publicBatchWrapper86_f1012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 7) = a (.wire 12 31) * a (.wire 94 55) := by
  have c6490 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6491 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6492 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_1
  simp only [← c6490, ← c6491, ← c6492] at e_95_1
  have hr := e_95_1
  linear_combination hr

theorem publicBatchWrapper86_f1013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 7) = a (.virt 200) := by
  have c6493 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6493

theorem publicBatchWrapper86_f1014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 59) = a (.virt 2206) - a (.virt 17209) := by
  have c6494 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6495 := (publicBatchWrapper86_copies202 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6496 := (publicBatchWrapper86_copies203 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_14
  simp only [← c6494, ← c6495, k3, ← c6496] at e_94_14
  have hr := e_94_14
  linear_combination hr

theorem publicBatchWrapper86_f1015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 11) = a (.wire 12 31) * a (.wire 94 59) := by
  have c6497 := (publicBatchWrapper86_copies203 a h).2.1
  have c6498 := (publicBatchWrapper86_copies203 a h).2.2.1
  have c6499 := (publicBatchWrapper86_copies203 a h).2.2.2.1
  have e_95_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_2
  simp only [← c6497, ← c6498, ← c6499] at e_95_2
  have hr := e_95_2
  linear_combination hr

theorem publicBatchWrapper86_f1016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 11) = a (.virt 200) := by
  have c6500 := (publicBatchWrapper86_copies203 a h).2.2.2.2.1
  exact c6500

theorem publicBatchWrapper86_f1017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 63) = a (.virt 2207) - a (.virt 17210) := by
  have c6501 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.1
  have c6502 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.1
  have c6503 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_15
  simp only [← c6501, ← c6502, k3, ← c6503] at e_94_15
  have hr := e_94_15
  linear_combination hr

theorem publicBatchWrapper86_f1018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 15) = a (.wire 12 31) * a (.wire 94 63) := by
  have c6504 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.1
  have c6505 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.1
  have c6506 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_95_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_3
  simp only [← c6504, ← c6505, ← c6506] at e_95_3
  have hr := e_95_3
  linear_combination hr

theorem publicBatchWrapper86_f1019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 15) = a (.virt 200) := by
  have c6507 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c6507

theorem publicBatchWrapper86_f1020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 67) = a (.virt 2208) - a (.virt 17211) := by
  have c6508 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6509 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6510 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_16
  simp only [← c6508, ← c6509, k3, ← c6510] at e_94_16
  have hr := e_94_16
  linear_combination hr

theorem publicBatchWrapper86_f1021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 19) = a (.wire 12 31) * a (.wire 94 67) := by
  have c6511 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6512 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6513 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_4
  simp only [← c6511, ← c6512, ← c6513] at e_95_4
  have hr := e_95_4
  linear_combination hr

theorem publicBatchWrapper86_f1022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 19) = a (.virt 200) := by
  have c6514 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6514

theorem publicBatchWrapper86_f1023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 71) = a (.virt 2209) - a (.virt 17212) := by
  have c6515 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6516 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6517 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_17
  simp only [← c6515, ← c6516, k3, ← c6517] at e_94_17
  have hr := e_94_17
  linear_combination hr

theorem publicBatchWrapper86_f1024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 23) = a (.wire 12 31) * a (.wire 94 71) := by
  have c6518 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6519 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6520 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_5
  simp only [← c6518, ← c6519, ← c6520] at e_95_5
  have hr := e_95_5
  linear_combination hr

theorem publicBatchWrapper86_f1025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 23) = a (.virt 200) := by
  have c6521 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6521

theorem publicBatchWrapper86_f1026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 75) = a (.virt 2403) - a (.virt 17206) := by
  have c6522 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6523 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6524 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_18
  simp only [← c6522, ← c6523, k3, ← c6524] at e_94_18
  have hr := e_94_18
  linear_combination hr

theorem publicBatchWrapper86_f1027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 27) = a (.wire 12 67) * a (.wire 94 75) := by
  have c6525 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6526 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6527 := (publicBatchWrapper86_copies203 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_95_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_6
  simp only [← c6525, ← c6526, ← c6527] at e_95_6
  have hr := e_95_6
  linear_combination hr

theorem publicBatchWrapper86_f1028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 27) = a (.virt 200) := by
  have c6528 := (publicBatchWrapper86_copies204 a h).1
  exact c6528

theorem publicBatchWrapper86_f1029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 94 79) = a (.virt 2404) - a (.virt 17207) := by
  have c6529 := (publicBatchWrapper86_copies204 a h).2.1
  have c6530 := (publicBatchWrapper86_copies204 a h).2.2.1
  have c6531 := (publicBatchWrapper86_copies204 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_94_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row94 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_94_19
  simp only [← c6529, ← c6530, k3, ← c6531] at e_94_19
  have hr := e_94_19
  linear_combination hr

theorem publicBatchWrapper86_f1030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 31) = a (.wire 12 67) * a (.wire 94 79) := by
  have c6532 := (publicBatchWrapper86_copies204 a h).2.2.2.2.1
  have c6533 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.1
  have c6534 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.1
  have e_95_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_7
  simp only [← c6532, ← c6533, ← c6534] at e_95_7
  have hr := e_95_7
  linear_combination hr

theorem publicBatchWrapper86_f1031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 31) = a (.virt 200) := by
  have c6535 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.1
  exact c6535

theorem publicBatchWrapper86_f1032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 3) = a (.virt 2405) - a (.virt 17208) := by
  have c6536 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.1
  have c6537 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.1
  have c6538 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_0
  simp only [← c6536, ← c6537, k3, ← c6538] at e_96_0
  have hr := e_96_0
  linear_combination hr

theorem publicBatchWrapper86_f1033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 35) = a (.wire 12 67) * a (.wire 96 3) := by
  have c6539 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6540 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6541 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_8
  simp only [← c6539, ← c6540, ← c6541] at e_95_8
  have hr := e_95_8
  linear_combination hr

theorem publicBatchWrapper86_f1034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 35) = a (.virt 200) := by
  have c6542 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6542

theorem publicBatchWrapper86_f1035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 7) = a (.virt 2406) - a (.virt 17209) := by
  have c6543 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6544 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6545 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_1
  simp only [← c6543, ← c6544, k3, ← c6545] at e_96_1
  have hr := e_96_1
  linear_combination hr

theorem publicBatchWrapper86_f1036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 39) = a (.wire 12 67) * a (.wire 96 7) := by
  have c6546 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6547 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6548 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_9
  simp only [← c6546, ← c6547, ← c6548] at e_95_9
  have hr := e_95_9
  linear_combination hr

theorem publicBatchWrapper86_f1037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 39) = a (.virt 200) := by
  have c6549 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6549

theorem publicBatchWrapper86_f1038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 11) = a (.virt 2407) - a (.virt 17210) := by
  have c6550 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6551 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6552 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_2
  simp only [← c6550, ← c6551, k3, ← c6552] at e_96_2
  have hr := e_96_2
  linear_combination hr

theorem publicBatchWrapper86_f1039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 43) = a (.wire 12 67) * a (.wire 96 11) := by
  have c6553 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6554 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6555 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_10
  simp only [← c6553, ← c6554, ← c6555] at e_95_10
  have hr := e_95_10
  linear_combination hr

theorem publicBatchWrapper86_f1040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 43) = a (.virt 200) := by
  have c6556 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6556

theorem publicBatchWrapper86_f1041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 15) = a (.virt 2408) - a (.virt 17211) := by
  have c6557 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6558 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6559 := (publicBatchWrapper86_copies204 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_3
  simp only [← c6557, ← c6558, k3, ← c6559] at e_96_3
  have hr := e_96_3
  linear_combination hr

theorem publicBatchWrapper86_f1042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 47) = a (.wire 12 67) * a (.wire 96 15) := by
  have c6560 := (publicBatchWrapper86_copies205 a h).1
  have c6561 := (publicBatchWrapper86_copies205 a h).2.1
  have c6562 := (publicBatchWrapper86_copies205 a h).2.2.1
  have e_95_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_11
  simp only [← c6560, ← c6561, ← c6562] at e_95_11
  have hr := e_95_11
  linear_combination hr

theorem publicBatchWrapper86_f1043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 47) = a (.virt 200) := by
  have c6563 := (publicBatchWrapper86_copies205 a h).2.2.2.1
  exact c6563

theorem publicBatchWrapper86_f1044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 19) = a (.virt 2409) - a (.virt 17212) := by
  have c6564 := (publicBatchWrapper86_copies205 a h).2.2.2.2.1
  have c6565 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.1
  have c6566 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_4
  simp only [← c6564, ← c6565, k3, ← c6566] at e_96_4
  have hr := e_96_4
  linear_combination hr

theorem publicBatchWrapper86_f1045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 51) = a (.wire 12 67) * a (.wire 96 19) := by
  have c6567 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.1
  have c6568 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.1
  have c6569 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.1
  have e_95_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_12
  simp only [← c6567, ← c6568, ← c6569] at e_95_12
  have hr := e_95_12
  linear_combination hr

theorem publicBatchWrapper86_f1046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 51) = a (.virt 200) := by
  have c6570 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c6570

theorem publicBatchWrapper86_f1047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 23) = a (.virt 2603) - a (.virt 17206) := by
  have c6571 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6572 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6573 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_5
  simp only [← c6571, ← c6572, k3, ← c6573] at e_96_5
  have hr := e_96_5
  linear_combination hr

theorem publicBatchWrapper86_f1048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 55) = a (.wire 15 23) * a (.wire 96 23) := by
  have c6574 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6575 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6576 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_13
  simp only [← c6574, ← c6575, ← c6576] at e_95_13
  have hr := e_95_13
  linear_combination hr

theorem publicBatchWrapper86_f1049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 55) = a (.virt 200) := by
  have c6577 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6577

theorem publicBatchWrapper86_f1050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 27) = a (.virt 2604) - a (.virt 17207) := by
  have c6578 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6579 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6580 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_6
  simp only [← c6578, ← c6579, k3, ← c6580] at e_96_6
  have hr := e_96_6
  linear_combination hr

theorem publicBatchWrapper86_f1051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 59) = a (.wire 15 23) * a (.wire 96 27) := by
  have c6581 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6582 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6583 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_14
  simp only [← c6581, ← c6582, ← c6583] at e_95_14
  have hr := e_95_14
  linear_combination hr

theorem publicBatchWrapper86_f1052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 59) = a (.virt 200) := by
  have c6584 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6584

theorem publicBatchWrapper86_f1053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 31) = a (.virt 2605) - a (.virt 17208) := by
  have c6585 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6586 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6587 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_7
  simp only [← c6585, ← c6586, k3, ← c6587] at e_96_7
  have hr := e_96_7
  linear_combination hr

theorem publicBatchWrapper86_f1054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 63) = a (.wire 15 23) * a (.wire 96 31) := by
  have c6588 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6589 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6590 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_15
  simp only [← c6588, ← c6589, ← c6590] at e_95_15
  have hr := e_95_15
  linear_combination hr

theorem publicBatchWrapper86_f1055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 63) = a (.virt 200) := by
  have c6591 := (publicBatchWrapper86_copies205 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c6591

theorem publicBatchWrapper86_f1056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 35) = a (.virt 2606) - a (.virt 17209) := by
  have c6592 := (publicBatchWrapper86_copies206 a h).1
  have c6593 := (publicBatchWrapper86_copies206 a h).2.1
  have c6594 := (publicBatchWrapper86_copies206 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_8
  simp only [← c6592, ← c6593, k3, ← c6594] at e_96_8
  have hr := e_96_8
  linear_combination hr

theorem publicBatchWrapper86_f1057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 67) = a (.wire 15 23) * a (.wire 96 35) := by
  have c6595 := (publicBatchWrapper86_copies206 a h).2.2.2.1
  have c6596 := (publicBatchWrapper86_copies206 a h).2.2.2.2.1
  have c6597 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.1
  have e_95_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_16
  simp only [← c6595, ← c6596, ← c6597] at e_95_16
  have hr := e_95_16
  linear_combination hr

theorem publicBatchWrapper86_f1058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 67) = a (.virt 200) := by
  have c6598 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.1
  exact c6598

theorem publicBatchWrapper86_f1059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 39) = a (.virt 2607) - a (.virt 17210) := by
  have c6599 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.1
  have c6600 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.1
  have c6601 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_9
  simp only [← c6599, ← c6600, k3, ← c6601] at e_96_9
  have hr := e_96_9
  linear_combination hr

theorem publicBatchWrapper86_f1060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 71) = a (.wire 15 23) * a (.wire 96 39) := by
  have c6602 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6603 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6604 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_17
  simp only [← c6602, ← c6603, ← c6604] at e_95_17
  have hr := e_95_17
  linear_combination hr

theorem publicBatchWrapper86_f1061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 71) = a (.virt 200) := by
  have c6605 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6605

theorem publicBatchWrapper86_f1062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 43) = a (.virt 2608) - a (.virt 17211) := by
  have c6606 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6607 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6608 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_10
  simp only [← c6606, ← c6607, k3, ← c6608] at e_96_10
  have hr := e_96_10
  linear_combination hr

theorem publicBatchWrapper86_f1063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 75) = a (.wire 15 23) * a (.wire 96 43) := by
  have c6609 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6610 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6611 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_18
  simp only [← c6609, ← c6610, ← c6611] at e_95_18
  have hr := e_95_18
  linear_combination hr

theorem publicBatchWrapper86_f1064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 75) = a (.virt 200) := by
  have c6612 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6612

theorem publicBatchWrapper86_f1065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 47) = a (.virt 2609) - a (.virt 17212) := by
  have c6613 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6614 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6615 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_11
  simp only [← c6613, ← c6614, k3, ← c6615] at e_96_11
  have hr := e_96_11
  linear_combination hr

theorem publicBatchWrapper86_f1066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 79) = a (.wire 15 23) * a (.wire 96 47) := by
  have c6616 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6617 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6618 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_95_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row95 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_95_19
  simp only [← c6616, ← c6617, ← c6618] at e_95_19
  have hr := e_95_19
  linear_combination hr

theorem publicBatchWrapper86_f1067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 95 79) = a (.virt 200) := by
  have c6619 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6619

theorem publicBatchWrapper86_f1068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 51) = a (.virt 2803) - a (.virt 17206) := by
  have c6620 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6621 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6622 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_12
  simp only [← c6620, ← c6621, k3, ← c6622] at e_96_12
  have hr := e_96_12
  linear_combination hr

theorem publicBatchWrapper86_f1069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 3) = a (.wire 15 59) * a (.wire 96 51) := by
  have c6623 := (publicBatchWrapper86_copies206 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6624 := (publicBatchWrapper86_copies207 a h).1
  have c6625 := (publicBatchWrapper86_copies207 a h).2.1
  have e_97_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_0
  simp only [← c6623, ← c6624, ← c6625] at e_97_0
  have hr := e_97_0
  linear_combination hr

theorem publicBatchWrapper86_f1070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 3) = a (.virt 200) := by
  have c6626 := (publicBatchWrapper86_copies207 a h).2.2.1
  exact c6626

theorem publicBatchWrapper86_f1071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 55) = a (.virt 2804) - a (.virt 17207) := by
  have c6627 := (publicBatchWrapper86_copies207 a h).2.2.2.1
  have c6628 := (publicBatchWrapper86_copies207 a h).2.2.2.2.1
  have c6629 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_13
  simp only [← c6627, ← c6628, k3, ← c6629] at e_96_13
  have hr := e_96_13
  linear_combination hr

theorem publicBatchWrapper86_f1072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 7) = a (.wire 15 59) * a (.wire 96 55) := by
  have c6630 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.1
  have c6631 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.1
  have c6632 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.1
  have e_97_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_1
  simp only [← c6630, ← c6631, ← c6632] at e_97_1
  have hr := e_97_1
  linear_combination hr

theorem publicBatchWrapper86_f1073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 7) = a (.virt 200) := by
  have c6633 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.1
  exact c6633

theorem publicBatchWrapper86_f1074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 59) = a (.virt 2805) - a (.virt 17208) := by
  have c6634 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6635 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6636 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_14
  simp only [← c6634, ← c6635, k3, ← c6636] at e_96_14
  have hr := e_96_14
  linear_combination hr

theorem publicBatchWrapper86_f1075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 11) = a (.wire 15 59) * a (.wire 96 59) := by
  have c6637 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6638 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6639 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_2
  simp only [← c6637, ← c6638, ← c6639] at e_97_2
  have hr := e_97_2
  linear_combination hr

theorem publicBatchWrapper86_f1076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 11) = a (.virt 200) := by
  have c6640 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6640

theorem publicBatchWrapper86_f1077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 63) = a (.virt 2806) - a (.virt 17209) := by
  have c6641 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6642 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6643 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_15
  simp only [← c6641, ← c6642, k3, ← c6643] at e_96_15
  have hr := e_96_15
  linear_combination hr

theorem publicBatchWrapper86_f1078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 15) = a (.wire 15 59) * a (.wire 96 63) := by
  have c6644 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6645 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6646 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_3
  simp only [← c6644, ← c6645, ← c6646] at e_97_3
  have hr := e_97_3
  linear_combination hr

theorem publicBatchWrapper86_f1079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 15) = a (.virt 200) := by
  have c6647 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6647

theorem publicBatchWrapper86_f1080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 67) = a (.virt 2807) - a (.virt 17210) := by
  have c6648 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6649 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6650 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_16
  simp only [← c6648, ← c6649, k3, ← c6650] at e_96_16
  have hr := e_96_16
  linear_combination hr

theorem publicBatchWrapper86_f1081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 19) = a (.wire 15 59) * a (.wire 96 67) := by
  have c6651 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6652 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6653 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_4
  simp only [← c6651, ← c6652, ← c6653] at e_97_4
  have hr := e_97_4
  linear_combination hr

theorem publicBatchWrapper86_f1082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 19) = a (.virt 200) := by
  have c6654 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6654

theorem publicBatchWrapper86_f1083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 71) = a (.virt 2808) - a (.virt 17211) := by
  have c6655 := (publicBatchWrapper86_copies207 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6656 := (publicBatchWrapper86_copies208 a h).1
  have c6657 := (publicBatchWrapper86_copies208 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_17
  simp only [← c6655, ← c6656, k3, ← c6657] at e_96_17
  have hr := e_96_17
  linear_combination hr

theorem publicBatchWrapper86_f1084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 23) = a (.wire 15 59) * a (.wire 96 71) := by
  have c6658 := (publicBatchWrapper86_copies208 a h).2.2.1
  have c6659 := (publicBatchWrapper86_copies208 a h).2.2.2.1
  have c6660 := (publicBatchWrapper86_copies208 a h).2.2.2.2.1
  have e_97_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_5
  simp only [← c6658, ← c6659, ← c6660] at e_97_5
  have hr := e_97_5
  linear_combination hr

theorem publicBatchWrapper86_f1085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 23) = a (.virt 200) := by
  have c6661 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.1
  exact c6661

theorem publicBatchWrapper86_f1086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 75) = a (.virt 2809) - a (.virt 17212) := by
  have c6662 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.1
  have c6663 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.1
  have c6664 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_18
  simp only [← c6662, ← c6663, k3, ← c6664] at e_96_18
  have hr := e_96_18
  linear_combination hr

theorem publicBatchWrapper86_f1087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 27) = a (.wire 15 59) * a (.wire 96 75) := by
  have c6665 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.1
  have c6666 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6667 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_6
  simp only [← c6665, ← c6666, ← c6667] at e_97_6
  have hr := e_97_6
  linear_combination hr

theorem publicBatchWrapper86_f1088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 27) = a (.virt 200) := by
  have c6668 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6668

theorem publicBatchWrapper86_f1089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 96 79) = a (.virt 3003) - a (.virt 17206) := by
  have c6669 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6670 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6671 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_96_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row96 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_96_19
  simp only [← c6669, ← c6670, k3, ← c6671] at e_96_19
  have hr := e_96_19
  linear_combination hr

theorem publicBatchWrapper86_f1090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 31) = a (.wire 17 15) * a (.wire 96 79) := by
  have c6672 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6673 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6674 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_7
  simp only [← c6672, ← c6673, ← c6674] at e_97_7
  have hr := e_97_7
  linear_combination hr

theorem publicBatchWrapper86_f1091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 31) = a (.virt 200) := by
  have c6675 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6675

theorem publicBatchWrapper86_f1092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 3) = a (.virt 3004) - a (.virt 17207) := by
  have c6676 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6677 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6678 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_0
  simp only [← c6676, ← c6677, k3, ← c6678] at e_98_0
  have hr := e_98_0
  linear_combination hr

theorem publicBatchWrapper86_f1093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 35) = a (.wire 17 15) * a (.wire 98 3) := by
  have c6679 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6680 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6681 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_8
  simp only [← c6679, ← c6680, ← c6681] at e_97_8
  have hr := e_97_8
  linear_combination hr

theorem publicBatchWrapper86_f1094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 35) = a (.virt 200) := by
  have c6682 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6682

theorem publicBatchWrapper86_f1095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 7) = a (.virt 3005) - a (.virt 17208) := by
  have c6683 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6684 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6685 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_1
  simp only [← c6683, ← c6684, k3, ← c6685] at e_98_1
  have hr := e_98_1
  linear_combination hr

theorem publicBatchWrapper86_f1096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 39) = a (.wire 17 15) * a (.wire 98 7) := by
  have c6686 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6687 := (publicBatchWrapper86_copies208 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6688 := (publicBatchWrapper86_copies209 a h).1
  have e_97_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_9
  simp only [← c6686, ← c6687, ← c6688] at e_97_9
  have hr := e_97_9
  linear_combination hr

theorem publicBatchWrapper86_f1097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 39) = a (.virt 200) := by
  have c6689 := (publicBatchWrapper86_copies209 a h).2.1
  exact c6689

theorem publicBatchWrapper86_f1098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 11) = a (.virt 3006) - a (.virt 17209) := by
  have c6690 := (publicBatchWrapper86_copies209 a h).2.2.1
  have c6691 := (publicBatchWrapper86_copies209 a h).2.2.2.1
  have c6692 := (publicBatchWrapper86_copies209 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_2
  simp only [← c6690, ← c6691, k3, ← c6692] at e_98_2
  have hr := e_98_2
  linear_combination hr

theorem publicBatchWrapper86_f1099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 43) = a (.wire 17 15) * a (.wire 98 11) := by
  have c6693 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.1
  have c6694 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.1
  have c6695 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.1
  have e_97_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_10
  simp only [← c6693, ← c6694, ← c6695] at e_97_10
  have hr := e_97_10
  linear_combination hr

theorem publicBatchWrapper86_f1100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 43) = a (.virt 200) := by
  have c6696 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.1
  exact c6696

theorem publicBatchWrapper86_f1101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 15) = a (.virt 3007) - a (.virt 17210) := by
  have c6697 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.1
  have c6698 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6699 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_3
  simp only [← c6697, ← c6698, k3, ← c6699] at e_98_3
  have hr := e_98_3
  linear_combination hr

theorem publicBatchWrapper86_f1102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 47) = a (.wire 17 15) * a (.wire 98 15) := by
  have c6700 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6701 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6702 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_11
  simp only [← c6700, ← c6701, ← c6702] at e_97_11
  have hr := e_97_11
  linear_combination hr

theorem publicBatchWrapper86_f1103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 47) = a (.virt 200) := by
  have c6703 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6703

theorem publicBatchWrapper86_f1104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 19) = a (.virt 3008) - a (.virt 17211) := by
  have c6704 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6705 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6706 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_4
  simp only [← c6704, ← c6705, k3, ← c6706] at e_98_4
  have hr := e_98_4
  linear_combination hr

theorem publicBatchWrapper86_f1105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 51) = a (.wire 17 15) * a (.wire 98 19) := by
  have c6707 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6708 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6709 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_12
  simp only [← c6707, ← c6708, ← c6709] at e_97_12
  have hr := e_97_12
  linear_combination hr

theorem publicBatchWrapper86_f1106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 51) = a (.virt 200) := by
  have c6710 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6710

theorem publicBatchWrapper86_f1107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 23) = a (.virt 3009) - a (.virt 17212) := by
  have c6711 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6712 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6713 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_5
  simp only [← c6711, ← c6712, k3, ← c6713] at e_98_5
  have hr := e_98_5
  linear_combination hr

theorem publicBatchWrapper86_f1108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 55) = a (.wire 17 15) * a (.wire 98 23) := by
  have c6714 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6715 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6716 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_13
  simp only [← c6714, ← c6715, ← c6716] at e_97_13
  have hr := e_97_13
  linear_combination hr

theorem publicBatchWrapper86_f1109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 55) = a (.virt 200) := by
  have c6717 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6717

theorem publicBatchWrapper86_f1110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 27) = a (.virt 3203) - a (.virt 17206) := by
  have c6718 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6719 := (publicBatchWrapper86_copies209 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6720 := (publicBatchWrapper86_copies210 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_6
  simp only [← c6718, ← c6719, k3, ← c6720] at e_98_6
  have hr := e_98_6
  linear_combination hr

theorem publicBatchWrapper86_f1111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 59) = a (.wire 17 51) * a (.wire 98 27) := by
  have c6721 := (publicBatchWrapper86_copies210 a h).2.1
  have c6722 := (publicBatchWrapper86_copies210 a h).2.2.1
  have c6723 := (publicBatchWrapper86_copies210 a h).2.2.2.1
  have e_97_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_14
  simp only [← c6721, ← c6722, ← c6723] at e_97_14
  have hr := e_97_14
  linear_combination hr

theorem publicBatchWrapper86_f1112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 59) = a (.virt 200) := by
  have c6724 := (publicBatchWrapper86_copies210 a h).2.2.2.2.1
  exact c6724

theorem publicBatchWrapper86_f1113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 31) = a (.virt 3204) - a (.virt 17207) := by
  have c6725 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.1
  have c6726 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.1
  have c6727 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_7
  simp only [← c6725, ← c6726, k3, ← c6727] at e_98_7
  have hr := e_98_7
  linear_combination hr

theorem publicBatchWrapper86_f1114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 63) = a (.wire 17 51) * a (.wire 98 31) := by
  have c6728 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.1
  have c6729 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.1
  have c6730 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_97_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_15
  simp only [← c6728, ← c6729, ← c6730] at e_97_15
  have hr := e_97_15
  linear_combination hr

theorem publicBatchWrapper86_f1115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 63) = a (.virt 200) := by
  have c6731 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c6731

theorem publicBatchWrapper86_f1116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 35) = a (.virt 3205) - a (.virt 17208) := by
  have c6732 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6733 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6734 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_8
  simp only [← c6732, ← c6733, k3, ← c6734] at e_98_8
  have hr := e_98_8
  linear_combination hr

theorem publicBatchWrapper86_f1117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 67) = a (.wire 17 51) * a (.wire 98 35) := by
  have c6735 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6736 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6737 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_16
  simp only [← c6735, ← c6736, ← c6737] at e_97_16
  have hr := e_97_16
  linear_combination hr

theorem publicBatchWrapper86_f1118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 67) = a (.virt 200) := by
  have c6738 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6738

theorem publicBatchWrapper86_f1119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 39) = a (.virt 3206) - a (.virt 17209) := by
  have c6739 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6740 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6741 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_9
  simp only [← c6739, ← c6740, k3, ← c6741] at e_98_9
  have hr := e_98_9
  linear_combination hr

theorem publicBatchWrapper86_f1120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 71) = a (.wire 17 51) * a (.wire 98 39) := by
  have c6742 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6743 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6744 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_97_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_17
  simp only [← c6742, ← c6743, ← c6744] at e_97_17
  have hr := e_97_17
  linear_combination hr

theorem publicBatchWrapper86_f1121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 71) = a (.virt 200) := by
  have c6745 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6745

theorem publicBatchWrapper86_f1122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 43) = a (.virt 3207) - a (.virt 17210) := by
  have c6746 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6747 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6748 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_10
  simp only [← c6746, ← c6747, k3, ← c6748] at e_98_10
  have hr := e_98_10
  linear_combination hr

theorem publicBatchWrapper86_f1123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 75) = a (.wire 17 51) * a (.wire 98 43) := by
  have c6749 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6750 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6751 := (publicBatchWrapper86_copies210 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_97_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_18
  simp only [← c6749, ← c6750, ← c6751] at e_97_18
  have hr := e_97_18
  linear_combination hr

theorem publicBatchWrapper86_f1124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 75) = a (.virt 200) := by
  have c6752 := (publicBatchWrapper86_copies211 a h).1
  exact c6752

theorem publicBatchWrapper86_f1125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 47) = a (.virt 3208) - a (.virt 17211) := by
  have c6753 := (publicBatchWrapper86_copies211 a h).2.1
  have c6754 := (publicBatchWrapper86_copies211 a h).2.2.1
  have c6755 := (publicBatchWrapper86_copies211 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_11
  simp only [← c6753, ← c6754, k3, ← c6755] at e_98_11
  have hr := e_98_11
  linear_combination hr

theorem publicBatchWrapper86_f1126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 79) = a (.wire 17 51) * a (.wire 98 47) := by
  have c6756 := (publicBatchWrapper86_copies211 a h).2.2.2.2.1
  have c6757 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.1
  have c6758 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.1
  have e_97_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row97 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_97_19
  simp only [← c6756, ← c6757, ← c6758] at e_97_19
  have hr := e_97_19
  linear_combination hr

theorem publicBatchWrapper86_f1127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 97 79) = a (.virt 200) := by
  have c6759 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.1
  exact c6759

theorem publicBatchWrapper86_f1128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 51) = a (.virt 3209) - a (.virt 17212) := by
  have c6760 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.1
  have c6761 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.1
  have c6762 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_12
  simp only [← c6760, ← c6761, k3, ← c6762] at e_98_12
  have hr := e_98_12
  linear_combination hr

theorem publicBatchWrapper86_f1129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 3) = a (.wire 17 51) * a (.wire 98 51) := by
  have c6763 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6764 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6765 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_0
  simp only [← c6763, ← c6764, ← c6765] at e_99_0
  have hr := e_99_0
  linear_combination hr

theorem publicBatchWrapper86_f1130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 3) = a (.virt 200) := by
  have c6766 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6766

theorem publicBatchWrapper86_f1131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 55) = a (.virt 3403) - a (.virt 17206) := by
  have c6767 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6768 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6769 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_13
  simp only [← c6767, ← c6768, k3, ← c6769] at e_98_13
  have hr := e_98_13
  linear_combination hr

theorem publicBatchWrapper86_f1132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 7) = a (.wire 19 7) * a (.wire 98 55) := by
  have c6770 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6771 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6772 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_1
  simp only [← c6770, ← c6771, ← c6772] at e_99_1
  have hr := e_99_1
  linear_combination hr

theorem publicBatchWrapper86_f1133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 7) = a (.virt 200) := by
  have c6773 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6773

theorem publicBatchWrapper86_f1134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 59) = a (.virt 3404) - a (.virt 17207) := by
  have c6774 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6775 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6776 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_14
  simp only [← c6774, ← c6775, k3, ← c6776] at e_98_14
  have hr := e_98_14
  linear_combination hr

theorem publicBatchWrapper86_f1135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 11) = a (.wire 19 7) * a (.wire 98 59) := by
  have c6777 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6778 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6779 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_2
  simp only [← c6777, ← c6778, ← c6779] at e_99_2
  have hr := e_99_2
  linear_combination hr

theorem publicBatchWrapper86_f1136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 11) = a (.virt 200) := by
  have c6780 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6780

theorem publicBatchWrapper86_f1137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 63) = a (.virt 3405) - a (.virt 17208) := by
  have c6781 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6782 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6783 := (publicBatchWrapper86_copies211 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_15
  simp only [← c6781, ← c6782, k3, ← c6783] at e_98_15
  have hr := e_98_15
  linear_combination hr

theorem publicBatchWrapper86_f1138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 15) = a (.wire 19 7) * a (.wire 98 63) := by
  have c6784 := (publicBatchWrapper86_copies212 a h).1
  have c6785 := (publicBatchWrapper86_copies212 a h).2.1
  have c6786 := (publicBatchWrapper86_copies212 a h).2.2.1
  have e_99_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_3
  simp only [← c6784, ← c6785, ← c6786] at e_99_3
  have hr := e_99_3
  linear_combination hr

theorem publicBatchWrapper86_f1139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 15) = a (.virt 200) := by
  have c6787 := (publicBatchWrapper86_copies212 a h).2.2.2.1
  exact c6787

theorem publicBatchWrapper86_f1140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 67) = a (.virt 3406) - a (.virt 17209) := by
  have c6788 := (publicBatchWrapper86_copies212 a h).2.2.2.2.1
  have c6789 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.1
  have c6790 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_16
  simp only [← c6788, ← c6789, k3, ← c6790] at e_98_16
  have hr := e_98_16
  linear_combination hr

theorem publicBatchWrapper86_f1141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 19) = a (.wire 19 7) * a (.wire 98 67) := by
  have c6791 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.1
  have c6792 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.1
  have c6793 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.1
  have e_99_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_4
  simp only [← c6791, ← c6792, ← c6793] at e_99_4
  have hr := e_99_4
  linear_combination hr

theorem publicBatchWrapper86_f1142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 19) = a (.virt 200) := by
  have c6794 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c6794

theorem publicBatchWrapper86_f1143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 71) = a (.virt 3407) - a (.virt 17210) := by
  have c6795 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6796 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6797 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_17
  simp only [← c6795, ← c6796, k3, ← c6797] at e_98_17
  have hr := e_98_17
  linear_combination hr

theorem publicBatchWrapper86_f1144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 23) = a (.wire 19 7) * a (.wire 98 71) := by
  have c6798 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6799 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6800 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_5
  simp only [← c6798, ← c6799, ← c6800] at e_99_5
  have hr := e_99_5
  linear_combination hr

theorem publicBatchWrapper86_f1145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 23) = a (.virt 200) := by
  have c6801 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6801

theorem publicBatchWrapper86_f1146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 75) = a (.virt 3408) - a (.virt 17211) := by
  have c6802 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6803 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6804 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_18
  simp only [← c6802, ← c6803, k3, ← c6804] at e_98_18
  have hr := e_98_18
  linear_combination hr

theorem publicBatchWrapper86_f1147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 27) = a (.wire 19 7) * a (.wire 98 75) := by
  have c6805 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6806 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6807 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_6
  simp only [← c6805, ← c6806, ← c6807] at e_99_6
  have hr := e_99_6
  linear_combination hr

theorem publicBatchWrapper86_f1148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 27) = a (.virt 200) := by
  have c6808 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6808

theorem publicBatchWrapper86_f1149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 98 79) = a (.virt 3409) - a (.virt 17212) := by
  have c6809 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6810 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6811 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_98_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row98 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_98_19
  simp only [← c6809, ← c6810, k3, ← c6811] at e_98_19
  have hr := e_98_19
  linear_combination hr

theorem publicBatchWrapper86_f1150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 31) = a (.wire 19 7) * a (.wire 98 79) := by
  have c6812 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6813 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6814 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_7
  simp only [← c6812, ← c6813, ← c6814] at e_99_7
  have hr := e_99_7
  linear_combination hr

theorem publicBatchWrapper86_f1151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 31) = a (.virt 200) := by
  have c6815 := (publicBatchWrapper86_copies212 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c6815

theorem publicBatchWrapper86_f1152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 3) = a (.virt 3603) - a (.virt 17206) := by
  have c6816 := (publicBatchWrapper86_copies213 a h).1
  have c6817 := (publicBatchWrapper86_copies213 a h).2.1
  have c6818 := (publicBatchWrapper86_copies213 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_0
  simp only [← c6816, ← c6817, k3, ← c6818] at e_100_0
  have hr := e_100_0
  linear_combination hr

theorem publicBatchWrapper86_f1153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 35) = a (.wire 19 43) * a (.wire 100 3) := by
  have c6819 := (publicBatchWrapper86_copies213 a h).2.2.2.1
  have c6820 := (publicBatchWrapper86_copies213 a h).2.2.2.2.1
  have c6821 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.1
  have e_99_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_8
  simp only [← c6819, ← c6820, ← c6821] at e_99_8
  have hr := e_99_8
  linear_combination hr

theorem publicBatchWrapper86_f1154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 35) = a (.virt 200) := by
  have c6822 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.1
  exact c6822

theorem publicBatchWrapper86_f1155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 7) = a (.virt 3604) - a (.virt 17207) := by
  have c6823 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.1
  have c6824 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.1
  have c6825 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_1
  simp only [← c6823, ← c6824, k3, ← c6825] at e_100_1
  have hr := e_100_1
  linear_combination hr

theorem publicBatchWrapper86_f1156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 39) = a (.wire 19 43) * a (.wire 100 7) := by
  have c6826 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6827 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6828 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_9
  simp only [← c6826, ← c6827, ← c6828] at e_99_9
  have hr := e_99_9
  linear_combination hr

theorem publicBatchWrapper86_f1157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 39) = a (.virt 200) := by
  have c6829 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6829

theorem publicBatchWrapper86_f1158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 11) = a (.virt 3605) - a (.virt 17208) := by
  have c6830 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6831 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6832 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_2
  simp only [← c6830, ← c6831, k3, ← c6832] at e_100_2
  have hr := e_100_2
  linear_combination hr

theorem publicBatchWrapper86_f1159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 43) = a (.wire 19 43) * a (.wire 100 11) := by
  have c6833 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6834 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6835 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_10
  simp only [← c6833, ← c6834, ← c6835] at e_99_10
  have hr := e_99_10
  linear_combination hr

theorem publicBatchWrapper86_f1160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 43) = a (.virt 200) := by
  have c6836 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6836

theorem publicBatchWrapper86_f1161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 15) = a (.virt 3606) - a (.virt 17209) := by
  have c6837 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6838 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6839 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_3
  simp only [← c6837, ← c6838, k3, ← c6839] at e_100_3
  have hr := e_100_3
  linear_combination hr

theorem publicBatchWrapper86_f1162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 47) = a (.wire 19 43) * a (.wire 100 15) := by
  have c6840 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6841 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6842 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_11
  simp only [← c6840, ← c6841, ← c6842] at e_99_11
  have hr := e_99_11
  linear_combination hr

theorem publicBatchWrapper86_f1163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 47) = a (.virt 200) := by
  have c6843 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6843

theorem publicBatchWrapper86_f1164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 19) = a (.virt 3607) - a (.virt 17210) := by
  have c6844 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6845 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6846 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_4
  simp only [← c6844, ← c6845, k3, ← c6846] at e_100_4
  have hr := e_100_4
  linear_combination hr

theorem publicBatchWrapper86_f1165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 51) = a (.wire 19 43) * a (.wire 100 19) := by
  have c6847 := (publicBatchWrapper86_copies213 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6848 := (publicBatchWrapper86_copies214 a h).1
  have c6849 := (publicBatchWrapper86_copies214 a h).2.1
  have e_99_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_12
  simp only [← c6847, ← c6848, ← c6849] at e_99_12
  have hr := e_99_12
  linear_combination hr

theorem publicBatchWrapper86_f1166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 51) = a (.virt 200) := by
  have c6850 := (publicBatchWrapper86_copies214 a h).2.2.1
  exact c6850

theorem publicBatchWrapper86_f1167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 23) = a (.virt 3608) - a (.virt 17211) := by
  have c6851 := (publicBatchWrapper86_copies214 a h).2.2.2.1
  have c6852 := (publicBatchWrapper86_copies214 a h).2.2.2.2.1
  have c6853 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_5
  simp only [← c6851, ← c6852, k3, ← c6853] at e_100_5
  have hr := e_100_5
  linear_combination hr

theorem publicBatchWrapper86_f1168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 55) = a (.wire 19 43) * a (.wire 100 23) := by
  have c6854 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.1
  have c6855 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.1
  have c6856 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.1
  have e_99_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_13
  simp only [← c6854, ← c6855, ← c6856] at e_99_13
  have hr := e_99_13
  linear_combination hr

theorem publicBatchWrapper86_f1169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 55) = a (.virt 200) := by
  have c6857 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.1
  exact c6857

theorem publicBatchWrapper86_f1170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 27) = a (.virt 3609) - a (.virt 17212) := by
  have c6858 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6859 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6860 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_6
  simp only [← c6858, ← c6859, k3, ← c6860] at e_100_6
  have hr := e_100_6
  linear_combination hr

theorem publicBatchWrapper86_f1171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 59) = a (.wire 19 43) * a (.wire 100 27) := by
  have c6861 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6862 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6863 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_14
  simp only [← c6861, ← c6862, ← c6863] at e_99_14
  have hr := e_99_14
  linear_combination hr

theorem publicBatchWrapper86_f1172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 59) = a (.virt 200) := by
  have c6864 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6864

theorem publicBatchWrapper86_f1173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 31) = a (.virt 3803) - a (.virt 17206) := by
  have c6865 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6866 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6867 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_7
  simp only [← c6865, ← c6866, k3, ← c6867] at e_100_7
  have hr := e_100_7
  linear_combination hr

theorem publicBatchWrapper86_f1174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 63) = a (.wire 19 79) * a (.wire 100 31) := by
  have c6868 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6869 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6870 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_15
  simp only [← c6868, ← c6869, ← c6870] at e_99_15
  have hr := e_99_15
  linear_combination hr

theorem publicBatchWrapper86_f1175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 63) = a (.virt 200) := by
  have c6871 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6871

theorem publicBatchWrapper86_f1176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 35) = a (.virt 3804) - a (.virt 17207) := by
  have c6872 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6873 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6874 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_8
  simp only [← c6872, ← c6873, k3, ← c6874] at e_100_8
  have hr := e_100_8
  linear_combination hr

theorem publicBatchWrapper86_f1177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 67) = a (.wire 19 79) * a (.wire 100 35) := by
  have c6875 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6876 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6877 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_16
  simp only [← c6875, ← c6876, ← c6877] at e_99_16
  have hr := e_99_16
  linear_combination hr

theorem publicBatchWrapper86_f1178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 67) = a (.virt 200) := by
  have c6878 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6878

theorem publicBatchWrapper86_f1179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 39) = a (.virt 3805) - a (.virt 17208) := by
  have c6879 := (publicBatchWrapper86_copies214 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6880 := (publicBatchWrapper86_copies215 a h).1
  have c6881 := (publicBatchWrapper86_copies215 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_9
  simp only [← c6879, ← c6880, k3, ← c6881] at e_100_9
  have hr := e_100_9
  linear_combination hr

theorem publicBatchWrapper86_f1180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 71) = a (.wire 19 79) * a (.wire 100 39) := by
  have c6882 := (publicBatchWrapper86_copies215 a h).2.2.1
  have c6883 := (publicBatchWrapper86_copies215 a h).2.2.2.1
  have c6884 := (publicBatchWrapper86_copies215 a h).2.2.2.2.1
  have e_99_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_17
  simp only [← c6882, ← c6883, ← c6884] at e_99_17
  have hr := e_99_17
  linear_combination hr

theorem publicBatchWrapper86_f1181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 71) = a (.virt 200) := by
  have c6885 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.1
  exact c6885

theorem publicBatchWrapper86_f1182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 43) = a (.virt 3806) - a (.virt 17209) := by
  have c6886 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.1
  have c6887 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.1
  have c6888 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_10
  simp only [← c6886, ← c6887, k3, ← c6888] at e_100_10
  have hr := e_100_10
  linear_combination hr

theorem publicBatchWrapper86_f1183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 75) = a (.wire 19 79) * a (.wire 100 43) := by
  have c6889 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.1
  have c6890 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6891 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_18
  simp only [← c6889, ← c6890, ← c6891] at e_99_18
  have hr := e_99_18
  linear_combination hr

theorem publicBatchWrapper86_f1184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 75) = a (.virt 200) := by
  have c6892 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6892

theorem publicBatchWrapper86_f1185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 47) = a (.virt 3807) - a (.virt 17210) := by
  have c6893 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6894 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6895 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_11
  simp only [← c6893, ← c6894, k3, ← c6895] at e_100_11
  have hr := e_100_11
  linear_combination hr

theorem publicBatchWrapper86_f1186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 79) = a (.wire 19 79) * a (.wire 100 47) := by
  have c6896 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6897 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6898 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_99_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row99 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_99_19
  simp only [← c6896, ← c6897, ← c6898] at e_99_19
  have hr := e_99_19
  linear_combination hr

theorem publicBatchWrapper86_f1187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 99 79) = a (.virt 200) := by
  have c6899 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6899

theorem publicBatchWrapper86_f1188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 51) = a (.virt 3808) - a (.virt 17211) := by
  have c6900 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6901 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6902 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_12
  simp only [← c6900, ← c6901, k3, ← c6902] at e_100_12
  have hr := e_100_12
  linear_combination hr

theorem publicBatchWrapper86_f1189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 3) = a (.wire 19 79) * a (.wire 100 51) := by
  have c6903 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6904 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6905 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_0
  simp only [← c6903, ← c6904, ← c6905] at e_101_0
  have hr := e_101_0
  linear_combination hr

theorem publicBatchWrapper86_f1190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 3) = a (.virt 200) := by
  have c6906 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6906

theorem publicBatchWrapper86_f1191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 55) = a (.virt 3809) - a (.virt 17212) := by
  have c6907 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6908 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6909 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_13
  simp only [← c6907, ← c6908, k3, ← c6909] at e_100_13
  have hr := e_100_13
  linear_combination hr

theorem publicBatchWrapper86_f1192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 7) = a (.wire 19 79) * a (.wire 100 55) := by
  have c6910 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6911 := (publicBatchWrapper86_copies215 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6912 := (publicBatchWrapper86_copies216 a h).1
  have e_101_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_1
  simp only [← c6910, ← c6911, ← c6912] at e_101_1
  have hr := e_101_1
  linear_combination hr

theorem publicBatchWrapper86_f1193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 7) = a (.virt 200) := by
  have c6913 := (publicBatchWrapper86_copies216 a h).2.1
  exact c6913

theorem publicBatchWrapper86_f1194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 59) = a (.virt 4003) - a (.virt 17206) := by
  have c6914 := (publicBatchWrapper86_copies216 a h).2.2.1
  have c6915 := (publicBatchWrapper86_copies216 a h).2.2.2.1
  have c6916 := (publicBatchWrapper86_copies216 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_14
  simp only [← c6914, ← c6915, k3, ← c6916] at e_100_14
  have hr := e_100_14
  linear_combination hr

theorem publicBatchWrapper86_f1195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 11) = a (.wire 21 35) * a (.wire 100 59) := by
  have c6917 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.1
  have c6918 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.1
  have c6919 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.1
  have e_101_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_2
  simp only [← c6917, ← c6918, ← c6919] at e_101_2
  have hr := e_101_2
  linear_combination hr

theorem publicBatchWrapper86_f1196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 11) = a (.virt 200) := by
  have c6920 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.1
  exact c6920

theorem publicBatchWrapper86_f1197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 63) = a (.virt 4004) - a (.virt 17207) := by
  have c6921 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.1
  have c6922 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.1
  have c6923 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_15
  simp only [← c6921, ← c6922, k3, ← c6923] at e_100_15
  have hr := e_100_15
  linear_combination hr

theorem publicBatchWrapper86_f1198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 15) = a (.wire 21 35) * a (.wire 100 63) := by
  have c6924 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6925 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6926 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_3
  simp only [← c6924, ← c6925, ← c6926] at e_101_3
  have hr := e_101_3
  linear_combination hr

theorem publicBatchWrapper86_f1199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 15) = a (.virt 200) := by
  have c6927 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6927

theorem publicBatchWrapper86_f1200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 67) = a (.virt 4005) - a (.virt 17208) := by
  have c6928 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6929 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6930 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_16
  simp only [← c6928, ← c6929, k3, ← c6930] at e_100_16
  have hr := e_100_16
  linear_combination hr

theorem publicBatchWrapper86_f1201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 19) = a (.wire 21 35) * a (.wire 100 67) := by
  have c6931 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6932 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6933 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_4
  simp only [← c6931, ← c6932, ← c6933] at e_101_4
  have hr := e_101_4
  linear_combination hr

theorem publicBatchWrapper86_f1202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 19) = a (.virt 200) := by
  have c6934 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6934

theorem publicBatchWrapper86_f1203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 71) = a (.virt 4006) - a (.virt 17209) := by
  have c6935 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6936 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6937 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_17
  simp only [← c6935, ← c6936, k3, ← c6937] at e_100_17
  have hr := e_100_17
  linear_combination hr

theorem publicBatchWrapper86_f1204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 23) = a (.wire 21 35) * a (.wire 100 71) := by
  have c6938 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6939 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6940 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_5
  simp only [← c6938, ← c6939, ← c6940] at e_101_5
  have hr := e_101_5
  linear_combination hr

theorem publicBatchWrapper86_f1205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 23) = a (.virt 200) := by
  have c6941 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6941

theorem publicBatchWrapper86_f1206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 75) = a (.virt 4007) - a (.virt 17210) := by
  have c6942 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6943 := (publicBatchWrapper86_copies216 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c6944 := (publicBatchWrapper86_copies217 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_18
  simp only [← c6942, ← c6943, k3, ← c6944] at e_100_18
  have hr := e_100_18
  linear_combination hr

theorem publicBatchWrapper86_f1207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 27) = a (.wire 21 35) * a (.wire 100 75) := by
  have c6945 := (publicBatchWrapper86_copies217 a h).2.1
  have c6946 := (publicBatchWrapper86_copies217 a h).2.2.1
  have c6947 := (publicBatchWrapper86_copies217 a h).2.2.2.1
  have e_101_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_6
  simp only [← c6945, ← c6946, ← c6947] at e_101_6
  have hr := e_101_6
  linear_combination hr

theorem publicBatchWrapper86_f1208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 27) = a (.virt 200) := by
  have c6948 := (publicBatchWrapper86_copies217 a h).2.2.2.2.1
  exact c6948

theorem publicBatchWrapper86_f1209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 100 79) = a (.virt 4008) - a (.virt 17211) := by
  have c6949 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.1
  have c6950 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.1
  have c6951 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_100_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row100 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_100_19
  simp only [← c6949, ← c6950, k3, ← c6951] at e_100_19
  have hr := e_100_19
  linear_combination hr

theorem publicBatchWrapper86_f1210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 31) = a (.wire 21 35) * a (.wire 100 79) := by
  have c6952 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.1
  have c6953 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.1
  have c6954 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_101_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_7
  simp only [← c6952, ← c6953, ← c6954] at e_101_7
  have hr := e_101_7
  linear_combination hr

theorem publicBatchWrapper86_f1211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 31) = a (.virt 200) := by
  have c6955 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c6955

theorem publicBatchWrapper86_f1212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 3) = a (.virt 4009) - a (.virt 17212) := by
  have c6956 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6957 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6958 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_0
  simp only [← c6956, ← c6957, k3, ← c6958] at e_102_0
  have hr := e_102_0
  linear_combination hr

theorem publicBatchWrapper86_f1213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 35) = a (.wire 21 35) * a (.wire 102 3) := by
  have c6959 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6960 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6961 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_8
  simp only [← c6959, ← c6960, ← c6961] at e_101_8
  have hr := e_101_8
  linear_combination hr

theorem publicBatchWrapper86_f1214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 35) = a (.virt 200) := by
  have c6962 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6962

theorem publicBatchWrapper86_f1215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 7) = a (.virt 4203) - a (.virt 17206) := by
  have c6963 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6964 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6965 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_1
  simp only [← c6963, ← c6964, k3, ← c6965] at e_102_1
  have hr := e_102_1
  linear_combination hr

theorem publicBatchWrapper86_f1216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 39) = a (.wire 21 71) * a (.wire 102 7) := by
  have c6966 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6967 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6968 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_9
  simp only [← c6966, ← c6967, ← c6968] at e_101_9
  have hr := e_101_9
  linear_combination hr

theorem publicBatchWrapper86_f1217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 39) = a (.virt 200) := by
  have c6969 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6969

theorem publicBatchWrapper86_f1218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 11) = a (.virt 4204) - a (.virt 17207) := by
  have c6970 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6971 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6972 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_2
  simp only [← c6970, ← c6971, k3, ← c6972] at e_102_2
  have hr := e_102_2
  linear_combination hr

theorem publicBatchWrapper86_f1219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 43) = a (.wire 21 71) * a (.wire 102 11) := by
  have c6973 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6974 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6975 := (publicBatchWrapper86_copies217 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_101_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_10
  simp only [← c6973, ← c6974, ← c6975] at e_101_10
  have hr := e_101_10
  linear_combination hr

theorem publicBatchWrapper86_f1220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 43) = a (.virt 200) := by
  have c6976 := (publicBatchWrapper86_copies218 a h).1
  exact c6976

theorem publicBatchWrapper86_f1221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 15) = a (.virt 4205) - a (.virt 17208) := by
  have c6977 := (publicBatchWrapper86_copies218 a h).2.1
  have c6978 := (publicBatchWrapper86_copies218 a h).2.2.1
  have c6979 := (publicBatchWrapper86_copies218 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_3
  simp only [← c6977, ← c6978, k3, ← c6979] at e_102_3
  have hr := e_102_3
  linear_combination hr

theorem publicBatchWrapper86_f1222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 47) = a (.wire 21 71) * a (.wire 102 15) := by
  have c6980 := (publicBatchWrapper86_copies218 a h).2.2.2.2.1
  have c6981 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.1
  have c6982 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.1
  have e_101_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_11
  simp only [← c6980, ← c6981, ← c6982] at e_101_11
  have hr := e_101_11
  linear_combination hr

theorem publicBatchWrapper86_f1223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 47) = a (.virt 200) := by
  have c6983 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.1
  exact c6983

theorem publicBatchWrapper86_f1224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 19) = a (.virt 4206) - a (.virt 17209) := by
  have c6984 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.1
  have c6985 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.1
  have c6986 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_4
  simp only [← c6984, ← c6985, k3, ← c6986] at e_102_4
  have hr := e_102_4
  linear_combination hr

theorem publicBatchWrapper86_f1225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 51) = a (.wire 21 71) * a (.wire 102 19) := by
  have c6987 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c6988 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6989 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_12
  simp only [← c6987, ← c6988, ← c6989] at e_101_12
  have hr := e_101_12
  linear_combination hr

theorem publicBatchWrapper86_f1226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 51) = a (.virt 200) := by
  have c6990 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6990

theorem publicBatchWrapper86_f1227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 23) = a (.virt 4207) - a (.virt 17210) := by
  have c6991 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6992 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6993 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_5
  simp only [← c6991, ← c6992, k3, ← c6993] at e_102_5
  have hr := e_102_5
  linear_combination hr

theorem publicBatchWrapper86_f1228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 55) = a (.wire 21 71) * a (.wire 102 23) := by
  have c6994 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6995 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6996 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_13
  simp only [← c6994, ← c6995, ← c6996] at e_101_13
  have hr := e_101_13
  linear_combination hr

theorem publicBatchWrapper86_f1229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 55) = a (.virt 200) := by
  have c6997 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c6997

theorem publicBatchWrapper86_f1230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 27) = a (.virt 4208) - a (.virt 17211) := by
  have c6998 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c6999 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7000 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_6
  simp only [← c6998, ← c6999, k3, ← c7000] at e_102_6
  have hr := e_102_6
  linear_combination hr

theorem publicBatchWrapper86_f1231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 59) = a (.wire 21 71) * a (.wire 102 27) := by
  have c7001 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7002 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7003 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_14
  simp only [← c7001, ← c7002, ← c7003] at e_101_14
  have hr := e_101_14
  linear_combination hr

theorem publicBatchWrapper86_f1232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 59) = a (.virt 200) := by
  have c7004 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7004

theorem publicBatchWrapper86_f1233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 31) = a (.virt 4209) - a (.virt 17212) := by
  have c7005 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7006 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7007 := (publicBatchWrapper86_copies218 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_7
  simp only [← c7005, ← c7006, k3, ← c7007] at e_102_7
  have hr := e_102_7
  linear_combination hr

theorem publicBatchWrapper86_f1234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 63) = a (.wire 21 71) * a (.wire 102 31) := by
  have c7008 := (publicBatchWrapper86_copies219 a h).1
  have c7009 := (publicBatchWrapper86_copies219 a h).2.1
  have c7010 := (publicBatchWrapper86_copies219 a h).2.2.1
  have e_101_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_15
  simp only [← c7008, ← c7009, ← c7010] at e_101_15
  have hr := e_101_15
  linear_combination hr

theorem publicBatchWrapper86_f1235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 63) = a (.virt 200) := by
  have c7011 := (publicBatchWrapper86_copies219 a h).2.2.2.1
  exact c7011

theorem publicBatchWrapper86_f1236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 35) = a (.virt 4403) - a (.virt 17206) := by
  have c7012 := (publicBatchWrapper86_copies219 a h).2.2.2.2.1
  have c7013 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.1
  have c7014 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_8
  simp only [← c7012, ← c7013, k3, ← c7014] at e_102_8
  have hr := e_102_8
  linear_combination hr

theorem publicBatchWrapper86_f1237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 67) = a (.wire 23 27) * a (.wire 102 35) := by
  have c7015 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.1
  have c7016 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.1
  have c7017 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.1
  have e_101_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_16
  simp only [← c7015, ← c7016, ← c7017] at e_101_16
  have hr := e_101_16
  linear_combination hr

theorem publicBatchWrapper86_f1238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 67) = a (.virt 200) := by
  have c7018 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c7018

theorem publicBatchWrapper86_f1239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 39) = a (.virt 4404) - a (.virt 17207) := by
  have c7019 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7020 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7021 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_9
  simp only [← c7019, ← c7020, k3, ← c7021] at e_102_9
  have hr := e_102_9
  linear_combination hr

theorem publicBatchWrapper86_f1240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 71) = a (.wire 23 27) * a (.wire 102 39) := by
  have c7022 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7023 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7024 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_17
  simp only [← c7022, ← c7023, ← c7024] at e_101_17
  have hr := e_101_17
  linear_combination hr

theorem publicBatchWrapper86_f1241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 71) = a (.virt 200) := by
  have c7025 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7025

theorem publicBatchWrapper86_f1242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 43) = a (.virt 4405) - a (.virt 17208) := by
  have c7026 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7027 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7028 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_10
  simp only [← c7026, ← c7027, k3, ← c7028] at e_102_10
  have hr := e_102_10
  linear_combination hr

theorem publicBatchWrapper86_f1243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 75) = a (.wire 23 27) * a (.wire 102 43) := by
  have c7029 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7030 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7031 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_18
  simp only [← c7029, ← c7030, ← c7031] at e_101_18
  have hr := e_101_18
  linear_combination hr

theorem publicBatchWrapper86_f1244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 75) = a (.virt 200) := by
  have c7032 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7032

theorem publicBatchWrapper86_f1245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 47) = a (.virt 4406) - a (.virt 17209) := by
  have c7033 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7034 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7035 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_11
  simp only [← c7033, ← c7034, k3, ← c7035] at e_102_11
  have hr := e_102_11
  linear_combination hr

theorem publicBatchWrapper86_f1246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 79) = a (.wire 23 27) * a (.wire 102 47) := by
  have c7036 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7037 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7038 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_101_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row101 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_101_19
  simp only [← c7036, ← c7037, ← c7038] at e_101_19
  have hr := e_101_19
  linear_combination hr

theorem publicBatchWrapper86_f1247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 101 79) = a (.virt 200) := by
  have c7039 := (publicBatchWrapper86_copies219 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c7039

theorem publicBatchWrapper86_f1248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 51) = a (.virt 4407) - a (.virt 17210) := by
  have c7040 := (publicBatchWrapper86_copies220 a h).1
  have c7041 := (publicBatchWrapper86_copies220 a h).2.1
  have c7042 := (publicBatchWrapper86_copies220 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_12
  simp only [← c7040, ← c7041, k3, ← c7042] at e_102_12
  have hr := e_102_12
  linear_combination hr

theorem publicBatchWrapper86_f1249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 3) = a (.wire 23 27) * a (.wire 102 51) := by
  have c7043 := (publicBatchWrapper86_copies220 a h).2.2.2.1
  have c7044 := (publicBatchWrapper86_copies220 a h).2.2.2.2.1
  have c7045 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.1
  have e_103_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_0
  simp only [← c7043, ← c7044, ← c7045] at e_103_0
  have hr := e_103_0
  linear_combination hr

theorem publicBatchWrapper86_f1250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 3) = a (.virt 200) := by
  have c7046 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.1
  exact c7046

theorem publicBatchWrapper86_f1251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 55) = a (.virt 4408) - a (.virt 17211) := by
  have c7047 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.1
  have c7048 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.1
  have c7049 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_13
  simp only [← c7047, ← c7048, k3, ← c7049] at e_102_13
  have hr := e_102_13
  linear_combination hr

theorem publicBatchWrapper86_f1252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 7) = a (.wire 23 27) * a (.wire 102 55) := by
  have c7050 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7051 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7052 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_1
  simp only [← c7050, ← c7051, ← c7052] at e_103_1
  have hr := e_103_1
  linear_combination hr

theorem publicBatchWrapper86_f1253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 7) = a (.virt 200) := by
  have c7053 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7053

theorem publicBatchWrapper86_f1254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 59) = a (.virt 4409) - a (.virt 17212) := by
  have c7054 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7055 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7056 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_14
  simp only [← c7054, ← c7055, k3, ← c7056] at e_102_14
  have hr := e_102_14
  linear_combination hr

theorem publicBatchWrapper86_f1255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 11) = a (.wire 23 27) * a (.wire 102 59) := by
  have c7057 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7058 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7059 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_2
  simp only [← c7057, ← c7058, ← c7059] at e_103_2
  have hr := e_103_2
  linear_combination hr

theorem publicBatchWrapper86_f1256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 11) = a (.virt 200) := by
  have c7060 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7060

theorem publicBatchWrapper86_f1257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 63) = a (.virt 4603) - a (.virt 17206) := by
  have c7061 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7062 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7063 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_15
  simp only [← c7061, ← c7062, k3, ← c7063] at e_102_15
  have hr := e_102_15
  linear_combination hr

theorem publicBatchWrapper86_f1258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 15) = a (.wire 23 63) * a (.wire 102 63) := by
  have c7064 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7065 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7066 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_3
  simp only [← c7064, ← c7065, ← c7066] at e_103_3
  have hr := e_103_3
  linear_combination hr

theorem publicBatchWrapper86_f1259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 15) = a (.virt 200) := by
  have c7067 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7067

theorem publicBatchWrapper86_f1260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 67) = a (.virt 4604) - a (.virt 17207) := by
  have c7068 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7069 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7070 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_16
  simp only [← c7068, ← c7069, k3, ← c7070] at e_102_16
  have hr := e_102_16
  linear_combination hr

theorem publicBatchWrapper86_f1261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 19) = a (.wire 23 63) * a (.wire 102 67) := by
  have c7071 := (publicBatchWrapper86_copies220 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7072 := (publicBatchWrapper86_copies221 a h).1
  have c7073 := (publicBatchWrapper86_copies221 a h).2.1
  have e_103_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_4
  simp only [← c7071, ← c7072, ← c7073] at e_103_4
  have hr := e_103_4
  linear_combination hr

theorem publicBatchWrapper86_f1262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 19) = a (.virt 200) := by
  have c7074 := (publicBatchWrapper86_copies221 a h).2.2.1
  exact c7074

theorem publicBatchWrapper86_f1263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 71) = a (.virt 4605) - a (.virt 17208) := by
  have c7075 := (publicBatchWrapper86_copies221 a h).2.2.2.1
  have c7076 := (publicBatchWrapper86_copies221 a h).2.2.2.2.1
  have c7077 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_17
  simp only [← c7075, ← c7076, k3, ← c7077] at e_102_17
  have hr := e_102_17
  linear_combination hr

theorem publicBatchWrapper86_f1264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 23) = a (.wire 23 63) * a (.wire 102 71) := by
  have c7078 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.1
  have c7079 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.1
  have c7080 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.1
  have e_103_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_5
  simp only [← c7078, ← c7079, ← c7080] at e_103_5
  have hr := e_103_5
  linear_combination hr

theorem publicBatchWrapper86_f1265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 23) = a (.virt 200) := by
  have c7081 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.1
  exact c7081

theorem publicBatchWrapper86_f1266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 75) = a (.virt 4606) - a (.virt 17209) := by
  have c7082 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7083 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7084 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_18
  simp only [← c7082, ← c7083, k3, ← c7084] at e_102_18
  have hr := e_102_18
  linear_combination hr

theorem publicBatchWrapper86_f1267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 27) = a (.wire 23 63) * a (.wire 102 75) := by
  have c7085 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7086 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7087 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_6
  simp only [← c7085, ← c7086, ← c7087] at e_103_6
  have hr := e_103_6
  linear_combination hr

theorem publicBatchWrapper86_f1268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 27) = a (.virt 200) := by
  have c7088 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7088

theorem publicBatchWrapper86_f1269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 102 79) = a (.virt 4607) - a (.virt 17210) := by
  have c7089 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7090 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7091 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_102_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row102 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_102_19
  simp only [← c7089, ← c7090, k3, ← c7091] at e_102_19
  have hr := e_102_19
  linear_combination hr

theorem publicBatchWrapper86_f1270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 31) = a (.wire 23 63) * a (.wire 102 79) := by
  have c7092 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7093 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7094 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_7
  simp only [← c7092, ← c7093, ← c7094] at e_103_7
  have hr := e_103_7
  linear_combination hr

theorem publicBatchWrapper86_f1271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 31) = a (.virt 200) := by
  have c7095 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7095

theorem publicBatchWrapper86_f1272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 3) = a (.virt 4608) - a (.virt 17211) := by
  have c7096 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7097 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7098 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_0
  simp only [← c7096, ← c7097, k3, ← c7098] at e_104_0
  have hr := e_104_0
  linear_combination hr

theorem publicBatchWrapper86_f1273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 35) = a (.wire 23 63) * a (.wire 104 3) := by
  have c7099 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7100 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7101 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_8
  simp only [← c7099, ← c7100, ← c7101] at e_103_8
  have hr := e_103_8
  linear_combination hr

theorem publicBatchWrapper86_f1274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 35) = a (.virt 200) := by
  have c7102 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7102

theorem publicBatchWrapper86_f1275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 7) = a (.virt 4609) - a (.virt 17212) := by
  have c7103 := (publicBatchWrapper86_copies221 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7104 := (publicBatchWrapper86_copies222 a h).1
  have c7105 := (publicBatchWrapper86_copies222 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_1
  simp only [← c7103, ← c7104, k3, ← c7105] at e_104_1
  have hr := e_104_1
  linear_combination hr

theorem publicBatchWrapper86_f1276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 39) = a (.wire 23 63) * a (.wire 104 7) := by
  have c7106 := (publicBatchWrapper86_copies222 a h).2.2.1
  have c7107 := (publicBatchWrapper86_copies222 a h).2.2.2.1
  have c7108 := (publicBatchWrapper86_copies222 a h).2.2.2.2.1
  have e_103_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_9
  simp only [← c7106, ← c7107, ← c7108] at e_103_9
  have hr := e_103_9
  linear_combination hr

theorem publicBatchWrapper86_f1277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 39) = a (.virt 200) := by
  have c7109 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.1
  exact c7109

theorem publicBatchWrapper86_f1278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 11) = a (.virt 4803) - a (.virt 17206) := by
  have c7110 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.1
  have c7111 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.1
  have c7112 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_2
  simp only [← c7110, ← c7111, k3, ← c7112] at e_104_2
  have hr := e_104_2
  linear_combination hr

theorem publicBatchWrapper86_f1279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 43) = a (.wire 26 19) * a (.wire 104 11) := by
  have c7113 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.1
  have c7114 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7115 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_10
  simp only [← c7113, ← c7114, ← c7115] at e_103_10
  have hr := e_103_10
  linear_combination hr

theorem publicBatchWrapper86_f1280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 43) = a (.virt 200) := by
  have c7116 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7116

theorem publicBatchWrapper86_f1281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 15) = a (.virt 4804) - a (.virt 17207) := by
  have c7117 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7118 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7119 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_3
  simp only [← c7117, ← c7118, k3, ← c7119] at e_104_3
  have hr := e_104_3
  linear_combination hr

theorem publicBatchWrapper86_f1282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 47) = a (.wire 26 19) * a (.wire 104 15) := by
  have c7120 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7121 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7122 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_11
  simp only [← c7120, ← c7121, ← c7122] at e_103_11
  have hr := e_103_11
  linear_combination hr

theorem publicBatchWrapper86_f1283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 47) = a (.virt 200) := by
  have c7123 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7123

theorem publicBatchWrapper86_f1284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 19) = a (.virt 4805) - a (.virt 17208) := by
  have c7124 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7125 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7126 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_4
  simp only [← c7124, ← c7125, k3, ← c7126] at e_104_4
  have hr := e_104_4
  linear_combination hr

theorem publicBatchWrapper86_f1285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 51) = a (.wire 26 19) * a (.wire 104 19) := by
  have c7127 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7128 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7129 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_12
  simp only [← c7127, ← c7128, ← c7129] at e_103_12
  have hr := e_103_12
  linear_combination hr

theorem publicBatchWrapper86_f1286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 51) = a (.virt 200) := by
  have c7130 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7130

theorem publicBatchWrapper86_f1287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 23) = a (.virt 4806) - a (.virt 17209) := by
  have c7131 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7132 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7133 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_5
  simp only [← c7131, ← c7132, k3, ← c7133] at e_104_5
  have hr := e_104_5
  linear_combination hr

theorem publicBatchWrapper86_f1288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 55) = a (.wire 26 19) * a (.wire 104 23) := by
  have c7134 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7135 := (publicBatchWrapper86_copies222 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7136 := (publicBatchWrapper86_copies223 a h).1
  have e_103_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_13
  simp only [← c7134, ← c7135, ← c7136] at e_103_13
  have hr := e_103_13
  linear_combination hr

theorem publicBatchWrapper86_f1289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 55) = a (.virt 200) := by
  have c7137 := (publicBatchWrapper86_copies223 a h).2.1
  exact c7137

theorem publicBatchWrapper86_f1290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 27) = a (.virt 4807) - a (.virt 17210) := by
  have c7138 := (publicBatchWrapper86_copies223 a h).2.2.1
  have c7139 := (publicBatchWrapper86_copies223 a h).2.2.2.1
  have c7140 := (publicBatchWrapper86_copies223 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_6
  simp only [← c7138, ← c7139, k3, ← c7140] at e_104_6
  have hr := e_104_6
  linear_combination hr

theorem publicBatchWrapper86_f1291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 59) = a (.wire 26 19) * a (.wire 104 27) := by
  have c7141 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.1
  have c7142 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.1
  have c7143 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.1
  have e_103_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_14
  simp only [← c7141, ← c7142, ← c7143] at e_103_14
  have hr := e_103_14
  linear_combination hr

theorem publicBatchWrapper86_f1292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 59) = a (.virt 200) := by
  have c7144 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.1
  exact c7144

theorem publicBatchWrapper86_f1293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 31) = a (.virt 4808) - a (.virt 17211) := by
  have c7145 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.1
  have c7146 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7147 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_7
  simp only [← c7145, ← c7146, k3, ← c7147] at e_104_7
  have hr := e_104_7
  linear_combination hr

theorem publicBatchWrapper86_f1294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 63) = a (.wire 26 19) * a (.wire 104 31) := by
  have c7148 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7149 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7150 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_15
  simp only [← c7148, ← c7149, ← c7150] at e_103_15
  have hr := e_103_15
  linear_combination hr

theorem publicBatchWrapper86_f1295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 63) = a (.virt 200) := by
  have c7151 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7151

theorem publicBatchWrapper86_f1296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 35) = a (.virt 4809) - a (.virt 17212) := by
  have c7152 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7153 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7154 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_8
  simp only [← c7152, ← c7153, k3, ← c7154] at e_104_8
  have hr := e_104_8
  linear_combination hr

theorem publicBatchWrapper86_f1297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 67) = a (.wire 26 19) * a (.wire 104 35) := by
  have c7155 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7156 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7157 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_16
  simp only [← c7155, ← c7156, ← c7157] at e_103_16
  have hr := e_103_16
  linear_combination hr

theorem publicBatchWrapper86_f1298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 67) = a (.virt 200) := by
  have c7158 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7158

theorem publicBatchWrapper86_f1299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 39) = a (.virt 5003) - a (.virt 17206) := by
  have c7159 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7160 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7161 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_9
  simp only [← c7159, ← c7160, k3, ← c7161] at e_104_9
  have hr := e_104_9
  linear_combination hr

theorem publicBatchWrapper86_f1300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 71) = a (.wire 26 55) * a (.wire 104 39) := by
  have c7162 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7163 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7164 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_103_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_17
  simp only [← c7162, ← c7163, ← c7164] at e_103_17
  have hr := e_103_17
  linear_combination hr

theorem publicBatchWrapper86_f1301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 71) = a (.virt 200) := by
  have c7165 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7165

theorem publicBatchWrapper86_f1302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 43) = a (.virt 5004) - a (.virt 17207) := by
  have c7166 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7167 := (publicBatchWrapper86_copies223 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7168 := (publicBatchWrapper86_copies224 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_10
  simp only [← c7166, ← c7167, k3, ← c7168] at e_104_10
  have hr := e_104_10
  linear_combination hr

theorem publicBatchWrapper86_f1303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 75) = a (.wire 26 55) * a (.wire 104 43) := by
  have c7169 := (publicBatchWrapper86_copies224 a h).2.1
  have c7170 := (publicBatchWrapper86_copies224 a h).2.2.1
  have c7171 := (publicBatchWrapper86_copies224 a h).2.2.2.1
  have e_103_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_18
  simp only [← c7169, ← c7170, ← c7171] at e_103_18
  have hr := e_103_18
  linear_combination hr

theorem publicBatchWrapper86_f1304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 75) = a (.virt 200) := by
  have c7172 := (publicBatchWrapper86_copies224 a h).2.2.2.2.1
  exact c7172

theorem publicBatchWrapper86_f1305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 47) = a (.virt 5005) - a (.virt 17208) := by
  have c7173 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.1
  have c7174 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.1
  have c7175 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_11
  simp only [← c7173, ← c7174, k3, ← c7175] at e_104_11
  have hr := e_104_11
  linear_combination hr

theorem publicBatchWrapper86_f1306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 79) = a (.wire 26 55) * a (.wire 104 47) := by
  have c7176 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.1
  have c7177 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.1
  have c7178 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_103_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row103 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_103_19
  simp only [← c7176, ← c7177, ← c7178] at e_103_19
  have hr := e_103_19
  linear_combination hr

theorem publicBatchWrapper86_f1307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 103 79) = a (.virt 200) := by
  have c7179 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c7179

theorem publicBatchWrapper86_f1308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 51) = a (.virt 5006) - a (.virt 17209) := by
  have c7180 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7181 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7182 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_12
  simp only [← c7180, ← c7181, k3, ← c7182] at e_104_12
  have hr := e_104_12
  linear_combination hr

theorem publicBatchWrapper86_f1309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 3) = a (.wire 26 55) * a (.wire 104 51) := by
  have c7183 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7184 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7185 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_0
  simp only [← c7183, ← c7184, ← c7185] at e_105_0
  have hr := e_105_0
  linear_combination hr

theorem publicBatchWrapper86_f1310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 3) = a (.virt 200) := by
  have c7186 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7186

theorem publicBatchWrapper86_f1311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 55) = a (.virt 5007) - a (.virt 17210) := by
  have c7187 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7188 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7189 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_13
  simp only [← c7187, ← c7188, k3, ← c7189] at e_104_13
  have hr := e_104_13
  linear_combination hr

theorem publicBatchWrapper86_f1312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 7) = a (.wire 26 55) * a (.wire 104 55) := by
  have c7190 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7191 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7192 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_1
  simp only [← c7190, ← c7191, ← c7192] at e_105_1
  have hr := e_105_1
  linear_combination hr

theorem publicBatchWrapper86_f1313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 7) = a (.virt 200) := by
  have c7193 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7193

theorem publicBatchWrapper86_f1314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 59) = a (.virt 5008) - a (.virt 17211) := by
  have c7194 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7195 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7196 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_14
  simp only [← c7194, ← c7195, k3, ← c7196] at e_104_14
  have hr := e_104_14
  linear_combination hr

theorem publicBatchWrapper86_f1315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 11) = a (.wire 26 55) * a (.wire 104 59) := by
  have c7197 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7198 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7199 := (publicBatchWrapper86_copies224 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_105_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_2
  simp only [← c7197, ← c7198, ← c7199] at e_105_2
  have hr := e_105_2
  linear_combination hr

theorem publicBatchWrapper86_f1316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 11) = a (.virt 200) := by
  have c7200 := (publicBatchWrapper86_copies225 a h).1
  exact c7200

theorem publicBatchWrapper86_f1317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 63) = a (.virt 5009) - a (.virt 17212) := by
  have c7201 := (publicBatchWrapper86_copies225 a h).2.1
  have c7202 := (publicBatchWrapper86_copies225 a h).2.2.1
  have c7203 := (publicBatchWrapper86_copies225 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_15
  simp only [← c7201, ← c7202, k3, ← c7203] at e_104_15
  have hr := e_104_15
  linear_combination hr

theorem publicBatchWrapper86_f1318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 15) = a (.wire 26 55) * a (.wire 104 63) := by
  have c7204 := (publicBatchWrapper86_copies225 a h).2.2.2.2.1
  have c7205 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.1
  have c7206 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.1
  have e_105_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_3
  simp only [← c7204, ← c7205, ← c7206] at e_105_3
  have hr := e_105_3
  linear_combination hr

theorem publicBatchWrapper86_f1319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 15) = a (.virt 200) := by
  have c7207 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.1
  exact c7207

theorem publicBatchWrapper86_f1320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 67) = a (.virt 5203) - a (.virt 17206) := by
  have c7208 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.1
  have c7209 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.1
  have c7210 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_16
  simp only [← c7208, ← c7209, k3, ← c7210] at e_104_16
  have hr := e_104_16
  linear_combination hr

theorem publicBatchWrapper86_f1321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 19) = a (.wire 28 11) * a (.wire 104 67) := by
  have c7211 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7212 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7213 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_4
  simp only [← c7211, ← c7212, ← c7213] at e_105_4
  have hr := e_105_4
  linear_combination hr

theorem publicBatchWrapper86_f1322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 19) = a (.virt 200) := by
  have c7214 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7214

theorem publicBatchWrapper86_f1323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 71) = a (.virt 5204) - a (.virt 17207) := by
  have c7215 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7216 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7217 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_17
  simp only [← c7215, ← c7216, k3, ← c7217] at e_104_17
  have hr := e_104_17
  linear_combination hr

theorem publicBatchWrapper86_f1324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 23) = a (.wire 28 11) * a (.wire 104 71) := by
  have c7218 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7219 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7220 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_5
  simp only [← c7218, ← c7219, ← c7220] at e_105_5
  have hr := e_105_5
  linear_combination hr

theorem publicBatchWrapper86_f1325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 23) = a (.virt 200) := by
  have c7221 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7221

theorem publicBatchWrapper86_f1326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 75) = a (.virt 5205) - a (.virt 17208) := by
  have c7222 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7223 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7224 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_18
  simp only [← c7222, ← c7223, k3, ← c7224] at e_104_18
  have hr := e_104_18
  linear_combination hr

theorem publicBatchWrapper86_f1327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 27) = a (.wire 28 11) * a (.wire 104 75) := by
  have c7225 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7226 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7227 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_6
  simp only [← c7225, ← c7226, ← c7227] at e_105_6
  have hr := e_105_6
  linear_combination hr

theorem publicBatchWrapper86_f1328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 27) = a (.virt 200) := by
  have c7228 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7228

theorem publicBatchWrapper86_f1329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 104 79) = a (.virt 5206) - a (.virt 17209) := by
  have c7229 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7230 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7231 := (publicBatchWrapper86_copies225 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_104_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row104 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_104_19
  simp only [← c7229, ← c7230, k3, ← c7231] at e_104_19
  have hr := e_104_19
  linear_combination hr

theorem publicBatchWrapper86_f1330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 31) = a (.wire 28 11) * a (.wire 104 79) := by
  have c7232 := (publicBatchWrapper86_copies226 a h).1
  have c7233 := (publicBatchWrapper86_copies226 a h).2.1
  have c7234 := (publicBatchWrapper86_copies226 a h).2.2.1
  have e_105_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_7
  simp only [← c7232, ← c7233, ← c7234] at e_105_7
  have hr := e_105_7
  linear_combination hr

theorem publicBatchWrapper86_f1331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 31) = a (.virt 200) := by
  have c7235 := (publicBatchWrapper86_copies226 a h).2.2.2.1
  exact c7235

theorem publicBatchWrapper86_f1332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 3) = a (.virt 5207) - a (.virt 17210) := by
  have c7236 := (publicBatchWrapper86_copies226 a h).2.2.2.2.1
  have c7237 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.1
  have c7238 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_0
  simp only [← c7236, ← c7237, k3, ← c7238] at e_106_0
  have hr := e_106_0
  linear_combination hr

theorem publicBatchWrapper86_f1333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 35) = a (.wire 28 11) * a (.wire 106 3) := by
  have c7239 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.1
  have c7240 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.1
  have c7241 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.1
  have e_105_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_8
  simp only [← c7239, ← c7240, ← c7241] at e_105_8
  have hr := e_105_8
  linear_combination hr

theorem publicBatchWrapper86_f1334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 35) = a (.virt 200) := by
  have c7242 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c7242

theorem publicBatchWrapper86_f1335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 7) = a (.virt 5208) - a (.virt 17211) := by
  have c7243 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7244 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7245 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_1
  simp only [← c7243, ← c7244, k3, ← c7245] at e_106_1
  have hr := e_106_1
  linear_combination hr

theorem publicBatchWrapper86_f1336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 39) = a (.wire 28 11) * a (.wire 106 7) := by
  have c7246 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7247 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7248 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_9
  simp only [← c7246, ← c7247, ← c7248] at e_105_9
  have hr := e_105_9
  linear_combination hr

theorem publicBatchWrapper86_f1337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 39) = a (.virt 200) := by
  have c7249 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7249

theorem publicBatchWrapper86_f1338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 11) = a (.virt 5209) - a (.virt 17212) := by
  have c7250 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7251 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7252 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_2
  simp only [← c7250, ← c7251, k3, ← c7252] at e_106_2
  have hr := e_106_2
  linear_combination hr

theorem publicBatchWrapper86_f1339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 43) = a (.wire 28 11) * a (.wire 106 11) := by
  have c7253 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7254 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7255 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_10
  simp only [← c7253, ← c7254, ← c7255] at e_105_10
  have hr := e_105_10
  linear_combination hr

theorem publicBatchWrapper86_f1340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 43) = a (.virt 200) := by
  have c7256 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7256

theorem publicBatchWrapper86_f1341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 15) = a (.virt 5403) - a (.virt 17206) := by
  have c7257 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7258 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7259 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_3
  simp only [← c7257, ← c7258, k3, ← c7259] at e_106_3
  have hr := e_106_3
  linear_combination hr

theorem publicBatchWrapper86_f1342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 47) = a (.wire 28 47) * a (.wire 106 15) := by
  have c7260 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7261 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7262 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_11
  simp only [← c7260, ← c7261, ← c7262] at e_105_11
  have hr := e_105_11
  linear_combination hr

theorem publicBatchWrapper86_f1343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 47) = a (.virt 200) := by
  have c7263 := (publicBatchWrapper86_copies226 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c7263

theorem publicBatchWrapper86_f1344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 19) = a (.virt 5404) - a (.virt 17207) := by
  have c7264 := (publicBatchWrapper86_copies227 a h).1
  have c7265 := (publicBatchWrapper86_copies227 a h).2.1
  have c7266 := (publicBatchWrapper86_copies227 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_4
  simp only [← c7264, ← c7265, k3, ← c7266] at e_106_4
  have hr := e_106_4
  linear_combination hr

theorem publicBatchWrapper86_f1345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 51) = a (.wire 28 47) * a (.wire 106 19) := by
  have c7267 := (publicBatchWrapper86_copies227 a h).2.2.2.1
  have c7268 := (publicBatchWrapper86_copies227 a h).2.2.2.2.1
  have c7269 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.1
  have e_105_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_12
  simp only [← c7267, ← c7268, ← c7269] at e_105_12
  have hr := e_105_12
  linear_combination hr

theorem publicBatchWrapper86_f1346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 51) = a (.virt 200) := by
  have c7270 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.1
  exact c7270

theorem publicBatchWrapper86_f1347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 23) = a (.virt 5405) - a (.virt 17208) := by
  have c7271 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.1
  have c7272 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.1
  have c7273 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_5
  simp only [← c7271, ← c7272, k3, ← c7273] at e_106_5
  have hr := e_106_5
  linear_combination hr

theorem publicBatchWrapper86_f1348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 55) = a (.wire 28 47) * a (.wire 106 23) := by
  have c7274 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7275 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7276 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_13
  simp only [← c7274, ← c7275, ← c7276] at e_105_13
  have hr := e_105_13
  linear_combination hr

theorem publicBatchWrapper86_f1349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 55) = a (.virt 200) := by
  have c7277 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7277

theorem publicBatchWrapper86_f1350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 27) = a (.virt 5406) - a (.virt 17209) := by
  have c7278 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7279 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7280 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_6
  simp only [← c7278, ← c7279, k3, ← c7280] at e_106_6
  have hr := e_106_6
  linear_combination hr

theorem publicBatchWrapper86_f1351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 59) = a (.wire 28 47) * a (.wire 106 27) := by
  have c7281 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7282 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7283 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_14
  simp only [← c7281, ← c7282, ← c7283] at e_105_14
  have hr := e_105_14
  linear_combination hr

theorem publicBatchWrapper86_f1352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 59) = a (.virt 200) := by
  have c7284 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7284

theorem publicBatchWrapper86_f1353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 31) = a (.virt 5407) - a (.virt 17210) := by
  have c7285 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7286 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7287 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_7
  simp only [← c7285, ← c7286, k3, ← c7287] at e_106_7
  have hr := e_106_7
  linear_combination hr

theorem publicBatchWrapper86_f1354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 63) = a (.wire 28 47) * a (.wire 106 31) := by
  have c7288 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7289 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7290 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_15
  simp only [← c7288, ← c7289, ← c7290] at e_105_15
  have hr := e_105_15
  linear_combination hr

theorem publicBatchWrapper86_f1355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 63) = a (.virt 200) := by
  have c7291 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7291

theorem publicBatchWrapper86_f1356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 35) = a (.virt 5408) - a (.virt 17211) := by
  have c7292 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7293 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7294 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_8
  simp only [← c7292, ← c7293, k3, ← c7294] at e_106_8
  have hr := e_106_8
  linear_combination hr

theorem publicBatchWrapper86_f1357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 67) = a (.wire 28 47) * a (.wire 106 35) := by
  have c7295 := (publicBatchWrapper86_copies227 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7296 := (publicBatchWrapper86_copies228 a h).1
  have c7297 := (publicBatchWrapper86_copies228 a h).2.1
  have e_105_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_16
  simp only [← c7295, ← c7296, ← c7297] at e_105_16
  have hr := e_105_16
  linear_combination hr

theorem publicBatchWrapper86_f1358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 67) = a (.virt 200) := by
  have c7298 := (publicBatchWrapper86_copies228 a h).2.2.1
  exact c7298

theorem publicBatchWrapper86_f1359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 39) = a (.virt 5409) - a (.virt 17212) := by
  have c7299 := (publicBatchWrapper86_copies228 a h).2.2.2.1
  have c7300 := (publicBatchWrapper86_copies228 a h).2.2.2.2.1
  have c7301 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_9
  simp only [← c7299, ← c7300, k3, ← c7301] at e_106_9
  have hr := e_106_9
  linear_combination hr

theorem publicBatchWrapper86_f1360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 71) = a (.wire 28 47) * a (.wire 106 39) := by
  have c7302 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.1
  have c7303 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.1
  have c7304 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.1
  have e_105_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_17
  simp only [← c7302, ← c7303, ← c7304] at e_105_17
  have hr := e_105_17
  linear_combination hr

theorem publicBatchWrapper86_f1361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 71) = a (.virt 200) := by
  have c7305 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.1
  exact c7305

theorem publicBatchWrapper86_f1362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 43) = a (.virt 5603) - a (.virt 17206) := by
  have c7306 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7307 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7308 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_10
  simp only [← c7306, ← c7307, k3, ← c7308] at e_106_10
  have hr := e_106_10
  linear_combination hr

theorem publicBatchWrapper86_f1363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 75) = a (.wire 30 3) * a (.wire 106 43) := by
  have c7309 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7310 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7311 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_18
  simp only [← c7309, ← c7310, ← c7311] at e_105_18
  have hr := e_105_18
  linear_combination hr

theorem publicBatchWrapper86_f1364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 75) = a (.virt 200) := by
  have c7312 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7312

theorem publicBatchWrapper86_f1365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 47) = a (.virt 5604) - a (.virt 17207) := by
  have c7313 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7314 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7315 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_11
  simp only [← c7313, ← c7314, k3, ← c7315] at e_106_11
  have hr := e_106_11
  linear_combination hr

theorem publicBatchWrapper86_f1366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 79) = a (.wire 30 3) * a (.wire 106 47) := by
  have c7316 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7317 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7318 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_105_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row105 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_105_19
  simp only [← c7316, ← c7317, ← c7318] at e_105_19
  have hr := e_105_19
  linear_combination hr

theorem publicBatchWrapper86_f1367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 105 79) = a (.virt 200) := by
  have c7319 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7319

theorem publicBatchWrapper86_f1368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 51) = a (.virt 5605) - a (.virt 17208) := by
  have c7320 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7321 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7322 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_12
  simp only [← c7320, ← c7321, k3, ← c7322] at e_106_12
  have hr := e_106_12
  linear_combination hr

theorem publicBatchWrapper86_f1369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 3) = a (.wire 30 3) * a (.wire 106 51) := by
  have c7323 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7324 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7325 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_0
  simp only [← c7323, ← c7324, ← c7325] at e_107_0
  have hr := e_107_0
  linear_combination hr

theorem publicBatchWrapper86_f1370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 3) = a (.virt 200) := by
  have c7326 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7326

theorem publicBatchWrapper86_f1371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 55) = a (.virt 5606) - a (.virt 17209) := by
  have c7327 := (publicBatchWrapper86_copies228 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7328 := (publicBatchWrapper86_copies229 a h).1
  have c7329 := (publicBatchWrapper86_copies229 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_13
  simp only [← c7327, ← c7328, k3, ← c7329] at e_106_13
  have hr := e_106_13
  linear_combination hr

theorem publicBatchWrapper86_f1372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 7) = a (.wire 30 3) * a (.wire 106 55) := by
  have c7330 := (publicBatchWrapper86_copies229 a h).2.2.1
  have c7331 := (publicBatchWrapper86_copies229 a h).2.2.2.1
  have c7332 := (publicBatchWrapper86_copies229 a h).2.2.2.2.1
  have e_107_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_1
  simp only [← c7330, ← c7331, ← c7332] at e_107_1
  have hr := e_107_1
  linear_combination hr

theorem publicBatchWrapper86_f1373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 7) = a (.virt 200) := by
  have c7333 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.1
  exact c7333

theorem publicBatchWrapper86_f1374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 59) = a (.virt 5607) - a (.virt 17210) := by
  have c7334 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.1
  have c7335 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.1
  have c7336 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_14
  simp only [← c7334, ← c7335, k3, ← c7336] at e_106_14
  have hr := e_106_14
  linear_combination hr

theorem publicBatchWrapper86_f1375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 11) = a (.wire 30 3) * a (.wire 106 59) := by
  have c7337 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.1
  have c7338 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7339 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_2
  simp only [← c7337, ← c7338, ← c7339] at e_107_2
  have hr := e_107_2
  linear_combination hr

theorem publicBatchWrapper86_f1376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 11) = a (.virt 200) := by
  have c7340 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7340

theorem publicBatchWrapper86_f1377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 63) = a (.virt 5608) - a (.virt 17211) := by
  have c7341 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7342 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7343 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_15
  simp only [← c7341, ← c7342, k3, ← c7343] at e_106_15
  have hr := e_106_15
  linear_combination hr

theorem publicBatchWrapper86_f1378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 15) = a (.wire 30 3) * a (.wire 106 63) := by
  have c7344 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7345 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7346 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_3
  simp only [← c7344, ← c7345, ← c7346] at e_107_3
  have hr := e_107_3
  linear_combination hr

theorem publicBatchWrapper86_f1379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 15) = a (.virt 200) := by
  have c7347 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7347

theorem publicBatchWrapper86_f1380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 67) = a (.virt 5609) - a (.virt 17212) := by
  have c7348 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7349 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7350 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_16
  simp only [← c7348, ← c7349, k3, ← c7350] at e_106_16
  have hr := e_106_16
  linear_combination hr

theorem publicBatchWrapper86_f1381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 19) = a (.wire 30 3) * a (.wire 106 67) := by
  have c7351 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7352 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7353 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_4
  simp only [← c7351, ← c7352, ← c7353] at e_107_4
  have hr := e_107_4
  linear_combination hr

theorem publicBatchWrapper86_f1382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 19) = a (.virt 200) := by
  have c7354 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7354

theorem publicBatchWrapper86_f1383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 71) = a (.virt 5803) - a (.virt 17206) := by
  have c7355 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7356 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7357 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_17
  simp only [← c7355, ← c7356, k3, ← c7357] at e_106_17
  have hr := e_106_17
  linear_combination hr

theorem publicBatchWrapper86_f1384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 23) = a (.wire 30 39) * a (.wire 106 71) := by
  have c7358 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7359 := (publicBatchWrapper86_copies229 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7360 := (publicBatchWrapper86_copies230 a h).1
  have e_107_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_5
  simp only [← c7358, ← c7359, ← c7360] at e_107_5
  have hr := e_107_5
  linear_combination hr

theorem publicBatchWrapper86_f1385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 23) = a (.virt 200) := by
  have c7361 := (publicBatchWrapper86_copies230 a h).2.1
  exact c7361

theorem publicBatchWrapper86_f1386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 75) = a (.virt 5804) - a (.virt 17207) := by
  have c7362 := (publicBatchWrapper86_copies230 a h).2.2.1
  have c7363 := (publicBatchWrapper86_copies230 a h).2.2.2.1
  have c7364 := (publicBatchWrapper86_copies230 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_18
  simp only [← c7362, ← c7363, k3, ← c7364] at e_106_18
  have hr := e_106_18
  linear_combination hr

theorem publicBatchWrapper86_f1387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 27) = a (.wire 30 39) * a (.wire 106 75) := by
  have c7365 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.1
  have c7366 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.1
  have c7367 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.1
  have e_107_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_6
  simp only [← c7365, ← c7366, ← c7367] at e_107_6
  have hr := e_107_6
  linear_combination hr

theorem publicBatchWrapper86_f1388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 27) = a (.virt 200) := by
  have c7368 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.1
  exact c7368

theorem publicBatchWrapper86_f1389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 106 79) = a (.virt 5805) - a (.virt 17208) := by
  have c7369 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.1
  have c7370 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7371 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_106_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row106 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_106_19
  simp only [← c7369, ← c7370, k3, ← c7371] at e_106_19
  have hr := e_106_19
  linear_combination hr

theorem publicBatchWrapper86_f1390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 31) = a (.wire 30 39) * a (.wire 106 79) := by
  have c7372 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7373 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7374 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_7
  simp only [← c7372, ← c7373, ← c7374] at e_107_7
  have hr := e_107_7
  linear_combination hr

theorem publicBatchWrapper86_f1391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 31) = a (.virt 200) := by
  have c7375 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7375

theorem publicBatchWrapper86_f1392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 3) = a (.virt 5806) - a (.virt 17209) := by
  have c7376 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7377 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7378 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_0
  simp only [← c7376, ← c7377, k3, ← c7378] at e_108_0
  have hr := e_108_0
  linear_combination hr

theorem publicBatchWrapper86_f1393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 35) = a (.wire 30 39) * a (.wire 108 3) := by
  have c7379 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7380 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7381 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_8
  simp only [← c7379, ← c7380, ← c7381] at e_107_8
  have hr := e_107_8
  linear_combination hr

theorem publicBatchWrapper86_f1394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 35) = a (.virt 200) := by
  have c7382 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7382

theorem publicBatchWrapper86_f1395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 7) = a (.virt 5807) - a (.virt 17210) := by
  have c7383 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7384 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7385 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_1
  simp only [← c7383, ← c7384, k3, ← c7385] at e_108_1
  have hr := e_108_1
  linear_combination hr

theorem publicBatchWrapper86_f1396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 39) = a (.wire 30 39) * a (.wire 108 7) := by
  have c7386 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7387 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7388 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_9
  simp only [← c7386, ← c7387, ← c7388] at e_107_9
  have hr := e_107_9
  linear_combination hr

theorem publicBatchWrapper86_f1397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 39) = a (.virt 200) := by
  have c7389 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7389

theorem publicBatchWrapper86_f1398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 11) = a (.virt 5808) - a (.virt 17211) := by
  have c7390 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7391 := (publicBatchWrapper86_copies230 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7392 := (publicBatchWrapper86_copies231 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_2
  simp only [← c7390, ← c7391, k3, ← c7392] at e_108_2
  have hr := e_108_2
  linear_combination hr

theorem publicBatchWrapper86_f1399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 43) = a (.wire 30 39) * a (.wire 108 11) := by
  have c7393 := (publicBatchWrapper86_copies231 a h).2.1
  have c7394 := (publicBatchWrapper86_copies231 a h).2.2.1
  have c7395 := (publicBatchWrapper86_copies231 a h).2.2.2.1
  have e_107_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_10
  simp only [← c7393, ← c7394, ← c7395] at e_107_10
  have hr := e_107_10
  linear_combination hr

theorem publicBatchWrapper86_f1400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 43) = a (.virt 200) := by
  have c7396 := (publicBatchWrapper86_copies231 a h).2.2.2.2.1
  exact c7396

theorem publicBatchWrapper86_f1401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 15) = a (.virt 5809) - a (.virt 17212) := by
  have c7397 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.1
  have c7398 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.1
  have c7399 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_3
  simp only [← c7397, ← c7398, k3, ← c7399] at e_108_3
  have hr := e_108_3
  linear_combination hr

theorem publicBatchWrapper86_f1402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 47) = a (.wire 30 39) * a (.wire 108 15) := by
  have c7400 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.1
  have c7401 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.1
  have c7402 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_107_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_11
  simp only [← c7400, ← c7401, ← c7402] at e_107_11
  have hr := e_107_11
  linear_combination hr

theorem publicBatchWrapper86_f1403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 47) = a (.virt 200) := by
  have c7403 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c7403

theorem publicBatchWrapper86_f1404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 19) = a (.virt 6003) - a (.virt 17206) := by
  have c7404 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7405 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7406 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_4
  simp only [← c7404, ← c7405, k3, ← c7406] at e_108_4
  have hr := e_108_4
  linear_combination hr

theorem publicBatchWrapper86_f1405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 51) = a (.wire 30 75) * a (.wire 108 19) := by
  have c7407 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7408 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7409 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_12
  simp only [← c7407, ← c7408, ← c7409] at e_107_12
  have hr := e_107_12
  linear_combination hr

theorem publicBatchWrapper86_f1406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 51) = a (.virt 200) := by
  have c7410 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7410

theorem publicBatchWrapper86_f1407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 23) = a (.virt 6004) - a (.virt 17207) := by
  have c7411 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7412 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7413 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_5
  simp only [← c7411, ← c7412, k3, ← c7413] at e_108_5
  have hr := e_108_5
  linear_combination hr

theorem publicBatchWrapper86_f1408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 55) = a (.wire 30 75) * a (.wire 108 23) := by
  have c7414 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7415 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7416 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_13
  simp only [← c7414, ← c7415, ← c7416] at e_107_13
  have hr := e_107_13
  linear_combination hr

theorem publicBatchWrapper86_f1409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 55) = a (.virt 200) := by
  have c7417 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7417

theorem publicBatchWrapper86_f1410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 27) = a (.virt 6005) - a (.virt 17208) := by
  have c7418 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7419 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7420 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_6
  simp only [← c7418, ← c7419, k3, ← c7420] at e_108_6
  have hr := e_108_6
  linear_combination hr

theorem publicBatchWrapper86_f1411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 59) = a (.wire 30 75) * a (.wire 108 27) := by
  have c7421 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7422 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7423 := (publicBatchWrapper86_copies231 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_107_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_14
  simp only [← c7421, ← c7422, ← c7423] at e_107_14
  have hr := e_107_14
  linear_combination hr

theorem publicBatchWrapper86_f1412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 59) = a (.virt 200) := by
  have c7424 := (publicBatchWrapper86_copies232 a h).1
  exact c7424

theorem publicBatchWrapper86_f1413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 31) = a (.virt 6006) - a (.virt 17209) := by
  have c7425 := (publicBatchWrapper86_copies232 a h).2.1
  have c7426 := (publicBatchWrapper86_copies232 a h).2.2.1
  have c7427 := (publicBatchWrapper86_copies232 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_7
  simp only [← c7425, ← c7426, k3, ← c7427] at e_108_7
  have hr := e_108_7
  linear_combination hr

theorem publicBatchWrapper86_f1414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 63) = a (.wire 30 75) * a (.wire 108 31) := by
  have c7428 := (publicBatchWrapper86_copies232 a h).2.2.2.2.1
  have c7429 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.1
  have c7430 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.1
  have e_107_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_15
  simp only [← c7428, ← c7429, ← c7430] at e_107_15
  have hr := e_107_15
  linear_combination hr

theorem publicBatchWrapper86_f1415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 63) = a (.virt 200) := by
  have c7431 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.1
  exact c7431

theorem publicBatchWrapper86_f1416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 35) = a (.virt 6007) - a (.virt 17210) := by
  have c7432 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.1
  have c7433 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.1
  have c7434 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_8
  simp only [← c7432, ← c7433, k3, ← c7434] at e_108_8
  have hr := e_108_8
  linear_combination hr

theorem publicBatchWrapper86_f1417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 67) = a (.wire 30 75) * a (.wire 108 35) := by
  have c7435 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7436 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7437 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_16
  simp only [← c7435, ← c7436, ← c7437] at e_107_16
  have hr := e_107_16
  linear_combination hr

theorem publicBatchWrapper86_f1418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 67) = a (.virt 200) := by
  have c7438 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7438

theorem publicBatchWrapper86_f1419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 39) = a (.virt 6008) - a (.virt 17211) := by
  have c7439 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7440 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7441 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_9
  simp only [← c7439, ← c7440, k3, ← c7441] at e_108_9
  have hr := e_108_9
  linear_combination hr

theorem publicBatchWrapper86_f1420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 71) = a (.wire 30 75) * a (.wire 108 39) := by
  have c7442 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7443 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7444 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_17
  simp only [← c7442, ← c7443, ← c7444] at e_107_17
  have hr := e_107_17
  linear_combination hr

theorem publicBatchWrapper86_f1421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 71) = a (.virt 200) := by
  have c7445 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7445

theorem publicBatchWrapper86_f1422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 43) = a (.virt 6009) - a (.virt 17212) := by
  have c7446 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7447 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7448 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_10
  simp only [← c7446, ← c7447, k3, ← c7448] at e_108_10
  have hr := e_108_10
  linear_combination hr

theorem publicBatchWrapper86_f1423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 75) = a (.wire 30 75) * a (.wire 108 43) := by
  have c7449 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7450 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7451 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_107_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_18
  simp only [← c7449, ← c7450, ← c7451] at e_107_18
  have hr := e_107_18
  linear_combination hr

theorem publicBatchWrapper86_f1424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 75) = a (.virt 200) := by
  have c7452 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7452

theorem publicBatchWrapper86_f1425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 47) = a (.virt 6203) - a (.virt 17206) := by
  have c7453 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7454 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7455 := (publicBatchWrapper86_copies232 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_11
  simp only [← c7453, ← c7454, k3, ← c7455] at e_108_11
  have hr := e_108_11
  linear_combination hr

theorem publicBatchWrapper86_f1426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 79) = a (.wire 32 31) * a (.wire 108 47) := by
  have c7456 := (publicBatchWrapper86_copies233 a h).1
  have c7457 := (publicBatchWrapper86_copies233 a h).2.1
  have c7458 := (publicBatchWrapper86_copies233 a h).2.2.1
  have e_107_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row107 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_107_19
  simp only [← c7456, ← c7457, ← c7458] at e_107_19
  have hr := e_107_19
  linear_combination hr

theorem publicBatchWrapper86_f1427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 107 79) = a (.virt 200) := by
  have c7459 := (publicBatchWrapper86_copies233 a h).2.2.2.1
  exact c7459

theorem publicBatchWrapper86_f1428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 51) = a (.virt 6204) - a (.virt 17207) := by
  have c7460 := (publicBatchWrapper86_copies233 a h).2.2.2.2.1
  have c7461 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.1
  have c7462 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_12
  simp only [← c7460, ← c7461, k3, ← c7462] at e_108_12
  have hr := e_108_12
  linear_combination hr

theorem publicBatchWrapper86_f1429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 3) = a (.wire 32 31) * a (.wire 108 51) := by
  have c7463 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.1
  have c7464 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.1
  have c7465 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.1
  have e_109_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_0
  simp only [← c7463, ← c7464, ← c7465] at e_109_0
  have hr := e_109_0
  linear_combination hr

theorem publicBatchWrapper86_f1430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 3) = a (.virt 200) := by
  have c7466 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c7466

theorem publicBatchWrapper86_f1431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 55) = a (.virt 6205) - a (.virt 17208) := by
  have c7467 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7468 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7469 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_13
  simp only [← c7467, ← c7468, k3, ← c7469] at e_108_13
  have hr := e_108_13
  linear_combination hr

theorem publicBatchWrapper86_f1432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 7) = a (.wire 32 31) * a (.wire 108 55) := by
  have c7470 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7471 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7472 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_1
  simp only [← c7470, ← c7471, ← c7472] at e_109_1
  have hr := e_109_1
  linear_combination hr

theorem publicBatchWrapper86_f1433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 7) = a (.virt 200) := by
  have c7473 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7473

theorem publicBatchWrapper86_f1434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 59) = a (.virt 6206) - a (.virt 17209) := by
  have c7474 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7475 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7476 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_14
  simp only [← c7474, ← c7475, k3, ← c7476] at e_108_14
  have hr := e_108_14
  linear_combination hr

theorem publicBatchWrapper86_f1435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 11) = a (.wire 32 31) * a (.wire 108 59) := by
  have c7477 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7478 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7479 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_2
  simp only [← c7477, ← c7478, ← c7479] at e_109_2
  have hr := e_109_2
  linear_combination hr

theorem publicBatchWrapper86_f1436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 11) = a (.virt 200) := by
  have c7480 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7480

theorem publicBatchWrapper86_f1437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 63) = a (.virt 6207) - a (.virt 17210) := by
  have c7481 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7482 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7483 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_15
  simp only [← c7481, ← c7482, k3, ← c7483] at e_108_15
  have hr := e_108_15
  linear_combination hr

theorem publicBatchWrapper86_f1438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 15) = a (.wire 32 31) * a (.wire 108 63) := by
  have c7484 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7485 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7486 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_3
  simp only [← c7484, ← c7485, ← c7486] at e_109_3
  have hr := e_109_3
  linear_combination hr

theorem publicBatchWrapper86_f1439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 15) = a (.virt 200) := by
  have c7487 := (publicBatchWrapper86_copies233 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c7487

theorem publicBatchWrapper86_f1440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 67) = a (.virt 6208) - a (.virt 17211) := by
  have c7488 := (publicBatchWrapper86_copies234 a h).1
  have c7489 := (publicBatchWrapper86_copies234 a h).2.1
  have c7490 := (publicBatchWrapper86_copies234 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_16
  simp only [← c7488, ← c7489, k3, ← c7490] at e_108_16
  have hr := e_108_16
  linear_combination hr

theorem publicBatchWrapper86_f1441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 19) = a (.wire 32 31) * a (.wire 108 67) := by
  have c7491 := (publicBatchWrapper86_copies234 a h).2.2.2.1
  have c7492 := (publicBatchWrapper86_copies234 a h).2.2.2.2.1
  have c7493 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.1
  have e_109_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_4
  simp only [← c7491, ← c7492, ← c7493] at e_109_4
  have hr := e_109_4
  linear_combination hr

theorem publicBatchWrapper86_f1442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 19) = a (.virt 200) := by
  have c7494 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.1
  exact c7494

theorem publicBatchWrapper86_f1443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 71) = a (.virt 6209) - a (.virt 17212) := by
  have c7495 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.1
  have c7496 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.1
  have c7497 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_17
  simp only [← c7495, ← c7496, k3, ← c7497] at e_108_17
  have hr := e_108_17
  linear_combination hr

theorem publicBatchWrapper86_f1444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 23) = a (.wire 32 31) * a (.wire 108 71) := by
  have c7498 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7499 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7500 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_5
  simp only [← c7498, ← c7499, ← c7500] at e_109_5
  have hr := e_109_5
  linear_combination hr

theorem publicBatchWrapper86_f1445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 23) = a (.virt 200) := by
  have c7501 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7501

theorem publicBatchWrapper86_f1446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 75) = a (.virt 6403) - a (.virt 17206) := by
  have c7502 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7503 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7504 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_18
  simp only [← c7502, ← c7503, k3, ← c7504] at e_108_18
  have hr := e_108_18
  linear_combination hr

theorem publicBatchWrapper86_f1447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 27) = a (.wire 32 67) * a (.wire 108 75) := by
  have c7505 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7506 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7507 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_6
  simp only [← c7505, ← c7506, ← c7507] at e_109_6
  have hr := e_109_6
  linear_combination hr

theorem publicBatchWrapper86_f1448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 27) = a (.virt 200) := by
  have c7508 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7508

theorem publicBatchWrapper86_f1449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 108 79) = a (.virt 6404) - a (.virt 17207) := by
  have c7509 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7510 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7511 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_108_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row108 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_108_19
  simp only [← c7509, ← c7510, k3, ← c7511] at e_108_19
  have hr := e_108_19
  linear_combination hr

theorem publicBatchWrapper86_f1450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 31) = a (.wire 32 67) * a (.wire 108 79) := by
  have c7512 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7513 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7514 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_7
  simp only [← c7512, ← c7513, ← c7514] at e_109_7
  have hr := e_109_7
  linear_combination hr

theorem publicBatchWrapper86_f1451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 31) = a (.virt 200) := by
  have c7515 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7515

theorem publicBatchWrapper86_f1452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 3) = a (.virt 6405) - a (.virt 17208) := by
  have c7516 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7517 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7518 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_0
  simp only [← c7516, ← c7517, k3, ← c7518] at e_110_0
  have hr := e_110_0
  linear_combination hr

theorem publicBatchWrapper86_f1453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 35) = a (.wire 32 67) * a (.wire 110 3) := by
  have c7519 := (publicBatchWrapper86_copies234 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7520 := (publicBatchWrapper86_copies235 a h).1
  have c7521 := (publicBatchWrapper86_copies235 a h).2.1
  have e_109_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_8
  simp only [← c7519, ← c7520, ← c7521] at e_109_8
  have hr := e_109_8
  linear_combination hr

theorem publicBatchWrapper86_f1454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 35) = a (.virt 200) := by
  have c7522 := (publicBatchWrapper86_copies235 a h).2.2.1
  exact c7522

theorem publicBatchWrapper86_f1455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 7) = a (.virt 6406) - a (.virt 17209) := by
  have c7523 := (publicBatchWrapper86_copies235 a h).2.2.2.1
  have c7524 := (publicBatchWrapper86_copies235 a h).2.2.2.2.1
  have c7525 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_1
  simp only [← c7523, ← c7524, k3, ← c7525] at e_110_1
  have hr := e_110_1
  linear_combination hr

theorem publicBatchWrapper86_f1456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 39) = a (.wire 32 67) * a (.wire 110 7) := by
  have c7526 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.1
  have c7527 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.1
  have c7528 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.1
  have e_109_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_9
  simp only [← c7526, ← c7527, ← c7528] at e_109_9
  have hr := e_109_9
  linear_combination hr

theorem publicBatchWrapper86_f1457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 39) = a (.virt 200) := by
  have c7529 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.1
  exact c7529

theorem publicBatchWrapper86_f1458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 11) = a (.virt 6407) - a (.virt 17210) := by
  have c7530 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7531 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7532 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_2
  simp only [← c7530, ← c7531, k3, ← c7532] at e_110_2
  have hr := e_110_2
  linear_combination hr

theorem publicBatchWrapper86_f1459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 43) = a (.wire 32 67) * a (.wire 110 11) := by
  have c7533 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7534 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7535 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_10
  simp only [← c7533, ← c7534, ← c7535] at e_109_10
  have hr := e_109_10
  linear_combination hr

theorem publicBatchWrapper86_f1460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 43) = a (.virt 200) := by
  have c7536 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7536

theorem publicBatchWrapper86_f1461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 15) = a (.virt 6408) - a (.virt 17211) := by
  have c7537 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7538 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7539 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_3
  simp only [← c7537, ← c7538, k3, ← c7539] at e_110_3
  have hr := e_110_3
  linear_combination hr

theorem publicBatchWrapper86_f1462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 47) = a (.wire 32 67) * a (.wire 110 15) := by
  have c7540 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7541 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7542 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_11
  simp only [← c7540, ← c7541, ← c7542] at e_109_11
  have hr := e_109_11
  linear_combination hr

theorem publicBatchWrapper86_f1463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 47) = a (.virt 200) := by
  have c7543 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7543

theorem publicBatchWrapper86_f1464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 19) = a (.virt 6409) - a (.virt 17212) := by
  have c7544 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7545 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7546 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_4
  simp only [← c7544, ← c7545, k3, ← c7546] at e_110_4
  have hr := e_110_4
  linear_combination hr

theorem publicBatchWrapper86_f1465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 51) = a (.wire 32 67) * a (.wire 110 19) := by
  have c7547 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7548 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7549 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_12
  simp only [← c7547, ← c7548, ← c7549] at e_109_12
  have hr := e_109_12
  linear_combination hr

theorem publicBatchWrapper86_f1466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 51) = a (.virt 200) := by
  have c7550 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7550

theorem publicBatchWrapper86_f1467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 23) = a (.virt 6603) - a (.virt 17206) := by
  have c7551 := (publicBatchWrapper86_copies235 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7552 := (publicBatchWrapper86_copies236 a h).1
  have c7553 := (publicBatchWrapper86_copies236 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_5
  simp only [← c7551, ← c7552, k3, ← c7553] at e_110_5
  have hr := e_110_5
  linear_combination hr

theorem publicBatchWrapper86_f1468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 55) = a (.wire 35 23) * a (.wire 110 23) := by
  have c7554 := (publicBatchWrapper86_copies236 a h).2.2.1
  have c7555 := (publicBatchWrapper86_copies236 a h).2.2.2.1
  have c7556 := (publicBatchWrapper86_copies236 a h).2.2.2.2.1
  have e_109_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_13
  simp only [← c7554, ← c7555, ← c7556] at e_109_13
  have hr := e_109_13
  linear_combination hr

theorem publicBatchWrapper86_f1469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 55) = a (.virt 200) := by
  have c7557 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.1
  exact c7557

theorem publicBatchWrapper86_f1470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 27) = a (.virt 6604) - a (.virt 17207) := by
  have c7558 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.1
  have c7559 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.1
  have c7560 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_6
  simp only [← c7558, ← c7559, k3, ← c7560] at e_110_6
  have hr := e_110_6
  linear_combination hr

theorem publicBatchWrapper86_f1471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 59) = a (.wire 35 23) * a (.wire 110 27) := by
  have c7561 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.1
  have c7562 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7563 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_14
  simp only [← c7561, ← c7562, ← c7563] at e_109_14
  have hr := e_109_14
  linear_combination hr

theorem publicBatchWrapper86_f1472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 59) = a (.virt 200) := by
  have c7564 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7564

theorem publicBatchWrapper86_f1473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 31) = a (.virt 6605) - a (.virt 17208) := by
  have c7565 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7566 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7567 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_7
  simp only [← c7565, ← c7566, k3, ← c7567] at e_110_7
  have hr := e_110_7
  linear_combination hr

theorem publicBatchWrapper86_f1474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 63) = a (.wire 35 23) * a (.wire 110 31) := by
  have c7568 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7569 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7570 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_15
  simp only [← c7568, ← c7569, ← c7570] at e_109_15
  have hr := e_109_15
  linear_combination hr

theorem publicBatchWrapper86_f1475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 63) = a (.virt 200) := by
  have c7571 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7571

theorem publicBatchWrapper86_f1476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 35) = a (.virt 6606) - a (.virt 17209) := by
  have c7572 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7573 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7574 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_8
  simp only [← c7572, ← c7573, k3, ← c7574] at e_110_8
  have hr := e_110_8
  linear_combination hr

theorem publicBatchWrapper86_f1477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 67) = a (.wire 35 23) * a (.wire 110 35) := by
  have c7575 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7576 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7577 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_16
  simp only [← c7575, ← c7576, ← c7577] at e_109_16
  have hr := e_109_16
  linear_combination hr

theorem publicBatchWrapper86_f1478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 67) = a (.virt 200) := by
  have c7578 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7578

theorem publicBatchWrapper86_f1479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 39) = a (.virt 6607) - a (.virt 17210) := by
  have c7579 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7580 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7581 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_9
  simp only [← c7579, ← c7580, k3, ← c7581] at e_110_9
  have hr := e_110_9
  linear_combination hr

theorem publicBatchWrapper86_f1480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 71) = a (.wire 35 23) * a (.wire 110 39) := by
  have c7582 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7583 := (publicBatchWrapper86_copies236 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7584 := (publicBatchWrapper86_copies237 a h).1
  have e_109_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_17
  simp only [← c7582, ← c7583, ← c7584] at e_109_17
  have hr := e_109_17
  linear_combination hr

theorem publicBatchWrapper86_f1481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 71) = a (.virt 200) := by
  have c7585 := (publicBatchWrapper86_copies237 a h).2.1
  exact c7585

theorem publicBatchWrapper86_f1482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 43) = a (.virt 6608) - a (.virt 17211) := by
  have c7586 := (publicBatchWrapper86_copies237 a h).2.2.1
  have c7587 := (publicBatchWrapper86_copies237 a h).2.2.2.1
  have c7588 := (publicBatchWrapper86_copies237 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_10
  simp only [← c7586, ← c7587, k3, ← c7588] at e_110_10
  have hr := e_110_10
  linear_combination hr

theorem publicBatchWrapper86_f1483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 75) = a (.wire 35 23) * a (.wire 110 43) := by
  have c7589 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.1
  have c7590 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.1
  have c7591 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.1
  have e_109_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_18
  simp only [← c7589, ← c7590, ← c7591] at e_109_18
  have hr := e_109_18
  linear_combination hr

theorem publicBatchWrapper86_f1484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 75) = a (.virt 200) := by
  have c7592 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.1
  exact c7592

theorem publicBatchWrapper86_f1485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 47) = a (.virt 6609) - a (.virt 17212) := by
  have c7593 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.1
  have c7594 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7595 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_11
  simp only [← c7593, ← c7594, k3, ← c7595] at e_110_11
  have hr := e_110_11
  linear_combination hr

theorem publicBatchWrapper86_f1486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 79) = a (.wire 35 23) * a (.wire 110 47) := by
  have c7596 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7597 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7598 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_109_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row109 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_109_19
  simp only [← c7596, ← c7597, ← c7598] at e_109_19
  have hr := e_109_19
  linear_combination hr

theorem publicBatchWrapper86_f1487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 109 79) = a (.virt 200) := by
  have c7599 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7599

theorem publicBatchWrapper86_f1488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 51) = a (.virt 6803) - a (.virt 17206) := by
  have c7600 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7601 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7602 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_12
  simp only [← c7600, ← c7601, k3, ← c7602] at e_110_12
  have hr := e_110_12
  linear_combination hr

theorem publicBatchWrapper86_f1489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 3) = a (.wire 35 59) * a (.wire 110 51) := by
  have c7603 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7604 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7605 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_0
  simp only [← c7603, ← c7604, ← c7605] at e_111_0
  have hr := e_111_0
  linear_combination hr

theorem publicBatchWrapper86_f1490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 3) = a (.virt 200) := by
  have c7606 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7606

theorem publicBatchWrapper86_f1491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 55) = a (.virt 6804) - a (.virt 17207) := by
  have c7607 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7608 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7609 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_13
  simp only [← c7607, ← c7608, k3, ← c7609] at e_110_13
  have hr := e_110_13
  linear_combination hr

theorem publicBatchWrapper86_f1492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 7) = a (.wire 35 59) * a (.wire 110 55) := by
  have c7610 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7611 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7612 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_1
  simp only [← c7610, ← c7611, ← c7612] at e_111_1
  have hr := e_111_1
  linear_combination hr

theorem publicBatchWrapper86_f1493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 7) = a (.virt 200) := by
  have c7613 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7613

theorem publicBatchWrapper86_f1494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 59) = a (.virt 6805) - a (.virt 17208) := by
  have c7614 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7615 := (publicBatchWrapper86_copies237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7616 := (publicBatchWrapper86_copies238 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_14
  simp only [← c7614, ← c7615, k3, ← c7616] at e_110_14
  have hr := e_110_14
  linear_combination hr

theorem publicBatchWrapper86_f1495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 11) = a (.wire 35 59) * a (.wire 110 59) := by
  have c7617 := (publicBatchWrapper86_copies238 a h).2.1
  have c7618 := (publicBatchWrapper86_copies238 a h).2.2.1
  have c7619 := (publicBatchWrapper86_copies238 a h).2.2.2.1
  have e_111_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_2
  simp only [← c7617, ← c7618, ← c7619] at e_111_2
  have hr := e_111_2
  linear_combination hr

theorem publicBatchWrapper86_f1496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 11) = a (.virt 200) := by
  have c7620 := (publicBatchWrapper86_copies238 a h).2.2.2.2.1
  exact c7620

theorem publicBatchWrapper86_f1497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 63) = a (.virt 6806) - a (.virt 17209) := by
  have c7621 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.1
  have c7622 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.1
  have c7623 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_15
  simp only [← c7621, ← c7622, k3, ← c7623] at e_110_15
  have hr := e_110_15
  linear_combination hr

theorem publicBatchWrapper86_f1498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 15) = a (.wire 35 59) * a (.wire 110 63) := by
  have c7624 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.1
  have c7625 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.1
  have c7626 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_111_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_3
  simp only [← c7624, ← c7625, ← c7626] at e_111_3
  have hr := e_111_3
  linear_combination hr

theorem publicBatchWrapper86_f1499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 15) = a (.virt 200) := by
  have c7627 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c7627

theorem publicBatchWrapper86_f1500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 67) = a (.virt 6807) - a (.virt 17210) := by
  have c7628 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7629 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7630 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_16
  simp only [← c7628, ← c7629, k3, ← c7630] at e_110_16
  have hr := e_110_16
  linear_combination hr

theorem publicBatchWrapper86_f1501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 19) = a (.wire 35 59) * a (.wire 110 67) := by
  have c7631 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7632 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7633 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_4
  simp only [← c7631, ← c7632, ← c7633] at e_111_4
  have hr := e_111_4
  linear_combination hr

theorem publicBatchWrapper86_f1502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 19) = a (.virt 200) := by
  have c7634 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7634

theorem publicBatchWrapper86_f1503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 71) = a (.virt 6808) - a (.virt 17211) := by
  have c7635 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7636 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7637 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_17
  simp only [← c7635, ← c7636, k3, ← c7637] at e_110_17
  have hr := e_110_17
  linear_combination hr

theorem publicBatchWrapper86_f1504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 23) = a (.wire 35 59) * a (.wire 110 71) := by
  have c7638 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7639 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7640 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_5
  simp only [← c7638, ← c7639, ← c7640] at e_111_5
  have hr := e_111_5
  linear_combination hr

theorem publicBatchWrapper86_f1505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 23) = a (.virt 200) := by
  have c7641 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7641

theorem publicBatchWrapper86_f1506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 75) = a (.virt 6809) - a (.virt 17212) := by
  have c7642 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7643 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7644 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_18
  simp only [← c7642, ← c7643, k3, ← c7644] at e_110_18
  have hr := e_110_18
  linear_combination hr

theorem publicBatchWrapper86_f1507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 27) = a (.wire 35 59) * a (.wire 110 75) := by
  have c7645 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7646 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7647 := (publicBatchWrapper86_copies238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_111_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_6
  simp only [← c7645, ← c7646, ← c7647] at e_111_6
  have hr := e_111_6
  linear_combination hr

theorem publicBatchWrapper86_f1508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 27) = a (.virt 200) := by
  have c7648 := (publicBatchWrapper86_copies239 a h).1
  exact c7648

theorem publicBatchWrapper86_f1509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 110 79) = a (.virt 7003) - a (.virt 17206) := by
  have c7649 := (publicBatchWrapper86_copies239 a h).2.1
  have c7650 := (publicBatchWrapper86_copies239 a h).2.2.1
  have c7651 := (publicBatchWrapper86_copies239 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_110_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row110 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_110_19
  simp only [← c7649, ← c7650, k3, ← c7651] at e_110_19
  have hr := e_110_19
  linear_combination hr

theorem publicBatchWrapper86_f1510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 31) = a (.wire 37 15) * a (.wire 110 79) := by
  have c7652 := (publicBatchWrapper86_copies239 a h).2.2.2.2.1
  have c7653 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.1
  have c7654 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.1
  have e_111_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_7
  simp only [← c7652, ← c7653, ← c7654] at e_111_7
  have hr := e_111_7
  linear_combination hr

theorem publicBatchWrapper86_f1511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 31) = a (.virt 200) := by
  have c7655 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.1
  exact c7655

theorem publicBatchWrapper86_f1512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 3) = a (.virt 7004) - a (.virt 17207) := by
  have c7656 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.1
  have c7657 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.1
  have c7658 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_0
  simp only [← c7656, ← c7657, k3, ← c7658] at e_112_0
  have hr := e_112_0
  linear_combination hr

theorem publicBatchWrapper86_f1513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 35) = a (.wire 37 15) * a (.wire 112 3) := by
  have c7659 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7660 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7661 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_8
  simp only [← c7659, ← c7660, ← c7661] at e_111_8
  have hr := e_111_8
  linear_combination hr

theorem publicBatchWrapper86_f1514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 35) = a (.virt 200) := by
  have c7662 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7662

theorem publicBatchWrapper86_f1515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 7) = a (.virt 7005) - a (.virt 17208) := by
  have c7663 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7664 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7665 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_1
  simp only [← c7663, ← c7664, k3, ← c7665] at e_112_1
  have hr := e_112_1
  linear_combination hr

theorem publicBatchWrapper86_f1516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 39) = a (.wire 37 15) * a (.wire 112 7) := by
  have c7666 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7667 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7668 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_9
  simp only [← c7666, ← c7667, ← c7668] at e_111_9
  have hr := e_111_9
  linear_combination hr

theorem publicBatchWrapper86_f1517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 39) = a (.virt 200) := by
  have c7669 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7669

theorem publicBatchWrapper86_f1518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 11) = a (.virt 7006) - a (.virt 17209) := by
  have c7670 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7671 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7672 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_2
  simp only [← c7670, ← c7671, k3, ← c7672] at e_112_2
  have hr := e_112_2
  linear_combination hr

theorem publicBatchWrapper86_f1519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 43) = a (.wire 37 15) * a (.wire 112 11) := by
  have c7673 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7674 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7675 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_10
  simp only [← c7673, ← c7674, ← c7675] at e_111_10
  have hr := e_111_10
  linear_combination hr

theorem publicBatchWrapper86_f1520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 43) = a (.virt 200) := by
  have c7676 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7676

theorem publicBatchWrapper86_f1521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 15) = a (.virt 7007) - a (.virt 17210) := by
  have c7677 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7678 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7679 := (publicBatchWrapper86_copies239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_3
  simp only [← c7677, ← c7678, k3, ← c7679] at e_112_3
  have hr := e_112_3
  linear_combination hr

theorem publicBatchWrapper86_f1522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 47) = a (.wire 37 15) * a (.wire 112 15) := by
  have c7680 := (publicBatchWrapper86_copies240 a h).1
  have c7681 := (publicBatchWrapper86_copies240 a h).2.1
  have c7682 := (publicBatchWrapper86_copies240 a h).2.2.1
  have e_111_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_11
  simp only [← c7680, ← c7681, ← c7682] at e_111_11
  have hr := e_111_11
  linear_combination hr

theorem publicBatchWrapper86_f1523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 47) = a (.virt 200) := by
  have c7683 := (publicBatchWrapper86_copies240 a h).2.2.2.1
  exact c7683

theorem publicBatchWrapper86_f1524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 19) = a (.virt 7008) - a (.virt 17211) := by
  have c7684 := (publicBatchWrapper86_copies240 a h).2.2.2.2.1
  have c7685 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.1
  have c7686 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_4
  simp only [← c7684, ← c7685, k3, ← c7686] at e_112_4
  have hr := e_112_4
  linear_combination hr

theorem publicBatchWrapper86_f1525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 51) = a (.wire 37 15) * a (.wire 112 19) := by
  have c7687 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.1
  have c7688 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.1
  have c7689 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.1
  have e_111_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_12
  simp only [← c7687, ← c7688, ← c7689] at e_111_12
  have hr := e_111_12
  linear_combination hr

theorem publicBatchWrapper86_f1526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 51) = a (.virt 200) := by
  have c7690 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c7690

theorem publicBatchWrapper86_f1527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 23) = a (.virt 7009) - a (.virt 17212) := by
  have c7691 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7692 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7693 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_5
  simp only [← c7691, ← c7692, k3, ← c7693] at e_112_5
  have hr := e_112_5
  linear_combination hr

theorem publicBatchWrapper86_f1528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 55) = a (.wire 37 15) * a (.wire 112 23) := by
  have c7694 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7695 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7696 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_13
  simp only [← c7694, ← c7695, ← c7696] at e_111_13
  have hr := e_111_13
  linear_combination hr

theorem publicBatchWrapper86_f1529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 55) = a (.virt 200) := by
  have c7697 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7697

theorem publicBatchWrapper86_f1530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 27) = a (.virt 7203) - a (.virt 17206) := by
  have c7698 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7699 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7700 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_6
  simp only [← c7698, ← c7699, k3, ← c7700] at e_112_6
  have hr := e_112_6
  linear_combination hr

theorem publicBatchWrapper86_f1531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 59) = a (.wire 37 51) * a (.wire 112 27) := by
  have c7701 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7702 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7703 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_14
  simp only [← c7701, ← c7702, ← c7703] at e_111_14
  have hr := e_111_14
  linear_combination hr

theorem publicBatchWrapper86_f1532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 59) = a (.virt 200) := by
  have c7704 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7704

theorem publicBatchWrapper86_f1533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 31) = a (.virt 7204) - a (.virt 17207) := by
  have c7705 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7706 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7707 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_7
  simp only [← c7705, ← c7706, k3, ← c7707] at e_112_7
  have hr := e_112_7
  linear_combination hr

theorem publicBatchWrapper86_f1534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 63) = a (.wire 37 51) * a (.wire 112 31) := by
  have c7708 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7709 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7710 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_15
  simp only [← c7708, ← c7709, ← c7710] at e_111_15
  have hr := e_111_15
  linear_combination hr

theorem publicBatchWrapper86_f1535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 63) = a (.virt 200) := by
  have c7711 := (publicBatchWrapper86_copies240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c7711

theorem publicBatchWrapper86_f1536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 35) = a (.virt 7205) - a (.virt 17208) := by
  have c7712 := (publicBatchWrapper86_copies241 a h).1
  have c7713 := (publicBatchWrapper86_copies241 a h).2.1
  have c7714 := (publicBatchWrapper86_copies241 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_8
  simp only [← c7712, ← c7713, k3, ← c7714] at e_112_8
  have hr := e_112_8
  linear_combination hr

theorem publicBatchWrapper86_f1537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 67) = a (.wire 37 51) * a (.wire 112 35) := by
  have c7715 := (publicBatchWrapper86_copies241 a h).2.2.2.1
  have c7716 := (publicBatchWrapper86_copies241 a h).2.2.2.2.1
  have c7717 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.1
  have e_111_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_16
  simp only [← c7715, ← c7716, ← c7717] at e_111_16
  have hr := e_111_16
  linear_combination hr

theorem publicBatchWrapper86_f1538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 67) = a (.virt 200) := by
  have c7718 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.1
  exact c7718

theorem publicBatchWrapper86_f1539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 39) = a (.virt 7206) - a (.virt 17209) := by
  have c7719 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.1
  have c7720 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.1
  have c7721 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_9
  simp only [← c7719, ← c7720, k3, ← c7721] at e_112_9
  have hr := e_112_9
  linear_combination hr

theorem publicBatchWrapper86_f1540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 71) = a (.wire 37 51) * a (.wire 112 39) := by
  have c7722 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7723 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7724 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_17
  simp only [← c7722, ← c7723, ← c7724] at e_111_17
  have hr := e_111_17
  linear_combination hr

theorem publicBatchWrapper86_f1541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 71) = a (.virt 200) := by
  have c7725 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7725

theorem publicBatchWrapper86_f1542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 43) = a (.virt 7207) - a (.virt 17210) := by
  have c7726 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7727 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7728 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_10
  simp only [← c7726, ← c7727, k3, ← c7728] at e_112_10
  have hr := e_112_10
  linear_combination hr

theorem publicBatchWrapper86_f1543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 75) = a (.wire 37 51) * a (.wire 112 43) := by
  have c7729 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7730 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7731 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_18
  simp only [← c7729, ← c7730, ← c7731] at e_111_18
  have hr := e_111_18
  linear_combination hr

theorem publicBatchWrapper86_f1544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 75) = a (.virt 200) := by
  have c7732 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7732

theorem publicBatchWrapper86_f1545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 47) = a (.virt 7208) - a (.virt 17211) := by
  have c7733 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7734 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7735 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_11
  simp only [← c7733, ← c7734, k3, ← c7735] at e_112_11
  have hr := e_112_11
  linear_combination hr

theorem publicBatchWrapper86_f1546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 79) = a (.wire 37 51) * a (.wire 112 47) := by
  have c7736 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7737 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7738 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_111_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row111 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_111_19
  simp only [← c7736, ← c7737, ← c7738] at e_111_19
  have hr := e_111_19
  linear_combination hr

theorem publicBatchWrapper86_f1547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 111 79) = a (.virt 200) := by
  have c7739 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7739

theorem publicBatchWrapper86_f1548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 51) = a (.virt 7209) - a (.virt 17212) := by
  have c7740 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7741 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7742 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_12
  simp only [← c7740, ← c7741, k3, ← c7742] at e_112_12
  have hr := e_112_12
  linear_combination hr

theorem publicBatchWrapper86_f1549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 3) = a (.wire 37 51) * a (.wire 112 51) := by
  have c7743 := (publicBatchWrapper86_copies241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7744 := (publicBatchWrapper86_copies242 a h).1
  have c7745 := (publicBatchWrapper86_copies242 a h).2.1
  have e_113_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_0
  simp only [← c7743, ← c7744, ← c7745] at e_113_0
  have hr := e_113_0
  linear_combination hr

theorem publicBatchWrapper86_f1550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 3) = a (.virt 200) := by
  have c7746 := (publicBatchWrapper86_copies242 a h).2.2.1
  exact c7746

theorem publicBatchWrapper86_f1551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 55) = a (.virt 7403) - a (.virt 17206) := by
  have c7747 := (publicBatchWrapper86_copies242 a h).2.2.2.1
  have c7748 := (publicBatchWrapper86_copies242 a h).2.2.2.2.1
  have c7749 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_13
  simp only [← c7747, ← c7748, k3, ← c7749] at e_112_13
  have hr := e_112_13
  linear_combination hr

theorem publicBatchWrapper86_f1552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 7) = a (.wire 39 7) * a (.wire 112 55) := by
  have c7750 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.1
  have c7751 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.1
  have c7752 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.1
  have e_113_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_1
  simp only [← c7750, ← c7751, ← c7752] at e_113_1
  have hr := e_113_1
  linear_combination hr

theorem publicBatchWrapper86_f1553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 7) = a (.virt 200) := by
  have c7753 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.1
  exact c7753

theorem publicBatchWrapper86_f1554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 59) = a (.virt 7404) - a (.virt 17207) := by
  have c7754 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7755 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7756 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_14
  simp only [← c7754, ← c7755, k3, ← c7756] at e_112_14
  have hr := e_112_14
  linear_combination hr

theorem publicBatchWrapper86_f1555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 11) = a (.wire 39 7) * a (.wire 112 59) := by
  have c7757 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7758 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7759 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_2
  simp only [← c7757, ← c7758, ← c7759] at e_113_2
  have hr := e_113_2
  linear_combination hr

theorem publicBatchWrapper86_f1556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 11) = a (.virt 200) := by
  have c7760 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7760

theorem publicBatchWrapper86_f1557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 63) = a (.virt 7405) - a (.virt 17208) := by
  have c7761 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7762 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7763 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_15
  simp only [← c7761, ← c7762, k3, ← c7763] at e_112_15
  have hr := e_112_15
  linear_combination hr

theorem publicBatchWrapper86_f1558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 15) = a (.wire 39 7) * a (.wire 112 63) := by
  have c7764 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7765 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7766 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_3
  simp only [← c7764, ← c7765, ← c7766] at e_113_3
  have hr := e_113_3
  linear_combination hr

theorem publicBatchWrapper86_f1559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 15) = a (.virt 200) := by
  have c7767 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7767

theorem publicBatchWrapper86_f1560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 67) = a (.virt 7406) - a (.virt 17209) := by
  have c7768 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7769 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7770 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_16
  simp only [← c7768, ← c7769, k3, ← c7770] at e_112_16
  have hr := e_112_16
  linear_combination hr

theorem publicBatchWrapper86_f1561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 19) = a (.wire 39 7) * a (.wire 112 67) := by
  have c7771 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7772 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7773 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_4
  simp only [← c7771, ← c7772, ← c7773] at e_113_4
  have hr := e_113_4
  linear_combination hr

theorem publicBatchWrapper86_f1562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 19) = a (.virt 200) := by
  have c7774 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7774

theorem publicBatchWrapper86_f1563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 71) = a (.virt 7407) - a (.virt 17210) := by
  have c7775 := (publicBatchWrapper86_copies242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7776 := (publicBatchWrapper86_copies243 a h).1
  have c7777 := (publicBatchWrapper86_copies243 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_17
  simp only [← c7775, ← c7776, k3, ← c7777] at e_112_17
  have hr := e_112_17
  linear_combination hr

theorem publicBatchWrapper86_f1564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 23) = a (.wire 39 7) * a (.wire 112 71) := by
  have c7778 := (publicBatchWrapper86_copies243 a h).2.2.1
  have c7779 := (publicBatchWrapper86_copies243 a h).2.2.2.1
  have c7780 := (publicBatchWrapper86_copies243 a h).2.2.2.2.1
  have e_113_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_5
  simp only [← c7778, ← c7779, ← c7780] at e_113_5
  have hr := e_113_5
  linear_combination hr

theorem publicBatchWrapper86_f1565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 23) = a (.virt 200) := by
  have c7781 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.1
  exact c7781

theorem publicBatchWrapper86_f1566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 75) = a (.virt 7408) - a (.virt 17211) := by
  have c7782 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.1
  have c7783 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.1
  have c7784 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_18
  simp only [← c7782, ← c7783, k3, ← c7784] at e_112_18
  have hr := e_112_18
  linear_combination hr

theorem publicBatchWrapper86_f1567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 27) = a (.wire 39 7) * a (.wire 112 75) := by
  have c7785 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.1
  have c7786 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7787 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_6
  simp only [← c7785, ← c7786, ← c7787] at e_113_6
  have hr := e_113_6
  linear_combination hr

theorem publicBatchWrapper86_f1568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 27) = a (.virt 200) := by
  have c7788 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7788

theorem publicBatchWrapper86_f1569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 112 79) = a (.virt 7409) - a (.virt 17212) := by
  have c7789 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7790 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7791 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_112_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row112 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_112_19
  simp only [← c7789, ← c7790, k3, ← c7791] at e_112_19
  have hr := e_112_19
  linear_combination hr

theorem publicBatchWrapper86_f1570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 31) = a (.wire 39 7) * a (.wire 112 79) := by
  have c7792 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7793 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7794 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_7
  simp only [← c7792, ← c7793, ← c7794] at e_113_7
  have hr := e_113_7
  linear_combination hr

theorem publicBatchWrapper86_f1571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 31) = a (.virt 200) := by
  have c7795 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7795

theorem publicBatchWrapper86_f1572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 3) = a (.virt 7603) - a (.virt 17206) := by
  have c7796 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7797 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7798 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_0
  simp only [← c7796, ← c7797, k3, ← c7798] at e_114_0
  have hr := e_114_0
  linear_combination hr

theorem publicBatchWrapper86_f1573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 35) = a (.wire 39 43) * a (.wire 114 3) := by
  have c7799 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7800 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7801 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_8
  simp only [← c7799, ← c7800, ← c7801] at e_113_8
  have hr := e_113_8
  linear_combination hr

theorem publicBatchWrapper86_f1574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 35) = a (.virt 200) := by
  have c7802 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7802

theorem publicBatchWrapper86_f1575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 7) = a (.virt 7604) - a (.virt 17207) := by
  have c7803 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7804 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7805 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_1
  simp only [← c7803, ← c7804, k3, ← c7805] at e_114_1
  have hr := e_114_1
  linear_combination hr

theorem publicBatchWrapper86_f1576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 39) = a (.wire 39 43) * a (.wire 114 7) := by
  have c7806 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7807 := (publicBatchWrapper86_copies243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7808 := (publicBatchWrapper86_copies244 a h).1
  have e_113_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_9
  simp only [← c7806, ← c7807, ← c7808] at e_113_9
  have hr := e_113_9
  linear_combination hr

theorem publicBatchWrapper86_f1577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 39) = a (.virt 200) := by
  have c7809 := (publicBatchWrapper86_copies244 a h).2.1
  exact c7809

theorem publicBatchWrapper86_f1578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 11) = a (.virt 7605) - a (.virt 17208) := by
  have c7810 := (publicBatchWrapper86_copies244 a h).2.2.1
  have c7811 := (publicBatchWrapper86_copies244 a h).2.2.2.1
  have c7812 := (publicBatchWrapper86_copies244 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_2
  simp only [← c7810, ← c7811, k3, ← c7812] at e_114_2
  have hr := e_114_2
  linear_combination hr

theorem publicBatchWrapper86_f1579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 43) = a (.wire 39 43) * a (.wire 114 11) := by
  have c7813 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.1
  have c7814 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.1
  have c7815 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.1
  have e_113_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_10
  simp only [← c7813, ← c7814, ← c7815] at e_113_10
  have hr := e_113_10
  linear_combination hr

theorem publicBatchWrapper86_f1580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 43) = a (.virt 200) := by
  have c7816 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.1
  exact c7816

theorem publicBatchWrapper86_f1581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 15) = a (.virt 7606) - a (.virt 17209) := by
  have c7817 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.1
  have c7818 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7819 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_3
  simp only [← c7817, ← c7818, k3, ← c7819] at e_114_3
  have hr := e_114_3
  linear_combination hr

theorem publicBatchWrapper86_f1582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 47) = a (.wire 39 43) * a (.wire 114 15) := by
  have c7820 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7821 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7822 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_11
  simp only [← c7820, ← c7821, ← c7822] at e_113_11
  have hr := e_113_11
  linear_combination hr

theorem publicBatchWrapper86_f1583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 47) = a (.virt 200) := by
  have c7823 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7823

theorem publicBatchWrapper86_f1584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 19) = a (.virt 7607) - a (.virt 17210) := by
  have c7824 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7825 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7826 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_4
  simp only [← c7824, ← c7825, k3, ← c7826] at e_114_4
  have hr := e_114_4
  linear_combination hr

theorem publicBatchWrapper86_f1585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 51) = a (.wire 39 43) * a (.wire 114 19) := by
  have c7827 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7828 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7829 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_12
  simp only [← c7827, ← c7828, ← c7829] at e_113_12
  have hr := e_113_12
  linear_combination hr

theorem publicBatchWrapper86_f1586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 51) = a (.virt 200) := by
  have c7830 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7830

theorem publicBatchWrapper86_f1587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 23) = a (.virt 7608) - a (.virt 17211) := by
  have c7831 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7832 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7833 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_5
  simp only [← c7831, ← c7832, k3, ← c7833] at e_114_5
  have hr := e_114_5
  linear_combination hr

theorem publicBatchWrapper86_f1588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 55) = a (.wire 39 43) * a (.wire 114 23) := by
  have c7834 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7835 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7836 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_13
  simp only [← c7834, ← c7835, ← c7836] at e_113_13
  have hr := e_113_13
  linear_combination hr

theorem publicBatchWrapper86_f1589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 55) = a (.virt 200) := by
  have c7837 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7837

theorem publicBatchWrapper86_f1590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 27) = a (.virt 7609) - a (.virt 17212) := by
  have c7838 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7839 := (publicBatchWrapper86_copies244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7840 := (publicBatchWrapper86_copies245 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_6
  simp only [← c7838, ← c7839, k3, ← c7840] at e_114_6
  have hr := e_114_6
  linear_combination hr

theorem publicBatchWrapper86_f1591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 59) = a (.wire 39 43) * a (.wire 114 27) := by
  have c7841 := (publicBatchWrapper86_copies245 a h).2.1
  have c7842 := (publicBatchWrapper86_copies245 a h).2.2.1
  have c7843 := (publicBatchWrapper86_copies245 a h).2.2.2.1
  have e_113_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_14
  simp only [← c7841, ← c7842, ← c7843] at e_113_14
  have hr := e_113_14
  linear_combination hr

theorem publicBatchWrapper86_f1592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 59) = a (.virt 200) := by
  have c7844 := (publicBatchWrapper86_copies245 a h).2.2.2.2.1
  exact c7844

theorem publicBatchWrapper86_f1593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 31) = a (.virt 7803) - a (.virt 17206) := by
  have c7845 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.1
  have c7846 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.1
  have c7847 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_7
  simp only [← c7845, ← c7846, k3, ← c7847] at e_114_7
  have hr := e_114_7
  linear_combination hr

theorem publicBatchWrapper86_f1594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 63) = a (.wire 39 79) * a (.wire 114 31) := by
  have c7848 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.1
  have c7849 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.1
  have c7850 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_113_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_15
  simp only [← c7848, ← c7849, ← c7850] at e_113_15
  have hr := e_113_15
  linear_combination hr

theorem publicBatchWrapper86_f1595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 63) = a (.virt 200) := by
  have c7851 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c7851

theorem publicBatchWrapper86_f1596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 35) = a (.virt 7804) - a (.virt 17207) := by
  have c7852 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7853 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7854 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_8
  simp only [← c7852, ← c7853, k3, ← c7854] at e_114_8
  have hr := e_114_8
  linear_combination hr

theorem publicBatchWrapper86_f1597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 67) = a (.wire 39 79) * a (.wire 114 35) := by
  have c7855 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7856 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7857 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_16
  simp only [← c7855, ← c7856, ← c7857] at e_113_16
  have hr := e_113_16
  linear_combination hr

theorem publicBatchWrapper86_f1598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 67) = a (.virt 200) := by
  have c7858 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7858

theorem publicBatchWrapper86_f1599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 39) = a (.virt 7805) - a (.virt 17208) := by
  have c7859 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7860 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7861 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_9
  simp only [← c7859, ← c7860, k3, ← c7861] at e_114_9
  have hr := e_114_9
  linear_combination hr

theorem publicBatchWrapper86_f1600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 71) = a (.wire 39 79) * a (.wire 114 39) := by
  have c7862 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7863 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7864 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_113_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_17
  simp only [← c7862, ← c7863, ← c7864] at e_113_17
  have hr := e_113_17
  linear_combination hr

theorem publicBatchWrapper86_f1601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 71) = a (.virt 200) := by
  have c7865 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7865

theorem publicBatchWrapper86_f1602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 43) = a (.virt 7806) - a (.virt 17209) := by
  have c7866 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7867 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7868 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_10
  simp only [← c7866, ← c7867, k3, ← c7868] at e_114_10
  have hr := e_114_10
  linear_combination hr

theorem publicBatchWrapper86_f1603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 75) = a (.wire 39 79) * a (.wire 114 43) := by
  have c7869 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7870 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7871 := (publicBatchWrapper86_copies245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_113_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_18
  simp only [← c7869, ← c7870, ← c7871] at e_113_18
  have hr := e_113_18
  linear_combination hr

theorem publicBatchWrapper86_f1604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 75) = a (.virt 200) := by
  have c7872 := (publicBatchWrapper86_copies246 a h).1
  exact c7872

theorem publicBatchWrapper86_f1605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 47) = a (.virt 7807) - a (.virt 17210) := by
  have c7873 := (publicBatchWrapper86_copies246 a h).2.1
  have c7874 := (publicBatchWrapper86_copies246 a h).2.2.1
  have c7875 := (publicBatchWrapper86_copies246 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_11
  simp only [← c7873, ← c7874, k3, ← c7875] at e_114_11
  have hr := e_114_11
  linear_combination hr

theorem publicBatchWrapper86_f1606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 79) = a (.wire 39 79) * a (.wire 114 47) := by
  have c7876 := (publicBatchWrapper86_copies246 a h).2.2.2.2.1
  have c7877 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.1
  have c7878 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.1
  have e_113_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row113 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_113_19
  simp only [← c7876, ← c7877, ← c7878] at e_113_19
  have hr := e_113_19
  linear_combination hr

theorem publicBatchWrapper86_f1607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 113 79) = a (.virt 200) := by
  have c7879 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.1
  exact c7879

theorem publicBatchWrapper86_f1608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 51) = a (.virt 7808) - a (.virt 17211) := by
  have c7880 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.1
  have c7881 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.1
  have c7882 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_12
  simp only [← c7880, ← c7881, k3, ← c7882] at e_114_12
  have hr := e_114_12
  linear_combination hr

theorem publicBatchWrapper86_f1609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 3) = a (.wire 39 79) * a (.wire 114 51) := by
  have c7883 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7884 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7885 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_0
  simp only [← c7883, ← c7884, ← c7885] at e_115_0
  have hr := e_115_0
  linear_combination hr

theorem publicBatchWrapper86_f1610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 3) = a (.virt 200) := by
  have c7886 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7886

theorem publicBatchWrapper86_f1611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 55) = a (.virt 7809) - a (.virt 17212) := by
  have c7887 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7888 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7889 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_13
  simp only [← c7887, ← c7888, k3, ← c7889] at e_114_13
  have hr := e_114_13
  linear_combination hr

theorem publicBatchWrapper86_f1612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 7) = a (.wire 39 79) * a (.wire 114 55) := by
  have c7890 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7891 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7892 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_1
  simp only [← c7890, ← c7891, ← c7892] at e_115_1
  have hr := e_115_1
  linear_combination hr

theorem publicBatchWrapper86_f1613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 7) = a (.virt 200) := by
  have c7893 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7893

theorem publicBatchWrapper86_f1614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 59) = a (.virt 8003) - a (.virt 17206) := by
  have c7894 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7895 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7896 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_14
  simp only [← c7894, ← c7895, k3, ← c7896] at e_114_14
  have hr := e_114_14
  linear_combination hr

theorem publicBatchWrapper86_f1615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 11) = a (.wire 41 35) * a (.wire 114 59) := by
  have c7897 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7898 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7899 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_2
  simp only [← c7897, ← c7898, ← c7899] at e_115_2
  have hr := e_115_2
  linear_combination hr

theorem publicBatchWrapper86_f1616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 11) = a (.virt 200) := by
  have c7900 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7900

theorem publicBatchWrapper86_f1617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 63) = a (.virt 8004) - a (.virt 17207) := by
  have c7901 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7902 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7903 := (publicBatchWrapper86_copies246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_15
  simp only [← c7901, ← c7902, k3, ← c7903] at e_114_15
  have hr := e_114_15
  linear_combination hr

theorem publicBatchWrapper86_f1618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 15) = a (.wire 41 35) * a (.wire 114 63) := by
  have c7904 := (publicBatchWrapper86_copies247 a h).1
  have c7905 := (publicBatchWrapper86_copies247 a h).2.1
  have c7906 := (publicBatchWrapper86_copies247 a h).2.2.1
  have e_115_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_3
  simp only [← c7904, ← c7905, ← c7906] at e_115_3
  have hr := e_115_3
  linear_combination hr

theorem publicBatchWrapper86_f1619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 15) = a (.virt 200) := by
  have c7907 := (publicBatchWrapper86_copies247 a h).2.2.2.1
  exact c7907

theorem publicBatchWrapper86_f1620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 67) = a (.virt 8005) - a (.virt 17208) := by
  have c7908 := (publicBatchWrapper86_copies247 a h).2.2.2.2.1
  have c7909 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.1
  have c7910 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_16
  simp only [← c7908, ← c7909, k3, ← c7910] at e_114_16
  have hr := e_114_16
  linear_combination hr

theorem publicBatchWrapper86_f1621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 19) = a (.wire 41 35) * a (.wire 114 67) := by
  have c7911 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.1
  have c7912 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.1
  have c7913 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.1
  have e_115_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_4
  simp only [← c7911, ← c7912, ← c7913] at e_115_4
  have hr := e_115_4
  linear_combination hr

theorem publicBatchWrapper86_f1622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 19) = a (.virt 200) := by
  have c7914 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c7914

theorem publicBatchWrapper86_f1623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 71) = a (.virt 8006) - a (.virt 17209) := by
  have c7915 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7916 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7917 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_17
  simp only [← c7915, ← c7916, k3, ← c7917] at e_114_17
  have hr := e_114_17
  linear_combination hr

theorem publicBatchWrapper86_f1624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 23) = a (.wire 41 35) * a (.wire 114 71) := by
  have c7918 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7919 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7920 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_5
  simp only [← c7918, ← c7919, ← c7920] at e_115_5
  have hr := e_115_5
  linear_combination hr

theorem publicBatchWrapper86_f1625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 23) = a (.virt 200) := by
  have c7921 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7921

theorem publicBatchWrapper86_f1626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 75) = a (.virt 8007) - a (.virt 17210) := by
  have c7922 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7923 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7924 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_18
  simp only [← c7922, ← c7923, k3, ← c7924] at e_114_18
  have hr := e_114_18
  linear_combination hr

theorem publicBatchWrapper86_f1627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 27) = a (.wire 41 35) * a (.wire 114 75) := by
  have c7925 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7926 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7927 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_6
  simp only [← c7925, ← c7926, ← c7927] at e_115_6
  have hr := e_115_6
  linear_combination hr

theorem publicBatchWrapper86_f1628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 27) = a (.virt 200) := by
  have c7928 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7928

theorem publicBatchWrapper86_f1629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 114 79) = a (.virt 8008) - a (.virt 17211) := by
  have c7929 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7930 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7931 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_114_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row114 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_114_19
  simp only [← c7929, ← c7930, k3, ← c7931] at e_114_19
  have hr := e_114_19
  linear_combination hr

theorem publicBatchWrapper86_f1630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 31) = a (.wire 41 35) * a (.wire 114 79) := by
  have c7932 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7933 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7934 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_7
  simp only [← c7932, ← c7933, ← c7934] at e_115_7
  have hr := e_115_7
  linear_combination hr

theorem publicBatchWrapper86_f1631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 31) = a (.virt 200) := by
  have c7935 := (publicBatchWrapper86_copies247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c7935

theorem publicBatchWrapper86_f1632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 3) = a (.virt 8009) - a (.virt 17212) := by
  have c7936 := (publicBatchWrapper86_copies248 a h).1
  have c7937 := (publicBatchWrapper86_copies248 a h).2.1
  have c7938 := (publicBatchWrapper86_copies248 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_0
  simp only [← c7936, ← c7937, k3, ← c7938] at e_116_0
  have hr := e_116_0
  linear_combination hr

theorem publicBatchWrapper86_f1633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 35) = a (.wire 41 35) * a (.wire 116 3) := by
  have c7939 := (publicBatchWrapper86_copies248 a h).2.2.2.1
  have c7940 := (publicBatchWrapper86_copies248 a h).2.2.2.2.1
  have c7941 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.1
  have e_115_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_8
  simp only [← c7939, ← c7940, ← c7941] at e_115_8
  have hr := e_115_8
  linear_combination hr

theorem publicBatchWrapper86_f1634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 35) = a (.virt 200) := by
  have c7942 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.1
  exact c7942

theorem publicBatchWrapper86_f1635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 7) = a (.virt 8203) - a (.virt 17206) := by
  have c7943 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.1
  have c7944 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.1
  have c7945 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_1
  simp only [← c7943, ← c7944, k3, ← c7945] at e_116_1
  have hr := e_116_1
  linear_combination hr

theorem publicBatchWrapper86_f1636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 39) = a (.wire 41 71) * a (.wire 116 7) := by
  have c7946 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7947 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7948 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_9
  simp only [← c7946, ← c7947, ← c7948] at e_115_9
  have hr := e_115_9
  linear_combination hr

theorem publicBatchWrapper86_f1637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 39) = a (.virt 200) := by
  have c7949 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7949

theorem publicBatchWrapper86_f1638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 11) = a (.virt 8204) - a (.virt 17207) := by
  have c7950 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7951 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7952 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_2
  simp only [← c7950, ← c7951, k3, ← c7952] at e_116_2
  have hr := e_116_2
  linear_combination hr

theorem publicBatchWrapper86_f1639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 43) = a (.wire 41 71) * a (.wire 116 11) := by
  have c7953 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7954 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7955 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_10
  simp only [← c7953, ← c7954, ← c7955] at e_115_10
  have hr := e_115_10
  linear_combination hr

theorem publicBatchWrapper86_f1640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 43) = a (.virt 200) := by
  have c7956 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7956

theorem publicBatchWrapper86_f1641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 15) = a (.virt 8205) - a (.virt 17208) := by
  have c7957 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7958 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7959 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_3
  simp only [← c7957, ← c7958, k3, ← c7959] at e_116_3
  have hr := e_116_3
  linear_combination hr

theorem publicBatchWrapper86_f1642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 47) = a (.wire 41 71) * a (.wire 116 15) := by
  have c7960 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7961 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7962 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_11
  simp only [← c7960, ← c7961, ← c7962] at e_115_11
  have hr := e_115_11
  linear_combination hr

theorem publicBatchWrapper86_f1643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 47) = a (.virt 200) := by
  have c7963 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7963

theorem publicBatchWrapper86_f1644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 19) = a (.virt 8206) - a (.virt 17209) := by
  have c7964 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7965 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7966 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_4
  simp only [← c7964, ← c7965, k3, ← c7966] at e_116_4
  have hr := e_116_4
  linear_combination hr

theorem publicBatchWrapper86_f1645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 51) = a (.wire 41 71) * a (.wire 116 19) := by
  have c7967 := (publicBatchWrapper86_copies248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c7968 := (publicBatchWrapper86_copies249 a h).1
  have c7969 := (publicBatchWrapper86_copies249 a h).2.1
  have e_115_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_12
  simp only [← c7967, ← c7968, ← c7969] at e_115_12
  have hr := e_115_12
  linear_combination hr

theorem publicBatchWrapper86_f1646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 51) = a (.virt 200) := by
  have c7970 := (publicBatchWrapper86_copies249 a h).2.2.1
  exact c7970

theorem publicBatchWrapper86_f1647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 23) = a (.virt 8207) - a (.virt 17210) := by
  have c7971 := (publicBatchWrapper86_copies249 a h).2.2.2.1
  have c7972 := (publicBatchWrapper86_copies249 a h).2.2.2.2.1
  have c7973 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_5
  simp only [← c7971, ← c7972, k3, ← c7973] at e_116_5
  have hr := e_116_5
  linear_combination hr

theorem publicBatchWrapper86_f1648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 55) = a (.wire 41 71) * a (.wire 116 23) := by
  have c7974 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.1
  have c7975 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.1
  have c7976 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.1
  have e_115_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_13
  simp only [← c7974, ← c7975, ← c7976] at e_115_13
  have hr := e_115_13
  linear_combination hr

theorem publicBatchWrapper86_f1649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 55) = a (.virt 200) := by
  have c7977 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.1
  exact c7977

theorem publicBatchWrapper86_f1650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 27) = a (.virt 8208) - a (.virt 17211) := by
  have c7978 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.1
  have c7979 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c7980 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_6
  simp only [← c7978, ← c7979, k3, ← c7980] at e_116_6
  have hr := e_116_6
  linear_combination hr

theorem publicBatchWrapper86_f1651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 59) = a (.wire 41 71) * a (.wire 116 27) := by
  have c7981 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7982 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7983 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_14
  simp only [← c7981, ← c7982, ← c7983] at e_115_14
  have hr := e_115_14
  linear_combination hr

theorem publicBatchWrapper86_f1652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 59) = a (.virt 200) := by
  have c7984 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7984

theorem publicBatchWrapper86_f1653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 31) = a (.virt 8209) - a (.virt 17212) := by
  have c7985 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7986 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7987 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_7
  simp only [← c7985, ← c7986, k3, ← c7987] at e_116_7
  have hr := e_116_7
  linear_combination hr

theorem publicBatchWrapper86_f1654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 63) = a (.wire 41 71) * a (.wire 116 31) := by
  have c7988 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7989 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7990 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_15
  simp only [← c7988, ← c7989, ← c7990] at e_115_15
  have hr := e_115_15
  linear_combination hr

theorem publicBatchWrapper86_f1655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 63) = a (.virt 200) := by
  have c7991 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7991

theorem publicBatchWrapper86_f1656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 35) = a (.virt 8403) - a (.virt 17206) := by
  have c7992 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7993 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7994 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_8
  simp only [← c7992, ← c7993, k3, ← c7994] at e_116_8
  have hr := e_116_8
  linear_combination hr

theorem publicBatchWrapper86_f1657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 67) = a (.wire 43 27) * a (.wire 116 35) := by
  have c7995 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7996 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c7997 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_16
  simp only [← c7995, ← c7996, ← c7997] at e_115_16
  have hr := e_115_16
  linear_combination hr

theorem publicBatchWrapper86_f1658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 67) = a (.virt 200) := by
  have c7998 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c7998

theorem publicBatchWrapper86_f1659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 39) = a (.virt 8404) - a (.virt 17207) := by
  have c7999 := (publicBatchWrapper86_copies249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8000 := (publicBatchWrapper86_copies250 a h).1
  have c8001 := (publicBatchWrapper86_copies250 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_9
  simp only [← c7999, ← c8000, k3, ← c8001] at e_116_9
  have hr := e_116_9
  linear_combination hr

theorem publicBatchWrapper86_f1660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 71) = a (.wire 43 27) * a (.wire 116 39) := by
  have c8002 := (publicBatchWrapper86_copies250 a h).2.2.1
  have c8003 := (publicBatchWrapper86_copies250 a h).2.2.2.1
  have c8004 := (publicBatchWrapper86_copies250 a h).2.2.2.2.1
  have e_115_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_17
  simp only [← c8002, ← c8003, ← c8004] at e_115_17
  have hr := e_115_17
  linear_combination hr

theorem publicBatchWrapper86_f1661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 71) = a (.virt 200) := by
  have c8005 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.1
  exact c8005

theorem publicBatchWrapper86_f1662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 43) = a (.virt 8405) - a (.virt 17208) := by
  have c8006 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.1
  have c8007 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.1
  have c8008 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_10
  simp only [← c8006, ← c8007, k3, ← c8008] at e_116_10
  have hr := e_116_10
  linear_combination hr

theorem publicBatchWrapper86_f1663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 75) = a (.wire 43 27) * a (.wire 116 43) := by
  have c8009 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.1
  have c8010 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8011 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_18
  simp only [← c8009, ← c8010, ← c8011] at e_115_18
  have hr := e_115_18
  linear_combination hr

theorem publicBatchWrapper86_f1664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 75) = a (.virt 200) := by
  have c8012 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8012

theorem publicBatchWrapper86_f1665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 47) = a (.virt 8406) - a (.virt 17209) := by
  have c8013 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8014 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8015 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_11
  simp only [← c8013, ← c8014, k3, ← c8015] at e_116_11
  have hr := e_116_11
  linear_combination hr

theorem publicBatchWrapper86_f1666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 79) = a (.wire 43 27) * a (.wire 116 47) := by
  have c8016 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8017 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8018 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_115_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row115 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_115_19
  simp only [← c8016, ← c8017, ← c8018] at e_115_19
  have hr := e_115_19
  linear_combination hr

theorem publicBatchWrapper86_f1667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 115 79) = a (.virt 200) := by
  have c8019 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8019

theorem publicBatchWrapper86_f1668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 51) = a (.virt 8407) - a (.virt 17210) := by
  have c8020 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8021 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8022 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_12
  simp only [← c8020, ← c8021, k3, ← c8022] at e_116_12
  have hr := e_116_12
  linear_combination hr

theorem publicBatchWrapper86_f1669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 3) = a (.wire 43 27) * a (.wire 116 51) := by
  have c8023 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8024 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8025 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_0
  simp only [← c8023, ← c8024, ← c8025] at e_117_0
  have hr := e_117_0
  linear_combination hr

theorem publicBatchWrapper86_f1670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 3) = a (.virt 200) := by
  have c8026 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8026

theorem publicBatchWrapper86_f1671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 55) = a (.virt 8408) - a (.virt 17211) := by
  have c8027 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8028 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8029 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_13
  simp only [← c8027, ← c8028, k3, ← c8029] at e_116_13
  have hr := e_116_13
  linear_combination hr

theorem publicBatchWrapper86_f1672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 7) = a (.wire 43 27) * a (.wire 116 55) := by
  have c8030 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8031 := (publicBatchWrapper86_copies250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8032 := (publicBatchWrapper86_copies251 a h).1
  have e_117_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_1
  simp only [← c8030, ← c8031, ← c8032] at e_117_1
  have hr := e_117_1
  linear_combination hr

theorem publicBatchWrapper86_f1673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 7) = a (.virt 200) := by
  have c8033 := (publicBatchWrapper86_copies251 a h).2.1
  exact c8033

theorem publicBatchWrapper86_f1674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 59) = a (.virt 8409) - a (.virt 17212) := by
  have c8034 := (publicBatchWrapper86_copies251 a h).2.2.1
  have c8035 := (publicBatchWrapper86_copies251 a h).2.2.2.1
  have c8036 := (publicBatchWrapper86_copies251 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_14
  simp only [← c8034, ← c8035, k3, ← c8036] at e_116_14
  have hr := e_116_14
  linear_combination hr

theorem publicBatchWrapper86_f1675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 11) = a (.wire 43 27) * a (.wire 116 59) := by
  have c8037 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.1
  have c8038 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.1
  have c8039 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.1
  have e_117_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_2
  simp only [← c8037, ← c8038, ← c8039] at e_117_2
  have hr := e_117_2
  linear_combination hr

theorem publicBatchWrapper86_f1676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 11) = a (.virt 200) := by
  have c8040 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.1
  exact c8040

theorem publicBatchWrapper86_f1677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 63) = a (.virt 8603) - a (.virt 17206) := by
  have c8041 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.1
  have c8042 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8043 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_15
  simp only [← c8041, ← c8042, k3, ← c8043] at e_116_15
  have hr := e_116_15
  linear_combination hr

theorem publicBatchWrapper86_f1678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 15) = a (.wire 43 63) * a (.wire 116 63) := by
  have c8044 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8045 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8046 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_3
  simp only [← c8044, ← c8045, ← c8046] at e_117_3
  have hr := e_117_3
  linear_combination hr

theorem publicBatchWrapper86_f1679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 15) = a (.virt 200) := by
  have c8047 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8047

theorem publicBatchWrapper86_f1680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 67) = a (.virt 8604) - a (.virt 17207) := by
  have c8048 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8049 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8050 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_16
  simp only [← c8048, ← c8049, k3, ← c8050] at e_116_16
  have hr := e_116_16
  linear_combination hr

theorem publicBatchWrapper86_f1681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 19) = a (.wire 43 63) * a (.wire 116 67) := by
  have c8051 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8052 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8053 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_4
  simp only [← c8051, ← c8052, ← c8053] at e_117_4
  have hr := e_117_4
  linear_combination hr

theorem publicBatchWrapper86_f1682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 19) = a (.virt 200) := by
  have c8054 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8054

theorem publicBatchWrapper86_f1683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 71) = a (.virt 8605) - a (.virt 17208) := by
  have c8055 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8056 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8057 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_17
  simp only [← c8055, ← c8056, k3, ← c8057] at e_116_17
  have hr := e_116_17
  linear_combination hr

theorem publicBatchWrapper86_f1684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 23) = a (.wire 43 63) * a (.wire 116 71) := by
  have c8058 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8059 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8060 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_5
  simp only [← c8058, ← c8059, ← c8060] at e_117_5
  have hr := e_117_5
  linear_combination hr

theorem publicBatchWrapper86_f1685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 23) = a (.virt 200) := by
  have c8061 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8061

theorem publicBatchWrapper86_f1686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 75) = a (.virt 8606) - a (.virt 17209) := by
  have c8062 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8063 := (publicBatchWrapper86_copies251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8064 := (publicBatchWrapper86_copies252 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_18
  simp only [← c8062, ← c8063, k3, ← c8064] at e_116_18
  have hr := e_116_18
  linear_combination hr

theorem publicBatchWrapper86_f1687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 27) = a (.wire 43 63) * a (.wire 116 75) := by
  have c8065 := (publicBatchWrapper86_copies252 a h).2.1
  have c8066 := (publicBatchWrapper86_copies252 a h).2.2.1
  have c8067 := (publicBatchWrapper86_copies252 a h).2.2.2.1
  have e_117_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_6
  simp only [← c8065, ← c8066, ← c8067] at e_117_6
  have hr := e_117_6
  linear_combination hr

theorem publicBatchWrapper86_f1688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 27) = a (.virt 200) := by
  have c8068 := (publicBatchWrapper86_copies252 a h).2.2.2.2.1
  exact c8068

theorem publicBatchWrapper86_f1689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 116 79) = a (.virt 8607) - a (.virt 17210) := by
  have c8069 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.1
  have c8070 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.1
  have c8071 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_116_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row116 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_116_19
  simp only [← c8069, ← c8070, k3, ← c8071] at e_116_19
  have hr := e_116_19
  linear_combination hr

theorem publicBatchWrapper86_f1690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 31) = a (.wire 43 63) * a (.wire 116 79) := by
  have c8072 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.1
  have c8073 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.1
  have c8074 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_117_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_7
  simp only [← c8072, ← c8073, ← c8074] at e_117_7
  have hr := e_117_7
  linear_combination hr

theorem publicBatchWrapper86_f1691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 31) = a (.virt 200) := by
  have c8075 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c8075

theorem publicBatchWrapper86_f1692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 3) = a (.virt 8608) - a (.virt 17211) := by
  have c8076 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8077 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8078 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_0
  simp only [← c8076, ← c8077, k3, ← c8078] at e_118_0
  have hr := e_118_0
  linear_combination hr

theorem publicBatchWrapper86_f1693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 35) = a (.wire 43 63) * a (.wire 118 3) := by
  have c8079 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8080 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8081 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_8
  simp only [← c8079, ← c8080, ← c8081] at e_117_8
  have hr := e_117_8
  linear_combination hr

theorem publicBatchWrapper86_f1694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 35) = a (.virt 200) := by
  have c8082 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8082

theorem publicBatchWrapper86_f1695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 7) = a (.virt 8609) - a (.virt 17212) := by
  have c8083 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8084 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8085 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_1
  simp only [← c8083, ← c8084, k3, ← c8085] at e_118_1
  have hr := e_118_1
  linear_combination hr

theorem publicBatchWrapper86_f1696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 39) = a (.wire 43 63) * a (.wire 118 7) := by
  have c8086 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8087 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8088 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_9
  simp only [← c8086, ← c8087, ← c8088] at e_117_9
  have hr := e_117_9
  linear_combination hr

theorem publicBatchWrapper86_f1697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 39) = a (.virt 200) := by
  have c8089 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8089

theorem publicBatchWrapper86_f1698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 11) = a (.virt 8803) - a (.virt 17206) := by
  have c8090 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8091 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8092 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_2
  simp only [← c8090, ← c8091, k3, ← c8092] at e_118_2
  have hr := e_118_2
  linear_combination hr

theorem publicBatchWrapper86_f1699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 43) = a (.wire 46 19) * a (.wire 118 11) := by
  have c8093 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8094 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8095 := (publicBatchWrapper86_copies252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_117_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_10
  simp only [← c8093, ← c8094, ← c8095] at e_117_10
  have hr := e_117_10
  linear_combination hr

theorem publicBatchWrapper86_f1700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 43) = a (.virt 200) := by
  have c8096 := (publicBatchWrapper86_copies253 a h).1
  exact c8096

theorem publicBatchWrapper86_f1701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 15) = a (.virt 8804) - a (.virt 17207) := by
  have c8097 := (publicBatchWrapper86_copies253 a h).2.1
  have c8098 := (publicBatchWrapper86_copies253 a h).2.2.1
  have c8099 := (publicBatchWrapper86_copies253 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_3
  simp only [← c8097, ← c8098, k3, ← c8099] at e_118_3
  have hr := e_118_3
  linear_combination hr

theorem publicBatchWrapper86_f1702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 47) = a (.wire 46 19) * a (.wire 118 15) := by
  have c8100 := (publicBatchWrapper86_copies253 a h).2.2.2.2.1
  have c8101 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.1
  have c8102 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.1
  have e_117_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_11
  simp only [← c8100, ← c8101, ← c8102] at e_117_11
  have hr := e_117_11
  linear_combination hr

theorem publicBatchWrapper86_f1703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 47) = a (.virt 200) := by
  have c8103 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.1
  exact c8103

theorem publicBatchWrapper86_f1704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 19) = a (.virt 8805) - a (.virt 17208) := by
  have c8104 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.1
  have c8105 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.1
  have c8106 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_4
  simp only [← c8104, ← c8105, k3, ← c8106] at e_118_4
  have hr := e_118_4
  linear_combination hr

theorem publicBatchWrapper86_f1705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 51) = a (.wire 46 19) * a (.wire 118 19) := by
  have c8107 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8108 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8109 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_12
  simp only [← c8107, ← c8108, ← c8109] at e_117_12
  have hr := e_117_12
  linear_combination hr

theorem publicBatchWrapper86_f1706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 51) = a (.virt 200) := by
  have c8110 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8110

theorem publicBatchWrapper86_f1707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 23) = a (.virt 8806) - a (.virt 17209) := by
  have c8111 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8112 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8113 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_5
  simp only [← c8111, ← c8112, k3, ← c8113] at e_118_5
  have hr := e_118_5
  linear_combination hr

theorem publicBatchWrapper86_f1708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 55) = a (.wire 46 19) * a (.wire 118 23) := by
  have c8114 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8115 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8116 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_13
  simp only [← c8114, ← c8115, ← c8116] at e_117_13
  have hr := e_117_13
  linear_combination hr

theorem publicBatchWrapper86_f1709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 55) = a (.virt 200) := by
  have c8117 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8117

theorem publicBatchWrapper86_f1710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 27) = a (.virt 8807) - a (.virt 17210) := by
  have c8118 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8119 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8120 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_6
  simp only [← c8118, ← c8119, k3, ← c8120] at e_118_6
  have hr := e_118_6
  linear_combination hr

end Plonky2Spec.Generated
