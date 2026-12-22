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

theorem publicBatchWrapper86_f2826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15806)) (a (.wire 165 23)) (a (.virt 18849)) (a (.virt 18850)) := by
  have c21038 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21039 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21040 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21041 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21042 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21043 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21044 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21045 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21046 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21047 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21048 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21049 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21050 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21051 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21052 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21053 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21054 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_318_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_18
  simp only [← c21044, ← c21045, ← c21046] at e_318_18
  have e_318_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_19
  simp only [← c21047, ← c21048, ← c21049] at e_318_19
  have e_320_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_7
  simp only [← c21038, k3, ← c21039, k3, ← c21040] at e_320_7
  have e_320_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_8
  simp only [← c21041, ← c21042, k3, ← c21043] at e_320_8
  have e_320_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_9
  simp only [← c21050, ← c21051, k3, ← c21052] at e_320_9
  refine ⟨?_, ?_⟩
  · have hc := e_318_18
    simp only [e_320_8] at hc
    linear_combination c21053.trans k2 - hc
  · have hc := e_320_9
    simp only [e_320_7, e_318_19, e_320_8] at hc
    linear_combination c21054.trans k2 - hc

theorem publicBatchWrapper86_f2827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15807)) (a (.wire 165 31)) (a (.virt 18851)) (a (.virt 18852)) := by
  have c21055 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21056 := (publicBatchWrapper86_copies658 a h).1
  have c21057 := (publicBatchWrapper86_copies658 a h).2.1
  have c21058 := (publicBatchWrapper86_copies658 a h).2.2.1
  have c21059 := (publicBatchWrapper86_copies658 a h).2.2.2.1
  have c21060 := (publicBatchWrapper86_copies658 a h).2.2.2.2.1
  have c21061 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.1
  have c21062 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.1
  have c21063 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.1
  have c21064 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.1
  have c21065 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.1
  have c21066 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21067 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21068 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21069 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21070 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21071 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_320_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_10
  simp only [← c21055, k3, ← c21056, k3, ← c21057] at e_320_10
  have e_320_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_11
  simp only [← c21058, ← c21059, k3, ← c21060] at e_320_11
  have e_320_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_12
  simp only [← c21067, ← c21068, k3, ← c21069] at e_320_12
  have e_321_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_0
  simp only [← c21061, ← c21062, ← c21063] at e_321_0
  have e_321_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_1
  simp only [← c21064, ← c21065, ← c21066] at e_321_1
  refine ⟨?_, ?_⟩
  · have hc := e_321_0
    simp only [e_320_11] at hc
    linear_combination c21070.trans k2 - hc
  · have hc := e_320_12
    simp only [e_320_10, e_321_1, e_320_11] at hc
    linear_combination c21071.trans k2 - hc

theorem publicBatchWrapper86_f2828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 15808)) (a (.wire 165 39)) (a (.virt 18853)) (a (.virt 18854)) := by
  have c21072 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21073 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21074 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21075 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21076 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21077 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21078 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21079 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21080 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21081 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21082 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21083 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21084 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21085 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21086 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21087 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21088 := (publicBatchWrapper86_copies659 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_320_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_13
  simp only [← c21072, k3, ← c21073, k3, ← c21074] at e_320_13
  have e_320_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_14
  simp only [← c21075, ← c21076, k3, ← c21077] at e_320_14
  have e_320_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_15
  simp only [← c21084, ← c21085, k3, ← c21086] at e_320_15
  have e_321_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_2
  simp only [← c21078, ← c21079, ← c21080] at e_321_2
  have e_321_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_3
  simp only [← c21081, ← c21082, ← c21083] at e_321_3
  refine ⟨?_, ?_⟩
  · have hc := e_321_2
    simp only [e_320_14] at hc
    linear_combination c21087.trans k2 - hc
  · have hc := e_320_15
    simp only [e_320_13, e_321_3, e_320_14] at hc
    linear_combination c21088.trans k2 - hc

theorem publicBatchWrapper86_f2829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 19) = band (a (.virt 18847)) (a (.virt 18849)) := by
  have c21089 := (publicBatchWrapper86_copies659 a h).2.1
  have c21090 := (publicBatchWrapper86_copies659 a h).2.2.1
  have c21091 := (publicBatchWrapper86_copies659 a h).2.2.2.1
  have e_321_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_4
  simp only [← c21089, ← c21090, ← c21091] at e_321_4
  have hr := e_321_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 23) = band (a (.virt 18851)) (a (.virt 18853)) := by
  have c21092 := (publicBatchWrapper86_copies659 a h).2.2.2.2.1
  have c21093 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.1
  have c21094 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.1
  have e_321_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_5
  simp only [← c21092, ← c21093, ← c21094] at e_321_5
  have hr := e_321_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 27) = band (a (.wire 321 19)) (a (.wire 321 23)) := by
  have c21095 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.1
  have c21096 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.1
  have c21097 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.1
  have e_321_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_6
  simp only [← c21095, ← c21096, ← c21097] at e_321_6
  have hr := e_321_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 51) = bor (a (.wire 81 63)) (a (.wire 321 27)) := by
  have c21098 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21099 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21100 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21101 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21102 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21103 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_314_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_12
  simp only [← c21101, ← c21102, k3, ← c21103] at e_314_12
  have e_319_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_4
  simp only [← c21098, ← c21099, ← c21100] at e_319_4
  have hr := e_314_12
  simp only [e_319_4] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 51) = a (.virt 201) := by
  have c21104 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21104

theorem publicBatchWrapper86_f2834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16003)) (a (.wire 165 55)) (a (.virt 18855)) (a (.virt 18856)) := by
  have c21105 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21106 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21107 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21108 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21109 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21110 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21111 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21112 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21113 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21114 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21115 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21116 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21117 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21118 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21119 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21120 := (publicBatchWrapper86_copies660 a h).1
  have c21121 := (publicBatchWrapper86_copies660 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_320_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_16
  simp only [← c21105, k3, ← c21106, k3, ← c21107] at e_320_16
  have e_320_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_17
  simp only [← c21108, ← c21109, k3, ← c21110] at e_320_17
  have e_320_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_18
  simp only [← c21117, ← c21118, k3, ← c21119] at e_320_18
  have e_321_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_7
  simp only [← c21111, ← c21112, ← c21113] at e_321_7
  have e_321_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_8
  simp only [← c21114, ← c21115, ← c21116] at e_321_8
  refine ⟨?_, ?_⟩
  · have hc := e_321_7
    simp only [e_320_17] at hc
    linear_combination c21120.trans k2 - hc
  · have hc := e_320_18
    simp only [e_320_16, e_321_8, e_320_17] at hc
    linear_combination c21121.trans k2 - hc

theorem publicBatchWrapper86_f2835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 55) = bor (a (.wire 83 27)) (a (.virt 18855)) := by
  have c21122 := (publicBatchWrapper86_copies660 a h).2.2.1
  have c21123 := (publicBatchWrapper86_copies660 a h).2.2.2.1
  have c21124 := (publicBatchWrapper86_copies660 a h).2.2.2.2.1
  have c21125 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.1
  have c21126 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.1
  have c21127 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_314_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_13
  simp only [← c21125, ← c21126, k3, ← c21127] at e_314_13
  have e_319_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_5
  simp only [← c21122, ← c21123, ← c21124] at e_319_5
  have hr := e_314_13
  simp only [e_319_5] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 55) = a (.virt 201) := by
  have c21128 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.1
  exact c21128

theorem publicBatchWrapper86_f2837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16004)) (a (.wire 165 63)) (a (.virt 18857)) (a (.virt 18858)) := by
  have c21129 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.1
  have c21130 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21131 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21132 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21133 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21134 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21135 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21136 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21137 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21138 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21139 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21140 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21141 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21142 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21143 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21144 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21145 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_320_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_19
  simp only [← c21129, k3, ← c21130, k3, ← c21131] at e_320_19
  have e_321_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_9
  simp only [← c21135, ← c21136, ← c21137] at e_321_9
  have e_321_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_10
  simp only [← c21138, ← c21139, ← c21140] at e_321_10
  have e_322_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_0
  simp only [← c21132, ← c21133, k3, ← c21134] at e_322_0
  have e_322_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_1
  simp only [← c21141, ← c21142, k3, ← c21143] at e_322_1
  refine ⟨?_, ?_⟩
  · have hc := e_321_9
    simp only [e_322_0] at hc
    linear_combination c21144.trans k2 - hc
  · have hc := e_322_1
    simp only [e_320_19, e_321_10, e_322_0] at hc
    linear_combination c21145.trans k2 - hc

theorem publicBatchWrapper86_f2838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 59) = bor (a (.wire 83 27)) (a (.virt 18857)) := by
  have c21146 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21147 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21148 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21149 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21150 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21151 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_314_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_14
  simp only [← c21149, ← c21150, k3, ← c21151] at e_314_14
  have e_319_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_6
  simp only [← c21146, ← c21147, ← c21148] at e_319_6
  have hr := e_314_14
  simp only [e_319_6] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 59) = a (.virt 201) := by
  have c21152 := (publicBatchWrapper86_copies661 a h).1
  exact c21152

theorem publicBatchWrapper86_f2840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16005)) (a (.wire 165 15)) (a (.virt 18859)) (a (.virt 18860)) := by
  have c21153 := (publicBatchWrapper86_copies661 a h).2.1
  have c21154 := (publicBatchWrapper86_copies661 a h).2.2.1
  have c21155 := (publicBatchWrapper86_copies661 a h).2.2.2.1
  have c21156 := (publicBatchWrapper86_copies661 a h).2.2.2.2.1
  have c21157 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.1
  have c21158 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.1
  have c21159 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.1
  have c21160 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.1
  have c21161 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.1
  have c21162 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21163 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21164 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21165 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21166 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21167 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21168 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21169 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_321_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_11
  simp only [← c21159, ← c21160, ← c21161] at e_321_11
  have e_321_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_12
  simp only [← c21162, ← c21163, ← c21164] at e_321_12
  have e_322_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_2
  simp only [← c21153, k3, ← c21154, k3, ← c21155] at e_322_2
  have e_322_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_3
  simp only [← c21156, ← c21157, k3, ← c21158] at e_322_3
  have e_322_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_4
  simp only [← c21165, ← c21166, k3, ← c21167] at e_322_4
  refine ⟨?_, ?_⟩
  · have hc := e_321_11
    simp only [e_322_3] at hc
    linear_combination c21168.trans k2 - hc
  · have hc := e_322_4
    simp only [e_322_2, e_321_12, e_322_3] at hc
    linear_combination c21169.trans k2 - hc

theorem publicBatchWrapper86_f2841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16006)) (a (.wire 165 23)) (a (.virt 18861)) (a (.virt 18862)) := by
  have c21170 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21171 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21172 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21173 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21174 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21175 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21176 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21177 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21178 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21179 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21180 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21181 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21182 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21183 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21184 := (publicBatchWrapper86_copies662 a h).1
  have c21185 := (publicBatchWrapper86_copies662 a h).2.1
  have c21186 := (publicBatchWrapper86_copies662 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_321_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_13
  simp only [← c21176, ← c21177, ← c21178] at e_321_13
  have e_321_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_14
  simp only [← c21179, ← c21180, ← c21181] at e_321_14
  have e_322_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_5
  simp only [← c21170, k3, ← c21171, k3, ← c21172] at e_322_5
  have e_322_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_6
  simp only [← c21173, ← c21174, k3, ← c21175] at e_322_6
  have e_322_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_7
  simp only [← c21182, ← c21183, k3, ← c21184] at e_322_7
  refine ⟨?_, ?_⟩
  · have hc := e_321_13
    simp only [e_322_6] at hc
    linear_combination c21185.trans k2 - hc
  · have hc := e_322_7
    simp only [e_322_5, e_321_14, e_322_6] at hc
    linear_combination c21186.trans k2 - hc

theorem publicBatchWrapper86_f2842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16007)) (a (.wire 165 31)) (a (.virt 18863)) (a (.virt 18864)) := by
  have c21187 := (publicBatchWrapper86_copies662 a h).2.2.2.1
  have c21188 := (publicBatchWrapper86_copies662 a h).2.2.2.2.1
  have c21189 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.1
  have c21190 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.1
  have c21191 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.1
  have c21192 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.1
  have c21193 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.1
  have c21194 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21195 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21196 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21197 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21198 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21199 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21200 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21201 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21202 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21203 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_321_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_15
  simp only [← c21193, ← c21194, ← c21195] at e_321_15
  have e_321_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_16
  simp only [← c21196, ← c21197, ← c21198] at e_321_16
  have e_322_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_8
  simp only [← c21187, k3, ← c21188, k3, ← c21189] at e_322_8
  have e_322_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_9
  simp only [← c21190, ← c21191, k3, ← c21192] at e_322_9
  have e_322_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_10
  simp only [← c21199, ← c21200, k3, ← c21201] at e_322_10
  refine ⟨?_, ?_⟩
  · have hc := e_321_15
    simp only [e_322_9] at hc
    linear_combination c21202.trans k2 - hc
  · have hc := e_322_10
    simp only [e_322_8, e_321_16, e_322_9] at hc
    linear_combination c21203.trans k2 - hc

theorem publicBatchWrapper86_f2843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16008)) (a (.wire 165 39)) (a (.virt 18865)) (a (.virt 18866)) := by
  have c21204 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21205 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21206 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21207 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21208 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21209 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21210 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21211 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21212 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21213 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21214 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21215 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21216 := (publicBatchWrapper86_copies663 a h).1
  have c21217 := (publicBatchWrapper86_copies663 a h).2.1
  have c21218 := (publicBatchWrapper86_copies663 a h).2.2.1
  have c21219 := (publicBatchWrapper86_copies663 a h).2.2.2.1
  have c21220 := (publicBatchWrapper86_copies663 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_321_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_17
  simp only [← c21210, ← c21211, ← c21212] at e_321_17
  have e_321_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_18
  simp only [← c21213, ← c21214, ← c21215] at e_321_18
  have e_322_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_11
  simp only [← c21204, k3, ← c21205, k3, ← c21206] at e_322_11
  have e_322_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_12
  simp only [← c21207, ← c21208, k3, ← c21209] at e_322_12
  have e_322_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_13
  simp only [← c21216, ← c21217, k3, ← c21218] at e_322_13
  refine ⟨?_, ?_⟩
  · have hc := e_321_17
    simp only [e_322_12] at hc
    linear_combination c21219.trans k2 - hc
  · have hc := e_322_13
    simp only [e_322_11, e_321_18, e_322_12] at hc
    linear_combination c21220.trans k2 - hc

theorem publicBatchWrapper86_f2844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 79) = band (a (.virt 18859)) (a (.virt 18861)) := by
  have c21221 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.1
  have c21222 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.1
  have c21223 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.1
  have e_321_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_19
  simp only [← c21221, ← c21222, ← c21223] at e_321_19
  have hr := e_321_19
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 3) = band (a (.virt 18863)) (a (.virt 18865)) := by
  have c21224 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.1
  have c21225 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.1
  have c21226 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_323_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_0
  simp only [← c21224, ← c21225, ← c21226] at e_323_0
  have hr := e_323_0
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 7) = band (a (.wire 321 79)) (a (.wire 323 3)) := by
  have c21227 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21228 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21229 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_1
  simp only [← c21227, ← c21228, ← c21229] at e_323_1
  have hr := e_323_1
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 63) = bor (a (.wire 83 27)) (a (.wire 323 7)) := by
  have c21230 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21231 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21232 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21233 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21234 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21235 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_314_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_15
  simp only [← c21233, ← c21234, k3, ← c21235] at e_314_15
  have e_319_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_7
  simp only [← c21230, ← c21231, ← c21232] at e_319_7
  have hr := e_314_15
  simp only [e_319_7] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 63) = a (.virt 201) := by
  have c21236 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21236

theorem publicBatchWrapper86_f2849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16203)) (a (.wire 165 55)) (a (.virt 18867)) (a (.virt 18868)) := by
  have c21237 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21238 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21239 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21240 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21241 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21242 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21243 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21244 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21245 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21246 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21247 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21248 := (publicBatchWrapper86_copies664 a h).1
  have c21249 := (publicBatchWrapper86_copies664 a h).2.1
  have c21250 := (publicBatchWrapper86_copies664 a h).2.2.1
  have c21251 := (publicBatchWrapper86_copies664 a h).2.2.2.1
  have c21252 := (publicBatchWrapper86_copies664 a h).2.2.2.2.1
  have c21253 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_322_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_14
  simp only [← c21237, k3, ← c21238, k3, ← c21239] at e_322_14
  have e_322_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_15
  simp only [← c21240, ← c21241, k3, ← c21242] at e_322_15
  have e_322_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_16
  simp only [← c21249, ← c21250, k3, ← c21251] at e_322_16
  have e_323_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_2
  simp only [← c21243, ← c21244, ← c21245] at e_323_2
  have e_323_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_3
  simp only [← c21246, ← c21247, ← c21248] at e_323_3
  refine ⟨?_, ?_⟩
  · have hc := e_323_2
    simp only [e_322_15] at hc
    linear_combination c21252.trans k2 - hc
  · have hc := e_322_16
    simp only [e_322_14, e_323_3, e_322_15] at hc
    linear_combination c21253.trans k2 - hc

theorem publicBatchWrapper86_f2850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 67) = bor (a (.wire 83 71)) (a (.virt 18867)) := by
  have c21254 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.1
  have c21255 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.1
  have c21256 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.1
  have c21257 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.1
  have c21258 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21259 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_314_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_16
  simp only [← c21257, ← c21258, k3, ← c21259] at e_314_16
  have e_319_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_8
  simp only [← c21254, ← c21255, ← c21256] at e_319_8
  have hr := e_314_16
  simp only [e_319_8] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 67) = a (.virt 201) := by
  have c21260 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21260

theorem publicBatchWrapper86_f2852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16204)) (a (.wire 165 63)) (a (.virt 18869)) (a (.virt 18870)) := by
  have c21261 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21262 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21263 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21264 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21265 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21266 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21267 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21268 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21269 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21270 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21271 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21272 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21273 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21274 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21275 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21276 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21277 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_322_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_17
  simp only [← c21261, k3, ← c21262, k3, ← c21263] at e_322_17
  have e_322_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_18
  simp only [← c21264, ← c21265, k3, ← c21266] at e_322_18
  have e_322_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_19
  simp only [← c21273, ← c21274, k3, ← c21275] at e_322_19
  have e_323_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_4
  simp only [← c21267, ← c21268, ← c21269] at e_323_4
  have e_323_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_5
  simp only [← c21270, ← c21271, ← c21272] at e_323_5
  refine ⟨?_, ?_⟩
  · have hc := e_323_4
    simp only [e_322_18] at hc
    linear_combination c21276.trans k2 - hc
  · have hc := e_322_19
    simp only [e_322_17, e_323_5, e_322_18] at hc
    linear_combination c21277.trans k2 - hc

theorem publicBatchWrapper86_f2853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 71) = bor (a (.wire 83 71)) (a (.virt 18869)) := by
  have c21278 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21279 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21280 := (publicBatchWrapper86_copies665 a h).1
  have c21281 := (publicBatchWrapper86_copies665 a h).2.1
  have c21282 := (publicBatchWrapper86_copies665 a h).2.2.1
  have c21283 := (publicBatchWrapper86_copies665 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_314_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_17
  simp only [← c21281, ← c21282, k3, ← c21283] at e_314_17
  have e_319_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_9
  simp only [← c21278, ← c21279, ← c21280] at e_319_9
  have hr := e_314_17
  simp only [e_319_9] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 71) = a (.virt 201) := by
  have c21284 := (publicBatchWrapper86_copies665 a h).2.2.2.2.1
  exact c21284

theorem publicBatchWrapper86_f2855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16205)) (a (.wire 165 15)) (a (.virt 18871)) (a (.virt 18872)) := by
  have c21285 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.1
  have c21286 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.1
  have c21287 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.1
  have c21288 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.1
  have c21289 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.1
  have c21290 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21291 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21292 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21293 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21294 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21295 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21296 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21297 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21298 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21299 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21300 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21301 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_323_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_6
  simp only [← c21291, ← c21292, ← c21293] at e_323_6
  have e_323_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_7
  simp only [← c21294, ← c21295, ← c21296] at e_323_7
  have e_324_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_0
  simp only [← c21285, k3, ← c21286, k3, ← c21287] at e_324_0
  have e_324_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_1
  simp only [← c21288, ← c21289, k3, ← c21290] at e_324_1
  have e_324_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_2
  simp only [← c21297, ← c21298, k3, ← c21299] at e_324_2
  refine ⟨?_, ?_⟩
  · have hc := e_323_6
    simp only [e_324_1] at hc
    linear_combination c21300.trans k2 - hc
  · have hc := e_324_2
    simp only [e_324_0, e_323_7, e_324_1] at hc
    linear_combination c21301.trans k2 - hc

theorem publicBatchWrapper86_f2856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16206)) (a (.wire 165 23)) (a (.virt 18873)) (a (.virt 18874)) := by
  have c21302 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21303 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21304 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21305 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21306 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21307 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21308 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21309 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21310 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21311 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21312 := (publicBatchWrapper86_copies666 a h).1
  have c21313 := (publicBatchWrapper86_copies666 a h).2.1
  have c21314 := (publicBatchWrapper86_copies666 a h).2.2.1
  have c21315 := (publicBatchWrapper86_copies666 a h).2.2.2.1
  have c21316 := (publicBatchWrapper86_copies666 a h).2.2.2.2.1
  have c21317 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.1
  have c21318 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_323_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_8
  simp only [← c21308, ← c21309, ← c21310] at e_323_8
  have e_323_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_9
  simp only [← c21311, ← c21312, ← c21313] at e_323_9
  have e_324_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_3
  simp only [← c21302, k3, ← c21303, k3, ← c21304] at e_324_3
  have e_324_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_4
  simp only [← c21305, ← c21306, k3, ← c21307] at e_324_4
  have e_324_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_5
  simp only [← c21314, ← c21315, k3, ← c21316] at e_324_5
  refine ⟨?_, ?_⟩
  · have hc := e_323_8
    simp only [e_324_4] at hc
    linear_combination c21317.trans k2 - hc
  · have hc := e_324_5
    simp only [e_324_3, e_323_9, e_324_4] at hc
    linear_combination c21318.trans k2 - hc

theorem publicBatchWrapper86_f2857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16207)) (a (.wire 165 31)) (a (.virt 18875)) (a (.virt 18876)) := by
  have c21319 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.1
  have c21320 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.1
  have c21321 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.1
  have c21322 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21323 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21324 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21325 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21326 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21327 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21328 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21329 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21330 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21331 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21332 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21333 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21334 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21335 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_323_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_10
  simp only [← c21325, ← c21326, ← c21327] at e_323_10
  have e_323_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_11
  simp only [← c21328, ← c21329, ← c21330] at e_323_11
  have e_324_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_6
  simp only [← c21319, k3, ← c21320, k3, ← c21321] at e_324_6
  have e_324_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_7
  simp only [← c21322, ← c21323, k3, ← c21324] at e_324_7
  have e_324_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_8
  simp only [← c21331, ← c21332, k3, ← c21333] at e_324_8
  refine ⟨?_, ?_⟩
  · have hc := e_323_10
    simp only [e_324_7] at hc
    linear_combination c21334.trans k2 - hc
  · have hc := e_324_8
    simp only [e_324_6, e_323_11, e_324_7] at hc
    linear_combination c21335.trans k2 - hc

theorem publicBatchWrapper86_f2858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16208)) (a (.wire 165 39)) (a (.virt 18877)) (a (.virt 18878)) := by
  have c21336 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21337 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21338 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21339 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21340 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21341 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21342 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21343 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21344 := (publicBatchWrapper86_copies667 a h).1
  have c21345 := (publicBatchWrapper86_copies667 a h).2.1
  have c21346 := (publicBatchWrapper86_copies667 a h).2.2.1
  have c21347 := (publicBatchWrapper86_copies667 a h).2.2.2.1
  have c21348 := (publicBatchWrapper86_copies667 a h).2.2.2.2.1
  have c21349 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.1
  have c21350 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.1
  have c21351 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.1
  have c21352 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_323_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_12
  simp only [← c21342, ← c21343, ← c21344] at e_323_12
  have e_323_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_13
  simp only [← c21345, ← c21346, ← c21347] at e_323_13
  have e_324_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_9
  simp only [← c21336, k3, ← c21337, k3, ← c21338] at e_324_9
  have e_324_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_10
  simp only [← c21339, ← c21340, k3, ← c21341] at e_324_10
  have e_324_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_11
  simp only [← c21348, ← c21349, k3, ← c21350] at e_324_11
  refine ⟨?_, ?_⟩
  · have hc := e_323_12
    simp only [e_324_10] at hc
    linear_combination c21351.trans k2 - hc
  · have hc := e_324_11
    simp only [e_324_9, e_323_13, e_324_10] at hc
    linear_combination c21352.trans k2 - hc

theorem publicBatchWrapper86_f2859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 59) = band (a (.virt 18871)) (a (.virt 18873)) := by
  have c21353 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.1
  have c21354 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21355 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_14
  simp only [← c21353, ← c21354, ← c21355] at e_323_14
  have hr := e_323_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 63) = band (a (.virt 18875)) (a (.virt 18877)) := by
  have c21356 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21357 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21358 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_15
  simp only [← c21356, ← c21357, ← c21358] at e_323_15
  have hr := e_323_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 67) = band (a (.wire 323 59)) (a (.wire 323 63)) := by
  have c21359 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21360 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21361 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_16
  simp only [← c21359, ← c21360, ← c21361] at e_323_16
  have hr := e_323_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 75) = bor (a (.wire 83 71)) (a (.wire 323 67)) := by
  have c21362 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21363 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21364 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21365 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21366 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21367 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_314_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_18
  simp only [← c21365, ← c21366, k3, ← c21367] at e_314_18
  have e_319_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_10
  simp only [← c21362, ← c21363, ← c21364] at e_319_10
  have hr := e_314_18
  simp only [e_319_10] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 75) = a (.virt 201) := by
  have c21368 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21368

theorem publicBatchWrapper86_f2864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16403)) (a (.wire 165 55)) (a (.virt 18879)) (a (.virt 18880)) := by
  have c21369 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21370 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21371 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21372 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21373 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21374 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21375 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21376 := (publicBatchWrapper86_copies668 a h).1
  have c21377 := (publicBatchWrapper86_copies668 a h).2.1
  have c21378 := (publicBatchWrapper86_copies668 a h).2.2.1
  have c21379 := (publicBatchWrapper86_copies668 a h).2.2.2.1
  have c21380 := (publicBatchWrapper86_copies668 a h).2.2.2.2.1
  have c21381 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.1
  have c21382 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.1
  have c21383 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.1
  have c21384 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.1
  have c21385 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_323_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_17
  simp only [← c21375, ← c21376, ← c21377] at e_323_17
  have e_323_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_18
  simp only [← c21378, ← c21379, ← c21380] at e_323_18
  have e_324_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_12
  simp only [← c21369, k3, ← c21370, k3, ← c21371] at e_324_12
  have e_324_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_13
  simp only [← c21372, ← c21373, k3, ← c21374] at e_324_13
  have e_324_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_14
  simp only [← c21381, ← c21382, k3, ← c21383] at e_324_14
  refine ⟨?_, ?_⟩
  · have hc := e_323_17
    simp only [e_324_13] at hc
    linear_combination c21384.trans k2 - hc
  · have hc := e_324_14
    simp only [e_324_12, e_323_18, e_324_13] at hc
    linear_combination c21385.trans k2 - hc

theorem publicBatchWrapper86_f2865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 79) = bor (a (.wire 85 35)) (a (.virt 18879)) := by
  have c21386 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21387 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21388 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21389 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21390 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21391 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_314_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_19
  simp only [← c21389, ← c21390, k3, ← c21391] at e_314_19
  have e_319_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_11
  simp only [← c21386, ← c21387, ← c21388] at e_319_11
  have hr := e_314_19
  simp only [e_319_11] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 79) = a (.virt 201) := by
  have c21392 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21392

theorem publicBatchWrapper86_f2867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16404)) (a (.wire 165 63)) (a (.virt 18881)) (a (.virt 18882)) := by
  have c21393 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21394 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21395 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21396 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21397 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21398 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21399 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21400 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21401 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21402 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21403 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21404 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21405 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21406 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21407 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21408 := (publicBatchWrapper86_copies669 a h).1
  have c21409 := (publicBatchWrapper86_copies669 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_323_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_19
  simp only [← c21399, ← c21400, ← c21401] at e_323_19
  have e_324_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_15
  simp only [← c21393, k3, ← c21394, k3, ← c21395] at e_324_15
  have e_324_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_16
  simp only [← c21396, ← c21397, k3, ← c21398] at e_324_16
  have e_324_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_17
  simp only [← c21405, ← c21406, k3, ← c21407] at e_324_17
  have e_325_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_0
  simp only [← c21402, ← c21403, ← c21404] at e_325_0
  refine ⟨?_, ?_⟩
  · have hc := e_323_19
    simp only [e_324_16] at hc
    linear_combination c21408.trans k2 - hc
  · have hc := e_324_17
    simp only [e_324_15, e_325_0, e_324_16] at hc
    linear_combination c21409.trans k2 - hc

theorem publicBatchWrapper86_f2868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 3) = bor (a (.wire 85 35)) (a (.virt 18881)) := by
  have c21410 := (publicBatchWrapper86_copies669 a h).2.2.1
  have c21411 := (publicBatchWrapper86_copies669 a h).2.2.2.1
  have c21412 := (publicBatchWrapper86_copies669 a h).2.2.2.2.1
  have c21413 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.1
  have c21414 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.1
  have c21415 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_319_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_12
  simp only [← c21410, ← c21411, ← c21412] at e_319_12
  have e_326_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_0
  simp only [← c21413, ← c21414, k3, ← c21415] at e_326_0
  have hr := e_326_0
  simp only [e_319_12] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 3) = a (.virt 201) := by
  have c21416 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.1
  exact c21416

theorem publicBatchWrapper86_f2870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16405)) (a (.wire 165 15)) (a (.virt 18883)) (a (.virt 18884)) := by
  have c21417 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.1
  have c21418 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21419 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21420 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21421 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21422 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21423 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21424 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21425 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21426 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21427 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21428 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21429 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21430 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21431 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21432 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21433 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_324_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_18
  simp only [← c21417, k3, ← c21418, k3, ← c21419] at e_324_18
  have e_324_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_19
  simp only [← c21420, ← c21421, k3, ← c21422] at e_324_19
  have e_325_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_1
  simp only [← c21423, ← c21424, ← c21425] at e_325_1
  have e_325_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_2
  simp only [← c21426, ← c21427, ← c21428] at e_325_2
  have e_327_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_0
  simp only [← c21429, ← c21430, k3, ← c21431] at e_327_0
  refine ⟨?_, ?_⟩
  · have hc := e_325_1
    simp only [e_324_19] at hc
    linear_combination c21432.trans k2 - hc
  · have hc := e_327_0
    simp only [e_324_18, e_325_2, e_324_19] at hc
    linear_combination c21433.trans k2 - hc

theorem publicBatchWrapper86_f2871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16406)) (a (.wire 165 23)) (a (.virt 18885)) (a (.virt 18886)) := by
  have c21434 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21435 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21436 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21437 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21438 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21439 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21440 := (publicBatchWrapper86_copies670 a h).1
  have c21441 := (publicBatchWrapper86_copies670 a h).2.1
  have c21442 := (publicBatchWrapper86_copies670 a h).2.2.1
  have c21443 := (publicBatchWrapper86_copies670 a h).2.2.2.1
  have c21444 := (publicBatchWrapper86_copies670 a h).2.2.2.2.1
  have c21445 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.1
  have c21446 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.1
  have c21447 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.1
  have c21448 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.1
  have c21449 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.1
  have c21450 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_325_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_3
  simp only [← c21440, ← c21441, ← c21442] at e_325_3
  have e_325_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_4
  simp only [← c21443, ← c21444, ← c21445] at e_325_4
  have e_327_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_1
  simp only [← c21434, k3, ← c21435, k3, ← c21436] at e_327_1
  have e_327_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_2
  simp only [← c21437, ← c21438, k3, ← c21439] at e_327_2
  have e_327_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_3
  simp only [← c21446, ← c21447, k3, ← c21448] at e_327_3
  refine ⟨?_, ?_⟩
  · have hc := e_325_3
    simp only [e_327_2] at hc
    linear_combination c21449.trans k2 - hc
  · have hc := e_327_3
    simp only [e_327_1, e_325_4, e_327_2] at hc
    linear_combination c21450.trans k2 - hc

theorem publicBatchWrapper86_f2872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16407)) (a (.wire 165 31)) (a (.virt 18887)) (a (.virt 18888)) := by
  have c21451 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21452 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21453 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21454 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21455 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21456 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21457 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21458 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21459 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21460 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21461 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21462 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21463 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21464 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21465 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21466 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21467 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_325_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_5
  simp only [← c21457, ← c21458, ← c21459] at e_325_5
  have e_325_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_6
  simp only [← c21460, ← c21461, ← c21462] at e_325_6
  have e_327_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_4
  simp only [← c21451, k3, ← c21452, k3, ← c21453] at e_327_4
  have e_327_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_5
  simp only [← c21454, ← c21455, k3, ← c21456] at e_327_5
  have e_327_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_6
  simp only [← c21463, ← c21464, k3, ← c21465] at e_327_6
  refine ⟨?_, ?_⟩
  · have hc := e_325_5
    simp only [e_327_5] at hc
    linear_combination c21466.trans k2 - hc
  · have hc := e_327_6
    simp only [e_327_4, e_325_6, e_327_5] at hc
    linear_combination c21467.trans k2 - hc

theorem publicBatchWrapper86_f2873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16408)) (a (.wire 165 39)) (a (.virt 18889)) (a (.virt 18890)) := by
  have c21468 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21469 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21470 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21471 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21472 := (publicBatchWrapper86_copies671 a h).1
  have c21473 := (publicBatchWrapper86_copies671 a h).2.1
  have c21474 := (publicBatchWrapper86_copies671 a h).2.2.1
  have c21475 := (publicBatchWrapper86_copies671 a h).2.2.2.1
  have c21476 := (publicBatchWrapper86_copies671 a h).2.2.2.2.1
  have c21477 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.1
  have c21478 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.1
  have c21479 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.1
  have c21480 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.1
  have c21481 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.1
  have c21482 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21483 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21484 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_325_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_7
  simp only [← c21474, ← c21475, ← c21476] at e_325_7
  have e_325_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_8
  simp only [← c21477, ← c21478, ← c21479] at e_325_8
  have e_327_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_7
  simp only [← c21468, k3, ← c21469, k3, ← c21470] at e_327_7
  have e_327_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_8
  simp only [← c21471, ← c21472, k3, ← c21473] at e_327_8
  have e_327_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_9
  simp only [← c21480, ← c21481, k3, ← c21482] at e_327_9
  refine ⟨?_, ?_⟩
  · have hc := e_325_7
    simp only [e_327_8] at hc
    linear_combination c21483.trans k2 - hc
  · have hc := e_327_9
    simp only [e_327_7, e_325_8, e_327_8] at hc
    linear_combination c21484.trans k2 - hc

theorem publicBatchWrapper86_f2874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 39) = band (a (.virt 18883)) (a (.virt 18885)) := by
  have c21485 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21486 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21487 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_9
  simp only [← c21485, ← c21486, ← c21487] at e_325_9
  have hr := e_325_9
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 43) = band (a (.virt 18887)) (a (.virt 18889)) := by
  have c21488 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21489 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21490 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_10
  simp only [← c21488, ← c21489, ← c21490] at e_325_10
  have hr := e_325_10
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 47) = band (a (.wire 325 39)) (a (.wire 325 43)) := by
  have c21491 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21492 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21493 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_11
  simp only [← c21491, ← c21492, ← c21493] at e_325_11
  have hr := e_325_11
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 7) = bor (a (.wire 85 35)) (a (.wire 325 47)) := by
  have c21494 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21495 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21496 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21497 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21498 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21499 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_319_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_13
  simp only [← c21494, ← c21495, ← c21496] at e_319_13
  have e_326_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_1
  simp only [← c21497, ← c21498, k3, ← c21499] at e_326_1
  have hr := e_326_1
  simp only [e_319_13] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 7) = a (.virt 201) := by
  have c21500 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21500

theorem publicBatchWrapper86_f2879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16603)) (a (.wire 165 55)) (a (.virt 18891)) (a (.virt 18892)) := by
  have c21501 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21502 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21503 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21504 := (publicBatchWrapper86_copies672 a h).1
  have c21505 := (publicBatchWrapper86_copies672 a h).2.1
  have c21506 := (publicBatchWrapper86_copies672 a h).2.2.1
  have c21507 := (publicBatchWrapper86_copies672 a h).2.2.2.1
  have c21508 := (publicBatchWrapper86_copies672 a h).2.2.2.2.1
  have c21509 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.1
  have c21510 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.1
  have c21511 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.1
  have c21512 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.1
  have c21513 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.1
  have c21514 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21515 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21516 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21517 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_325_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_12
  simp only [← c21507, ← c21508, ← c21509] at e_325_12
  have e_325_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_13
  simp only [← c21510, ← c21511, ← c21512] at e_325_13
  have e_327_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_10
  simp only [← c21501, k3, ← c21502, k3, ← c21503] at e_327_10
  have e_327_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_11
  simp only [← c21504, ← c21505, k3, ← c21506] at e_327_11
  have e_327_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_12
  simp only [← c21513, ← c21514, k3, ← c21515] at e_327_12
  refine ⟨?_, ?_⟩
  · have hc := e_325_12
    simp only [e_327_11] at hc
    linear_combination c21516.trans k2 - hc
  · have hc := e_327_12
    simp only [e_327_10, e_325_13, e_327_11] at hc
    linear_combination c21517.trans k2 - hc

theorem publicBatchWrapper86_f2880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 11) = bor (a (.wire 85 79)) (a (.virt 18891)) := by
  have c21518 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21519 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21520 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21521 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21522 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21523 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_319_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_14
  simp only [← c21518, ← c21519, ← c21520] at e_319_14
  have e_326_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_2
  simp only [← c21521, ← c21522, k3, ← c21523] at e_326_2
  have hr := e_326_2
  simp only [e_319_14] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 11) = a (.virt 201) := by
  have c21524 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21524

theorem publicBatchWrapper86_f2882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16604)) (a (.wire 165 63)) (a (.virt 18893)) (a (.virt 18894)) := by
  have c21525 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21526 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21527 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21528 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21529 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21530 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21531 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21532 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21533 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21534 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21535 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21536 := (publicBatchWrapper86_copies673 a h).1
  have c21537 := (publicBatchWrapper86_copies673 a h).2.1
  have c21538 := (publicBatchWrapper86_copies673 a h).2.2.1
  have c21539 := (publicBatchWrapper86_copies673 a h).2.2.2.1
  have c21540 := (publicBatchWrapper86_copies673 a h).2.2.2.2.1
  have c21541 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_325_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_14
  simp only [← c21531, ← c21532, ← c21533] at e_325_14
  have e_325_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_15
  simp only [← c21534, ← c21535, ← c21536] at e_325_15
  have e_327_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_13
  simp only [← c21525, k3, ← c21526, k3, ← c21527] at e_327_13
  have e_327_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_14
  simp only [← c21528, ← c21529, k3, ← c21530] at e_327_14
  have e_327_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_15
  simp only [← c21537, ← c21538, k3, ← c21539] at e_327_15
  refine ⟨?_, ?_⟩
  · have hc := e_325_14
    simp only [e_327_14] at hc
    linear_combination c21540.trans k2 - hc
  · have hc := e_327_15
    simp only [e_327_13, e_325_15, e_327_14] at hc
    linear_combination c21541.trans k2 - hc

theorem publicBatchWrapper86_f2883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 15) = bor (a (.wire 85 79)) (a (.virt 18893)) := by
  have c21542 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.1
  have c21543 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.1
  have c21544 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.1
  have c21545 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.1
  have c21546 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21547 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_319_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_15
  simp only [← c21542, ← c21543, ← c21544] at e_319_15
  have e_326_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_3
  simp only [← c21545, ← c21546, k3, ← c21547] at e_326_3
  have hr := e_326_3
  simp only [e_319_15] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 15) = a (.virt 201) := by
  have c21548 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21548

theorem publicBatchWrapper86_f2885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16605)) (a (.wire 165 15)) (a (.virt 18895)) (a (.virt 18896)) := by
  have c21549 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21550 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21551 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21552 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21553 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21554 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21555 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21556 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21557 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21558 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21559 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21560 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21561 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21562 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21563 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21564 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21565 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_325_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_16
  simp only [← c21555, ← c21556, ← c21557] at e_325_16
  have e_325_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_17
  simp only [← c21558, ← c21559, ← c21560] at e_325_17
  have e_327_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_16
  simp only [← c21549, k3, ← c21550, k3, ← c21551] at e_327_16
  have e_327_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_17
  simp only [← c21552, ← c21553, k3, ← c21554] at e_327_17
  have e_327_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_18
  simp only [← c21561, ← c21562, k3, ← c21563] at e_327_18
  refine ⟨?_, ?_⟩
  · have hc := e_325_16
    simp only [e_327_17] at hc
    linear_combination c21564.trans k2 - hc
  · have hc := e_327_18
    simp only [e_327_16, e_325_17, e_327_17] at hc
    linear_combination c21565.trans k2 - hc

theorem publicBatchWrapper86_f2886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16606)) (a (.wire 165 23)) (a (.virt 18897)) (a (.virt 18898)) := by
  have c21566 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21567 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21568 := (publicBatchWrapper86_copies674 a h).1
  have c21569 := (publicBatchWrapper86_copies674 a h).2.1
  have c21570 := (publicBatchWrapper86_copies674 a h).2.2.1
  have c21571 := (publicBatchWrapper86_copies674 a h).2.2.2.1
  have c21572 := (publicBatchWrapper86_copies674 a h).2.2.2.2.1
  have c21573 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.1
  have c21574 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.1
  have c21575 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.1
  have c21576 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.1
  have c21577 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.1
  have c21578 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21579 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21580 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21581 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21582 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_325_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_18
  simp only [← c21572, ← c21573, ← c21574] at e_325_18
  have e_325_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_19
  simp only [← c21575, ← c21576, ← c21577] at e_325_19
  have e_327_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_19
  simp only [← c21566, k3, ← c21567, k3, ← c21568] at e_327_19
  have e_328_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_0
  simp only [← c21569, ← c21570, k3, ← c21571] at e_328_0
  have e_328_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_1
  simp only [← c21578, ← c21579, k3, ← c21580] at e_328_1
  refine ⟨?_, ?_⟩
  · have hc := e_325_18
    simp only [e_328_0] at hc
    linear_combination c21581.trans k2 - hc
  · have hc := e_328_1
    simp only [e_327_19, e_325_19, e_328_0] at hc
    linear_combination c21582.trans k2 - hc

theorem publicBatchWrapper86_f2887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16607)) (a (.wire 165 31)) (a (.virt 18899)) (a (.virt 18900)) := by
  have c21583 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21584 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21585 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21586 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21587 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21588 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21589 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21590 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21591 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21592 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21593 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21594 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21595 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21596 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21597 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21598 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21599 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_328_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_2
  simp only [← c21583, k3, ← c21584, k3, ← c21585] at e_328_2
  have e_328_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_3
  simp only [← c21586, ← c21587, k3, ← c21588] at e_328_3
  have e_328_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_4
  simp only [← c21595, ← c21596, k3, ← c21597] at e_328_4
  have e_329_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_0
  simp only [← c21589, ← c21590, ← c21591] at e_329_0
  have e_329_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_1
  simp only [← c21592, ← c21593, ← c21594] at e_329_1
  refine ⟨?_, ?_⟩
  · have hc := e_329_0
    simp only [e_328_3] at hc
    linear_combination c21598.trans k2 - hc
  · have hc := e_328_4
    simp only [e_328_2, e_329_1, e_328_3] at hc
    linear_combination c21599.trans k2 - hc

theorem publicBatchWrapper86_f2888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16608)) (a (.wire 165 39)) (a (.virt 18901)) (a (.virt 18902)) := by
  have c21600 := (publicBatchWrapper86_copies675 a h).1
  have c21601 := (publicBatchWrapper86_copies675 a h).2.1
  have c21602 := (publicBatchWrapper86_copies675 a h).2.2.1
  have c21603 := (publicBatchWrapper86_copies675 a h).2.2.2.1
  have c21604 := (publicBatchWrapper86_copies675 a h).2.2.2.2.1
  have c21605 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.1
  have c21606 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.1
  have c21607 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.1
  have c21608 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.1
  have c21609 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.1
  have c21610 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21611 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21612 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21613 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21614 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21615 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21616 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_328_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_5
  simp only [← c21600, k3, ← c21601, k3, ← c21602] at e_328_5
  have e_328_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_6
  simp only [← c21603, ← c21604, k3, ← c21605] at e_328_6
  have e_328_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_7
  simp only [← c21612, ← c21613, k3, ← c21614] at e_328_7
  have e_329_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_2
  simp only [← c21606, ← c21607, ← c21608] at e_329_2
  have e_329_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_3
  simp only [← c21609, ← c21610, ← c21611] at e_329_3
  refine ⟨?_, ?_⟩
  · have hc := e_329_2
    simp only [e_328_6] at hc
    linear_combination c21615.trans k2 - hc
  · have hc := e_328_7
    simp only [e_328_5, e_329_3, e_328_6] at hc
    linear_combination c21616.trans k2 - hc

theorem publicBatchWrapper86_f2889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 19) = band (a (.virt 18895)) (a (.virt 18897)) := by
  have c21617 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21618 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21619 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_4
  simp only [← c21617, ← c21618, ← c21619] at e_329_4
  have hr := e_329_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 23) = band (a (.virt 18899)) (a (.virt 18901)) := by
  have c21620 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21621 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21622 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_5
  simp only [← c21620, ← c21621, ← c21622] at e_329_5
  have hr := e_329_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 27) = band (a (.wire 329 19)) (a (.wire 329 23)) := by
  have c21623 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21624 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21625 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_6
  simp only [← c21623, ← c21624, ← c21625] at e_329_6
  have hr := e_329_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 19) = bor (a (.wire 85 79)) (a (.wire 329 27)) := by
  have c21626 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21627 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21628 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21629 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21630 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21631 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_319_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_16
  simp only [← c21626, ← c21627, ← c21628] at e_319_16
  have e_326_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_4
  simp only [← c21629, ← c21630, k3, ← c21631] at e_326_4
  have hr := e_326_4
  simp only [e_319_16] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 19) = a (.virt 201) := by
  have c21632 := (publicBatchWrapper86_copies676 a h).1
  exact c21632

theorem publicBatchWrapper86_f2894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16803)) (a (.wire 165 55)) (a (.virt 18903)) (a (.virt 18904)) := by
  have c21633 := (publicBatchWrapper86_copies676 a h).2.1
  have c21634 := (publicBatchWrapper86_copies676 a h).2.2.1
  have c21635 := (publicBatchWrapper86_copies676 a h).2.2.2.1
  have c21636 := (publicBatchWrapper86_copies676 a h).2.2.2.2.1
  have c21637 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.1
  have c21638 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.1
  have c21639 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.1
  have c21640 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.1
  have c21641 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.1
  have c21642 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21643 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21644 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21645 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21646 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21647 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21648 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21649 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_328_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_8
  simp only [← c21633, k3, ← c21634, k3, ← c21635] at e_328_8
  have e_328_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_9
  simp only [← c21636, ← c21637, k3, ← c21638] at e_328_9
  have e_328_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_10
  simp only [← c21645, ← c21646, k3, ← c21647] at e_328_10
  have e_329_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_7
  simp only [← c21639, ← c21640, ← c21641] at e_329_7
  have e_329_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_8
  simp only [← c21642, ← c21643, ← c21644] at e_329_8
  refine ⟨?_, ?_⟩
  · have hc := e_329_7
    simp only [e_328_9] at hc
    linear_combination c21648.trans k2 - hc
  · have hc := e_328_10
    simp only [e_328_8, e_329_8, e_328_9] at hc
    linear_combination c21649.trans k2 - hc

theorem publicBatchWrapper86_f2895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 23) = bor (a (.wire 86 43)) (a (.virt 18903)) := by
  have c21650 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21651 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21652 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21653 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21654 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21655 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_319_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_17
  simp only [← c21650, ← c21651, ← c21652] at e_319_17
  have e_326_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_5
  simp only [← c21653, ← c21654, k3, ← c21655] at e_326_5
  have hr := e_326_5
  simp only [e_319_17] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 23) = a (.virt 201) := by
  have c21656 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21656

theorem publicBatchWrapper86_f2897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16804)) (a (.wire 165 63)) (a (.virt 18905)) (a (.virt 18906)) := by
  have c21657 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21658 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21659 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21660 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21661 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21662 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21663 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21664 := (publicBatchWrapper86_copies677 a h).1
  have c21665 := (publicBatchWrapper86_copies677 a h).2.1
  have c21666 := (publicBatchWrapper86_copies677 a h).2.2.1
  have c21667 := (publicBatchWrapper86_copies677 a h).2.2.2.1
  have c21668 := (publicBatchWrapper86_copies677 a h).2.2.2.2.1
  have c21669 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.1
  have c21670 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.1
  have c21671 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.1
  have c21672 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.1
  have c21673 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_328_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_11
  simp only [← c21657, k3, ← c21658, k3, ← c21659] at e_328_11
  have e_328_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_12
  simp only [← c21660, ← c21661, k3, ← c21662] at e_328_12
  have e_328_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_13
  simp only [← c21669, ← c21670, k3, ← c21671] at e_328_13
  have e_329_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_9
  simp only [← c21663, ← c21664, ← c21665] at e_329_9
  have e_329_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_10
  simp only [← c21666, ← c21667, ← c21668] at e_329_10
  refine ⟨?_, ?_⟩
  · have hc := e_329_9
    simp only [e_328_12] at hc
    linear_combination c21672.trans k2 - hc
  · have hc := e_328_13
    simp only [e_328_11, e_329_10, e_328_12] at hc
    linear_combination c21673.trans k2 - hc

theorem publicBatchWrapper86_f2898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 27) = bor (a (.wire 86 43)) (a (.virt 18905)) := by
  have c21674 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21675 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21676 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21677 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21678 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21679 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_319_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_18
  simp only [← c21674, ← c21675, ← c21676] at e_319_18
  have e_326_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_6
  simp only [← c21677, ← c21678, k3, ← c21679] at e_326_6
  have hr := e_326_6
  simp only [e_319_18] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 27) = a (.virt 201) := by
  have c21680 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21680

theorem publicBatchWrapper86_f2900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16805)) (a (.wire 165 15)) (a (.virt 18907)) (a (.virt 18908)) := by
  have c21681 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21682 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21683 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21684 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21685 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21686 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21687 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21688 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21689 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21690 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21691 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21692 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21693 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21694 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21695 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21696 := (publicBatchWrapper86_copies678 a h).1
  have c21697 := (publicBatchWrapper86_copies678 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_328_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_14
  simp only [← c21681, k3, ← c21682, k3, ← c21683] at e_328_14
  have e_328_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_15
  simp only [← c21684, ← c21685, k3, ← c21686] at e_328_15
  have e_328_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_16
  simp only [← c21693, ← c21694, k3, ← c21695] at e_328_16
  have e_329_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_11
  simp only [← c21687, ← c21688, ← c21689] at e_329_11
  have e_329_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_12
  simp only [← c21690, ← c21691, ← c21692] at e_329_12
  refine ⟨?_, ?_⟩
  · have hc := e_329_11
    simp only [e_328_15] at hc
    linear_combination c21696.trans k2 - hc
  · have hc := e_328_16
    simp only [e_328_14, e_329_12, e_328_15] at hc
    linear_combination c21697.trans k2 - hc

theorem publicBatchWrapper86_f2901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16806)) (a (.wire 165 23)) (a (.virt 18909)) (a (.virt 18910)) := by
  have c21698 := (publicBatchWrapper86_copies678 a h).2.2.1
  have c21699 := (publicBatchWrapper86_copies678 a h).2.2.2.1
  have c21700 := (publicBatchWrapper86_copies678 a h).2.2.2.2.1
  have c21701 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.1
  have c21702 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.1
  have c21703 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.1
  have c21704 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.1
  have c21705 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.1
  have c21706 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21707 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21708 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21709 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21710 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21711 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21712 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21713 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21714 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_328_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_17
  simp only [← c21698, k3, ← c21699, k3, ← c21700] at e_328_17
  have e_328_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_18
  simp only [← c21701, ← c21702, k3, ← c21703] at e_328_18
  have e_328_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_19
  simp only [← c21710, ← c21711, k3, ← c21712] at e_328_19
  have e_329_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_13
  simp only [← c21704, ← c21705, ← c21706] at e_329_13
  have e_329_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_14
  simp only [← c21707, ← c21708, ← c21709] at e_329_14
  refine ⟨?_, ?_⟩
  · have hc := e_329_13
    simp only [e_328_18] at hc
    linear_combination c21713.trans k2 - hc
  · have hc := e_328_19
    simp only [e_328_17, e_329_14, e_328_18] at hc
    linear_combination c21714.trans k2 - hc

theorem publicBatchWrapper86_f2902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16807)) (a (.wire 165 31)) (a (.virt 18911)) (a (.virt 18912)) := by
  have c21715 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21716 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21717 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21718 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21719 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21720 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21721 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21722 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21723 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21724 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21725 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21726 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21727 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21728 := (publicBatchWrapper86_copies679 a h).1
  have c21729 := (publicBatchWrapper86_copies679 a h).2.1
  have c21730 := (publicBatchWrapper86_copies679 a h).2.2.1
  have c21731 := (publicBatchWrapper86_copies679 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_329_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_15
  simp only [← c21721, ← c21722, ← c21723] at e_329_15
  have e_329_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_16
  simp only [← c21724, ← c21725, ← c21726] at e_329_16
  have e_330_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_0
  simp only [← c21715, k3, ← c21716, k3, ← c21717] at e_330_0
  have e_330_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_1
  simp only [← c21718, ← c21719, k3, ← c21720] at e_330_1
  have e_330_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_2
  simp only [← c21727, ← c21728, k3, ← c21729] at e_330_2
  refine ⟨?_, ?_⟩
  · have hc := e_329_15
    simp only [e_330_1] at hc
    linear_combination c21730.trans k2 - hc
  · have hc := e_330_2
    simp only [e_330_0, e_329_16, e_330_1] at hc
    linear_combination c21731.trans k2 - hc

theorem publicBatchWrapper86_f2903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 16808)) (a (.wire 165 39)) (a (.virt 18913)) (a (.virt 18914)) := by
  have c21732 := (publicBatchWrapper86_copies679 a h).2.2.2.2.1
  have c21733 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.1
  have c21734 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.1
  have c21735 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.1
  have c21736 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.1
  have c21737 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.1
  have c21738 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21739 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21740 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21741 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21742 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21743 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21744 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21745 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21746 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21747 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21748 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_329_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_17
  simp only [← c21738, ← c21739, ← c21740] at e_329_17
  have e_329_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_18
  simp only [← c21741, ← c21742, ← c21743] at e_329_18
  have e_330_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_3
  simp only [← c21732, k3, ← c21733, k3, ← c21734] at e_330_3
  have e_330_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_4
  simp only [← c21735, ← c21736, k3, ← c21737] at e_330_4
  have e_330_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_5
  simp only [← c21744, ← c21745, k3, ← c21746] at e_330_5
  refine ⟨?_, ?_⟩
  · have hc := e_329_17
    simp only [e_330_4] at hc
    linear_combination c21747.trans k2 - hc
  · have hc := e_330_5
    simp only [e_330_3, e_329_18, e_330_4] at hc
    linear_combination c21748.trans k2 - hc

theorem publicBatchWrapper86_f2904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 79) = band (a (.virt 18907)) (a (.virt 18909)) := by
  have c21749 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21750 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21751 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_19
  simp only [← c21749, ← c21750, ← c21751] at e_329_19
  have hr := e_329_19
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 3) = band (a (.virt 18911)) (a (.virt 18913)) := by
  have c21752 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21753 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21754 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_0
  simp only [← c21752, ← c21753, ← c21754] at e_331_0
  have hr := e_331_0
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 7) = band (a (.wire 329 79)) (a (.wire 331 3)) := by
  have c21755 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21756 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21757 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_1
  simp only [← c21755, ← c21756, ← c21757] at e_331_1
  have hr := e_331_1
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 31) = bor (a (.wire 86 43)) (a (.wire 331 7)) := by
  have c21758 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21759 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21760 := (publicBatchWrapper86_copies680 a h).1
  have c21761 := (publicBatchWrapper86_copies680 a h).2.1
  have c21762 := (publicBatchWrapper86_copies680 a h).2.2.1
  have c21763 := (publicBatchWrapper86_copies680 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_319_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_19
  simp only [← c21758, ← c21759, ← c21760] at e_319_19
  have e_326_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_7
  simp only [← c21761, ← c21762, k3, ← c21763] at e_326_7
  have hr := e_326_7
  simp only [e_319_19] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 31) = a (.virt 201) := by
  have c21764 := (publicBatchWrapper86_copies680 a h).2.2.2.2.1
  exact c21764

theorem publicBatchWrapper86_f2909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17003)) (a (.wire 165 55)) (a (.virt 18915)) (a (.virt 18916)) := by
  have c21765 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.1
  have c21766 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.1
  have c21767 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.1
  have c21768 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.1
  have c21769 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.1
  have c21770 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21771 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21772 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21773 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21774 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21775 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21776 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21777 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21778 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21779 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21780 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21781 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_330_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_6
  simp only [← c21765, k3, ← c21766, k3, ← c21767] at e_330_6
  have e_330_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_7
  simp only [← c21768, ← c21769, k3, ← c21770] at e_330_7
  have e_330_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_8
  simp only [← c21777, ← c21778, k3, ← c21779] at e_330_8
  have e_331_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_2
  simp only [← c21771, ← c21772, ← c21773] at e_331_2
  have e_331_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_3
  simp only [← c21774, ← c21775, ← c21776] at e_331_3
  refine ⟨?_, ?_⟩
  · have hc := e_331_2
    simp only [e_330_7] at hc
    linear_combination c21780.trans k2 - hc
  · have hc := e_330_8
    simp only [e_330_6, e_331_3, e_330_7] at hc
    linear_combination c21781.trans k2 - hc

theorem publicBatchWrapper86_f2910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 35) = bor (a (.wire 88 7)) (a (.virt 18915)) := by
  have c21782 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21783 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21784 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21785 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21786 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21787 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_326_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_8
  simp only [← c21785, ← c21786, k3, ← c21787] at e_326_8
  have e_332_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_0
  simp only [← c21782, ← c21783, ← c21784] at e_332_0
  have hr := e_326_8
  simp only [e_332_0] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 35) = a (.virt 201) := by
  have c21788 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21788

theorem publicBatchWrapper86_f2912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17004)) (a (.wire 165 63)) (a (.virt 18917)) (a (.virt 18918)) := by
  have c21789 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21790 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21791 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21792 := (publicBatchWrapper86_copies681 a h).1
  have c21793 := (publicBatchWrapper86_copies681 a h).2.1
  have c21794 := (publicBatchWrapper86_copies681 a h).2.2.1
  have c21795 := (publicBatchWrapper86_copies681 a h).2.2.2.1
  have c21796 := (publicBatchWrapper86_copies681 a h).2.2.2.2.1
  have c21797 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.1
  have c21798 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.1
  have c21799 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.1
  have c21800 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.1
  have c21801 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.1
  have c21802 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21803 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21804 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21805 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_330_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_9
  simp only [← c21789, k3, ← c21790, k3, ← c21791] at e_330_9
  have e_330_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_10
  simp only [← c21792, ← c21793, k3, ← c21794] at e_330_10
  have e_330_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_11
  simp only [← c21801, ← c21802, k3, ← c21803] at e_330_11
  have e_331_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_4
  simp only [← c21795, ← c21796, ← c21797] at e_331_4
  have e_331_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_5
  simp only [← c21798, ← c21799, ← c21800] at e_331_5
  refine ⟨?_, ?_⟩
  · have hc := e_331_4
    simp only [e_330_10] at hc
    linear_combination c21804.trans k2 - hc
  · have hc := e_330_11
    simp only [e_330_9, e_331_5, e_330_10] at hc
    linear_combination c21805.trans k2 - hc

theorem publicBatchWrapper86_f2913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 39) = bor (a (.wire 88 7)) (a (.virt 18917)) := by
  have c21806 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21807 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21808 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21809 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21810 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21811 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_326_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_9
  simp only [← c21809, ← c21810, k3, ← c21811] at e_326_9
  have e_332_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_1
  simp only [← c21806, ← c21807, ← c21808] at e_332_1
  have hr := e_326_9
  simp only [e_332_1] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 39) = a (.virt 201) := by
  have c21812 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c21812

theorem publicBatchWrapper86_f2915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17005)) (a (.wire 165 15)) (a (.virt 18919)) (a (.virt 18920)) := by
  have c21813 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21814 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21815 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21816 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21817 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21818 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21819 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21820 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21821 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21822 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21823 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21824 := (publicBatchWrapper86_copies682 a h).1
  have c21825 := (publicBatchWrapper86_copies682 a h).2.1
  have c21826 := (publicBatchWrapper86_copies682 a h).2.2.1
  have c21827 := (publicBatchWrapper86_copies682 a h).2.2.2.1
  have c21828 := (publicBatchWrapper86_copies682 a h).2.2.2.2.1
  have c21829 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_330_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_12
  simp only [← c21813, k3, ← c21814, k3, ← c21815] at e_330_12
  have e_330_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_13
  simp only [← c21816, ← c21817, k3, ← c21818] at e_330_13
  have e_330_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_14
  simp only [← c21825, ← c21826, k3, ← c21827] at e_330_14
  have e_331_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_6
  simp only [← c21819, ← c21820, ← c21821] at e_331_6
  have e_331_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_7
  simp only [← c21822, ← c21823, ← c21824] at e_331_7
  refine ⟨?_, ?_⟩
  · have hc := e_331_6
    simp only [e_330_13] at hc
    linear_combination c21828.trans k2 - hc
  · have hc := e_330_14
    simp only [e_330_12, e_331_7, e_330_13] at hc
    linear_combination c21829.trans k2 - hc

theorem publicBatchWrapper86_f2916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17006)) (a (.wire 165 23)) (a (.virt 18921)) (a (.virt 18922)) := by
  have c21830 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.1
  have c21831 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.1
  have c21832 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.1
  have c21833 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.1
  have c21834 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21835 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21836 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21837 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21838 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21839 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21840 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21841 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21842 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21843 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21844 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21845 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21846 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_330_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_15
  simp only [← c21830, k3, ← c21831, k3, ← c21832] at e_330_15
  have e_330_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_16
  simp only [← c21833, ← c21834, k3, ← c21835] at e_330_16
  have e_330_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_17
  simp only [← c21842, ← c21843, k3, ← c21844] at e_330_17
  have e_331_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_8
  simp only [← c21836, ← c21837, ← c21838] at e_331_8
  have e_331_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_9
  simp only [← c21839, ← c21840, ← c21841] at e_331_9
  refine ⟨?_, ?_⟩
  · have hc := e_331_8
    simp only [e_330_16] at hc
    linear_combination c21845.trans k2 - hc
  · have hc := e_330_17
    simp only [e_330_15, e_331_9, e_330_16] at hc
    linear_combination c21846.trans k2 - hc

theorem publicBatchWrapper86_f2917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17007)) (a (.wire 165 31)) (a (.virt 18923)) (a (.virt 18924)) := by
  have c21847 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21848 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21849 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21850 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21851 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21852 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21853 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21854 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21855 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21856 := (publicBatchWrapper86_copies683 a h).1
  have c21857 := (publicBatchWrapper86_copies683 a h).2.1
  have c21858 := (publicBatchWrapper86_copies683 a h).2.2.1
  have c21859 := (publicBatchWrapper86_copies683 a h).2.2.2.1
  have c21860 := (publicBatchWrapper86_copies683 a h).2.2.2.2.1
  have c21861 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.1
  have c21862 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.1
  have c21863 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_330_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_18
  simp only [← c21847, k3, ← c21848, k3, ← c21849] at e_330_18
  have e_330_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_19
  simp only [← c21850, ← c21851, k3, ← c21852] at e_330_19
  have e_331_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_10
  simp only [← c21853, ← c21854, ← c21855] at e_331_10
  have e_331_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_11
  simp only [← c21856, ← c21857, ← c21858] at e_331_11
  have e_333_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_0
  simp only [← c21859, ← c21860, k3, ← c21861] at e_333_0
  refine ⟨?_, ?_⟩
  · have hc := e_331_10
    simp only [e_330_19] at hc
    linear_combination c21862.trans k2 - hc
  · have hc := e_333_0
    simp only [e_330_18, e_331_11, e_330_19] at hc
    linear_combination c21863.trans k2 - hc

theorem publicBatchWrapper86_f2918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    IsEqual (a (.virt 17008)) (a (.wire 165 39)) (a (.virt 18925)) (a (.virt 18926)) := by
  have c21864 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.1
  have c21865 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.1
  have c21866 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21867 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21868 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21869 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21870 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21871 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21872 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21873 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21874 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21875 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21876 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21877 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21878 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21879 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21880 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_331_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_12
  simp only [← c21870, ← c21871, ← c21872] at e_331_12
  have e_331_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_13
  simp only [← c21873, ← c21874, ← c21875] at e_331_13
  have e_333_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_1
  simp only [← c21864, k3, ← c21865, k3, ← c21866] at e_333_1
  have e_333_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_2
  simp only [← c21867, ← c21868, k3, ← c21869] at e_333_2
  have e_333_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_3
  simp only [← c21876, ← c21877, k3, ← c21878] at e_333_3
  refine ⟨?_, ?_⟩
  · have hc := e_331_12
    simp only [e_333_2] at hc
    linear_combination c21879.trans k2 - hc
  · have hc := e_333_3
    simp only [e_333_1, e_331_13, e_333_2] at hc
    linear_combination c21880.trans k2 - hc

theorem publicBatchWrapper86_f2919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 59) = band (a (.virt 18919)) (a (.virt 18921)) := by
  have c21881 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21882 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21883 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_14
  simp only [← c21881, ← c21882, ← c21883] at e_331_14
  have hr := e_331_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 63) = band (a (.virt 18923)) (a (.virt 18925)) := by
  have c21884 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21885 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21886 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_15
  simp only [← c21884, ← c21885, ← c21886] at e_331_15
  have hr := e_331_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 67) = band (a (.wire 331 59)) (a (.wire 331 63)) := by
  have c21887 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21888 := (publicBatchWrapper86_copies684 a h).1
  have c21889 := (publicBatchWrapper86_copies684 a h).2.1
  have e_331_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_16
  simp only [← c21887, ← c21888, ← c21889] at e_331_16
  have hr := e_331_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 43) = bor (a (.wire 88 7)) (a (.wire 331 67)) := by
  have c21890 := (publicBatchWrapper86_copies684 a h).2.2.1
  have c21891 := (publicBatchWrapper86_copies684 a h).2.2.2.1
  have c21892 := (publicBatchWrapper86_copies684 a h).2.2.2.2.1
  have c21893 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.1
  have c21894 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.1
  have c21895 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_326_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_10
  simp only [← c21893, ← c21894, k3, ← c21895] at e_326_10
  have e_332_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_2
  simp only [← c21890, ← c21891, ← c21892] at e_332_2
  have hr := e_326_10
  simp only [e_332_2] at hr
  simp only [bor]
  linear_combination hr

theorem publicBatchWrapper86_f2923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 43) = a (.virt 201) := by
  have c21896 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.1
  exact c21896

theorem publicBatchWrapper86_f2924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 71) = a (.wire 2 35) * a (.virt 8) := by
  have c21897 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.1
  have c21898 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21899 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_17
  simp only [← c21897, ← c21898, ← c21899] at e_331_17
  have hr := e_331_17
  linear_combination hr

theorem publicBatchWrapper86_f2925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 75) = a (.wire 2 35) * a (.virt 9) := by
  have c21900 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21901 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21902 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_18
  simp only [← c21900, ← c21901, ← c21902] at e_331_18
  have hr := e_331_18
  linear_combination hr

theorem publicBatchWrapper86_f2926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 79) = a (.wire 2 35) * a (.virt 10) := by
  have c21903 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21904 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21905 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_19
  simp only [← c21903, ← c21904, ← c21905] at e_331_19
  have hr := e_331_19
  linear_combination hr

theorem publicBatchWrapper86_f2927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 3) = a (.wire 2 35) * a (.virt 11) := by
  have c21906 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21907 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21908 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_0
  simp only [← c21906, ← c21907, ← c21908] at e_334_0
  have hr := e_334_0
  linear_combination hr

theorem publicBatchWrapper86_f2928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 7) = a (.wire 2 35) * a (.virt 12) := by
  have c21909 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21910 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21911 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_1
  simp only [← c21909, ← c21910, ← c21911] at e_334_1
  have hr := e_334_1
  linear_combination hr

theorem publicBatchWrapper86_f2929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 11) = a (.wire 2 35) * a (.virt 13) := by
  have c21912 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21913 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21914 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_2
  simp only [← c21912, ← c21913, ← c21914] at e_334_2
  have hr := e_334_2
  linear_combination hr

theorem publicBatchWrapper86_f2930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 15) = a (.wire 2 35) * a (.virt 14) := by
  have c21915 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21916 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21917 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_3
  simp only [← c21915, ← c21916, ← c21917] at e_334_3
  have hr := e_334_3
  linear_combination hr

theorem publicBatchWrapper86_f2931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 19) = a (.wire 2 35) * a (.virt 15) := by
  have c21918 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21919 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21920 := (publicBatchWrapper86_copies685 a h).1
  have e_334_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_4
  simp only [← c21918, ← c21919, ← c21920] at e_334_4
  have hr := e_334_4
  linear_combination hr

theorem publicBatchWrapper86_f2932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 23) = a (.wire 2 35) * a (.virt 16) := by
  have c21921 := (publicBatchWrapper86_copies685 a h).2.1
  have c21922 := (publicBatchWrapper86_copies685 a h).2.2.1
  have c21923 := (publicBatchWrapper86_copies685 a h).2.2.2.1
  have e_334_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_5
  simp only [← c21921, ← c21922, ← c21923] at e_334_5
  have hr := e_334_5
  linear_combination hr

theorem publicBatchWrapper86_f2933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 27) = a (.wire 2 35) * a (.virt 17) := by
  have c21924 := (publicBatchWrapper86_copies685 a h).2.2.2.2.1
  have c21925 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.1
  have c21926 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.1
  have e_334_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_6
  simp only [← c21924, ← c21925, ← c21926] at e_334_6
  have hr := e_334_6
  linear_combination hr

theorem publicBatchWrapper86_f2934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 31) = a (.wire 2 35) * a (.virt 18) := by
  have c21927 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.1
  have c21928 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.1
  have c21929 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.1
  have e_334_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_7
  simp only [← c21927, ← c21928, ← c21929] at e_334_7
  have hr := e_334_7
  linear_combination hr

theorem publicBatchWrapper86_f2935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 35) = a (.wire 2 35) * a (.virt 19) := by
  have c21930 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21931 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21932 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_8
  simp only [← c21930, ← c21931, ← c21932] at e_334_8
  have hr := e_334_8
  linear_combination hr

theorem publicBatchWrapper86_f2936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 39) = a (.wire 2 35) * a (.virt 20) := by
  have c21933 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21934 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21935 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_9
  simp only [← c21933, ← c21934, ← c21935] at e_334_9
  have hr := e_334_9
  linear_combination hr

theorem publicBatchWrapper86_f2937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 43) = a (.wire 2 35) * a (.virt 21) := by
  have c21936 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21937 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21938 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_10
  simp only [← c21936, ← c21937, ← c21938] at e_334_10
  have hr := e_334_10
  linear_combination hr

theorem publicBatchWrapper86_f2938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 47) = a (.wire 2 35) * a (.virt 22) := by
  have c21939 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21940 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21941 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_11
  simp only [← c21939, ← c21940, ← c21941] at e_334_11
  have hr := e_334_11
  linear_combination hr

theorem publicBatchWrapper86_f2939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 51) = a (.wire 2 35) * a (.virt 23) := by
  have c21942 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21943 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21944 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_12
  simp only [← c21942, ← c21943, ← c21944] at e_334_12
  have hr := e_334_12
  linear_combination hr

theorem publicBatchWrapper86_f2940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 55) = a (.wire 2 35) * a (.virt 24) := by
  have c21945 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21946 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21947 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_13
  simp only [← c21945, ← c21946, ← c21947] at e_334_13
  have hr := e_334_13
  linear_combination hr

theorem publicBatchWrapper86_f2941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 59) = a (.wire 2 35) * a (.virt 25) := by
  have c21948 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21949 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21950 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_14
  simp only [← c21948, ← c21949, ← c21950] at e_334_14
  have hr := e_334_14
  linear_combination hr

theorem publicBatchWrapper86_f2942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 63) = a (.wire 2 35) * a (.virt 26) := by
  have c21951 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21952 := (publicBatchWrapper86_copies686 a h).1
  have c21953 := (publicBatchWrapper86_copies686 a h).2.1
  have e_334_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_15
  simp only [← c21951, ← c21952, ← c21953] at e_334_15
  have hr := e_334_15
  linear_combination hr

theorem publicBatchWrapper86_f2943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 67) = a (.wire 2 35) * a (.virt 27) := by
  have c21954 := (publicBatchWrapper86_copies686 a h).2.2.1
  have c21955 := (publicBatchWrapper86_copies686 a h).2.2.2.1
  have c21956 := (publicBatchWrapper86_copies686 a h).2.2.2.2.1
  have e_334_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_16
  simp only [← c21954, ← c21955, ← c21956] at e_334_16
  have hr := e_334_16
  linear_combination hr

theorem publicBatchWrapper86_f2944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 71) = a (.wire 2 35) * a (.virt 28) := by
  have c21957 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.1
  have c21958 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.1
  have c21959 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.1
  have e_334_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_17
  simp only [← c21957, ← c21958, ← c21959] at e_334_17
  have hr := e_334_17
  linear_combination hr

theorem publicBatchWrapper86_f2945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 75) = a (.wire 2 35) * a (.virt 29) := by
  have c21960 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.1
  have c21961 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.1
  have c21962 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_334_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_18
  simp only [← c21960, ← c21961, ← c21962] at e_334_18
  have hr := e_334_18
  linear_combination hr

theorem publicBatchWrapper86_f2946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 79) = a (.wire 2 35) * a (.virt 30) := by
  have c21963 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21964 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21965 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_19
  simp only [← c21963, ← c21964, ← c21965] at e_334_19
  have hr := e_334_19
  linear_combination hr

theorem publicBatchWrapper86_f2947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 3) = a (.wire 2 35) * a (.virt 31) := by
  have c21966 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21967 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21968 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_0
  simp only [← c21966, ← c21967, ← c21968] at e_335_0
  have hr := e_335_0
  linear_combination hr

theorem publicBatchWrapper86_f2948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 7) = a (.wire 2 35) * a (.virt 32) := by
  have c21969 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21970 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21971 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_1
  simp only [← c21969, ← c21970, ← c21971] at e_335_1
  have hr := e_335_1
  linear_combination hr

theorem publicBatchWrapper86_f2949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 11) = a (.wire 2 35) * a (.virt 33) := by
  have c21972 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21973 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21974 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_2
  simp only [← c21972, ← c21973, ← c21974] at e_335_2
  have hr := e_335_2
  linear_combination hr

theorem publicBatchWrapper86_f2950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 15) = a (.wire 2 35) * a (.virt 34) := by
  have c21975 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21976 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21977 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_3
  simp only [← c21975, ← c21976, ← c21977] at e_335_3
  have hr := e_335_3
  linear_combination hr

theorem publicBatchWrapper86_f2951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 19) = a (.wire 2 35) * a (.virt 35) := by
  have c21978 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21979 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21980 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_4
  simp only [← c21978, ← c21979, ← c21980] at e_335_4
  have hr := e_335_4
  linear_combination hr

theorem publicBatchWrapper86_f2952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 23) = a (.wire 2 35) * a (.virt 36) := by
  have c21981 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21982 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21983 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_335_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_5
  simp only [← c21981, ← c21982, ← c21983] at e_335_5
  have hr := e_335_5
  linear_combination hr

theorem publicBatchWrapper86_f2953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 27) = a (.wire 2 35) * a (.virt 37) := by
  have c21984 := (publicBatchWrapper86_copies687 a h).1
  have c21985 := (publicBatchWrapper86_copies687 a h).2.1
  have c21986 := (publicBatchWrapper86_copies687 a h).2.2.1
  have e_335_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_6
  simp only [← c21984, ← c21985, ← c21986] at e_335_6
  have hr := e_335_6
  linear_combination hr

theorem publicBatchWrapper86_f2954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 31) = a (.wire 2 35) * a (.virt 38) := by
  have c21987 := (publicBatchWrapper86_copies687 a h).2.2.2.1
  have c21988 := (publicBatchWrapper86_copies687 a h).2.2.2.2.1
  have c21989 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.1
  have e_335_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_7
  simp only [← c21987, ← c21988, ← c21989] at e_335_7
  have hr := e_335_7
  linear_combination hr

theorem publicBatchWrapper86_f2955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 35) = a (.wire 2 35) * a (.virt 39) := by
  have c21990 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.1
  have c21991 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.1
  have c21992 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.1
  have e_335_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_8
  simp only [← c21990, ← c21991, ← c21992] at e_335_8
  have hr := e_335_8
  linear_combination hr

theorem publicBatchWrapper86_f2956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 39) = a (.wire 2 35) * a (.virt 40) := by
  have c21993 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.1
  have c21994 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21995 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_9
  simp only [← c21993, ← c21994, ← c21995] at e_335_9
  have hr := e_335_9
  linear_combination hr

theorem publicBatchWrapper86_f2957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 43) = a (.wire 2 35) * a (.virt 41) := by
  have c21996 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21997 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21998 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_10
  simp only [← c21996, ← c21997, ← c21998] at e_335_10
  have hr := e_335_10
  linear_combination hr

theorem publicBatchWrapper86_f2958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 47) = a (.wire 2 35) * a (.virt 42) := by
  have c21999 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22000 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22001 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_11
  simp only [← c21999, ← c22000, ← c22001] at e_335_11
  have hr := e_335_11
  linear_combination hr

theorem publicBatchWrapper86_f2959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 51) = a (.wire 2 35) * a (.virt 43) := by
  have c22002 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22003 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22004 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_12
  simp only [← c22002, ← c22003, ← c22004] at e_335_12
  have hr := e_335_12
  linear_combination hr

theorem publicBatchWrapper86_f2960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 55) = a (.wire 2 35) * a (.virt 44) := by
  have c22005 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22006 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22007 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_13
  simp only [← c22005, ← c22006, ← c22007] at e_335_13
  have hr := e_335_13
  linear_combination hr

theorem publicBatchWrapper86_f2961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 59) = a (.wire 2 35) * a (.virt 45) := by
  have c22008 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22009 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22010 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_14
  simp only [← c22008, ← c22009, ← c22010] at e_335_14
  have hr := e_335_14
  linear_combination hr

theorem publicBatchWrapper86_f2962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 63) = a (.wire 2 35) * a (.virt 46) := by
  have c22011 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22012 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22013 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_15
  simp only [← c22011, ← c22012, ← c22013] at e_335_15
  have hr := e_335_15
  linear_combination hr

theorem publicBatchWrapper86_f2963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 67) = a (.wire 2 35) * a (.virt 47) := by
  have c22014 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22015 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22016 := (publicBatchWrapper86_copies688 a h).1
  have e_335_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_16
  simp only [← c22014, ← c22015, ← c22016] at e_335_16
  have hr := e_335_16
  linear_combination hr

theorem publicBatchWrapper86_f2964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 71) = a (.wire 2 35) * a (.virt 48) := by
  have c22017 := (publicBatchWrapper86_copies688 a h).2.1
  have c22018 := (publicBatchWrapper86_copies688 a h).2.2.1
  have c22019 := (publicBatchWrapper86_copies688 a h).2.2.2.1
  have e_335_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_17
  simp only [← c22017, ← c22018, ← c22019] at e_335_17
  have hr := e_335_17
  linear_combination hr

theorem publicBatchWrapper86_f2965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 75) = a (.wire 2 35) * a (.virt 49) := by
  have c22020 := (publicBatchWrapper86_copies688 a h).2.2.2.2.1
  have c22021 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.1
  have c22022 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.1
  have e_335_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_18
  simp only [← c22020, ← c22021, ← c22022] at e_335_18
  have hr := e_335_18
  linear_combination hr

theorem publicBatchWrapper86_f2966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 79) = a (.wire 2 35) * a (.virt 50) := by
  have c22023 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.1
  have c22024 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.1
  have c22025 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.1
  have e_335_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_19
  simp only [← c22023, ← c22024, ← c22025] at e_335_19
  have hr := e_335_19
  linear_combination hr

theorem publicBatchWrapper86_f2967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 3) = a (.wire 2 35) * a (.virt 51) := by
  have c22026 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22027 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22028 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_0
  simp only [← c22026, ← c22027, ← c22028] at e_336_0
  have hr := e_336_0
  linear_combination hr

theorem publicBatchWrapper86_f2968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 7) = a (.wire 2 35) * a (.virt 52) := by
  have c22029 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22030 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22031 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_1
  simp only [← c22029, ← c22030, ← c22031] at e_336_1
  have hr := e_336_1
  linear_combination hr

theorem publicBatchWrapper86_f2969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 11) = a (.wire 2 35) * a (.virt 53) := by
  have c22032 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22033 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22034 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_2
  simp only [← c22032, ← c22033, ← c22034] at e_336_2
  have hr := e_336_2
  linear_combination hr

theorem publicBatchWrapper86_f2970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 15) = a (.wire 2 35) * a (.virt 54) := by
  have c22035 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22036 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22037 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_3
  simp only [← c22035, ← c22036, ← c22037] at e_336_3
  have hr := e_336_3
  linear_combination hr

theorem publicBatchWrapper86_f2971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 19) = a (.wire 2 35) * a (.virt 55) := by
  have c22038 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22039 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22040 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_4
  simp only [← c22038, ← c22039, ← c22040] at e_336_4
  have hr := e_336_4
  linear_combination hr

theorem publicBatchWrapper86_f2972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 23) = a (.wire 2 35) * a (.virt 56) := by
  have c22041 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22042 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22043 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_5
  simp only [← c22041, ← c22042, ← c22043] at e_336_5
  have hr := e_336_5
  linear_combination hr

theorem publicBatchWrapper86_f2973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 27) = a (.wire 2 35) * a (.virt 57) := by
  have c22044 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22045 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22046 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_6
  simp only [← c22044, ← c22045, ← c22046] at e_336_6
  have hr := e_336_6
  linear_combination hr

theorem publicBatchWrapper86_f2974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 31) = a (.wire 2 35) * a (.virt 58) := by
  have c22047 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22048 := (publicBatchWrapper86_copies689 a h).1
  have c22049 := (publicBatchWrapper86_copies689 a h).2.1
  have e_336_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_7
  simp only [← c22047, ← c22048, ← c22049] at e_336_7
  have hr := e_336_7
  linear_combination hr

theorem publicBatchWrapper86_f2975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 35) = a (.wire 2 35) * a (.virt 59) := by
  have c22050 := (publicBatchWrapper86_copies689 a h).2.2.1
  have c22051 := (publicBatchWrapper86_copies689 a h).2.2.2.1
  have c22052 := (publicBatchWrapper86_copies689 a h).2.2.2.2.1
  have e_336_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_8
  simp only [← c22050, ← c22051, ← c22052] at e_336_8
  have hr := e_336_8
  linear_combination hr

theorem publicBatchWrapper86_f2976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 39) = a (.wire 2 35) * a (.virt 60) := by
  have c22053 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.1
  have c22054 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.1
  have c22055 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.1
  have e_336_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_9
  simp only [← c22053, ← c22054, ← c22055] at e_336_9
  have hr := e_336_9
  linear_combination hr

theorem publicBatchWrapper86_f2977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 43) = a (.wire 2 35) * a (.virt 61) := by
  have c22056 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.1
  have c22057 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.1
  have c22058 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_336_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_10
  simp only [← c22056, ← c22057, ← c22058] at e_336_10
  have hr := e_336_10
  linear_combination hr

theorem publicBatchWrapper86_f2978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 47) = a (.wire 2 35) * a (.virt 62) := by
  have c22059 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22060 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22061 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_11
  simp only [← c22059, ← c22060, ← c22061] at e_336_11
  have hr := e_336_11
  linear_combination hr

theorem publicBatchWrapper86_f2979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 51) = a (.wire 2 35) * a (.virt 63) := by
  have c22062 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22063 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22064 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_12
  simp only [← c22062, ← c22063, ← c22064] at e_336_12
  have hr := e_336_12
  linear_combination hr

theorem publicBatchWrapper86_f2980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 55) = a (.wire 2 35) * a (.virt 64) := by
  have c22065 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22066 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22067 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_13
  simp only [← c22065, ← c22066, ← c22067] at e_336_13
  have hr := e_336_13
  linear_combination hr

theorem publicBatchWrapper86_f2981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 59) = a (.wire 2 35) * a (.virt 65) := by
  have c22068 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22069 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22070 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_14
  simp only [← c22068, ← c22069, ← c22070] at e_336_14
  have hr := e_336_14
  linear_combination hr

theorem publicBatchWrapper86_f2982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 63) = a (.wire 2 35) * a (.virt 66) := by
  have c22071 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22072 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22073 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_15
  simp only [← c22071, ← c22072, ← c22073] at e_336_15
  have hr := e_336_15
  linear_combination hr

theorem publicBatchWrapper86_f2983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 67) = a (.wire 2 35) * a (.virt 67) := by
  have c22074 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22075 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22076 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_16
  simp only [← c22074, ← c22075, ← c22076] at e_336_16
  have hr := e_336_16
  linear_combination hr

theorem publicBatchWrapper86_f2984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 71) = a (.wire 2 35) * a (.virt 68) := by
  have c22077 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22078 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22079 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_336_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_17
  simp only [← c22077, ← c22078, ← c22079] at e_336_17
  have hr := e_336_17
  linear_combination hr

theorem publicBatchWrapper86_f2985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 75) = a (.wire 2 35) * a (.virt 69) := by
  have c22080 := (publicBatchWrapper86_copies690 a h).1
  have c22081 := (publicBatchWrapper86_copies690 a h).2.1
  have c22082 := (publicBatchWrapper86_copies690 a h).2.2.1
  have e_336_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_18
  simp only [← c22080, ← c22081, ← c22082] at e_336_18
  have hr := e_336_18
  linear_combination hr

theorem publicBatchWrapper86_f2986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 79) = a (.wire 2 35) * a (.virt 70) := by
  have c22083 := (publicBatchWrapper86_copies690 a h).2.2.2.1
  have c22084 := (publicBatchWrapper86_copies690 a h).2.2.2.2.1
  have c22085 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.1
  have e_336_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_19
  simp only [← c22083, ← c22084, ← c22085] at e_336_19
  have hr := e_336_19
  linear_combination hr

theorem publicBatchWrapper86_f2987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 3) = a (.wire 2 35) * a (.virt 71) := by
  have c22086 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.1
  have c22087 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.1
  have c22088 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.1
  have e_337_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_0
  simp only [← c22086, ← c22087, ← c22088] at e_337_0
  have hr := e_337_0
  linear_combination hr

theorem publicBatchWrapper86_f2988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 7) = a (.wire 2 35) * a (.virt 72) := by
  have c22089 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.1
  have c22090 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22091 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_1
  simp only [← c22089, ← c22090, ← c22091] at e_337_1
  have hr := e_337_1
  linear_combination hr

theorem publicBatchWrapper86_f2989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 11) = a (.wire 2 35) * a (.virt 73) := by
  have c22092 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22093 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22094 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_2
  simp only [← c22092, ← c22093, ← c22094] at e_337_2
  have hr := e_337_2
  linear_combination hr

theorem publicBatchWrapper86_f2990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 15) = a (.wire 2 35) * a (.virt 74) := by
  have c22095 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22096 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22097 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_3
  simp only [← c22095, ← c22096, ← c22097] at e_337_3
  have hr := e_337_3
  linear_combination hr

theorem publicBatchWrapper86_f2991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 19) = a (.wire 2 35) * a (.virt 75) := by
  have c22098 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22099 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22100 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_4
  simp only [← c22098, ← c22099, ← c22100] at e_337_4
  have hr := e_337_4
  linear_combination hr

theorem publicBatchWrapper86_f2992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 23) = a (.wire 2 35) * a (.virt 76) := by
  have c22101 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22102 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22103 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_5
  simp only [← c22101, ← c22102, ← c22103] at e_337_5
  have hr := e_337_5
  linear_combination hr

theorem publicBatchWrapper86_f2993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 27) = a (.wire 2 35) * a (.virt 77) := by
  have c22104 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22105 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22106 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_6
  simp only [← c22104, ← c22105, ← c22106] at e_337_6
  have hr := e_337_6
  linear_combination hr

theorem publicBatchWrapper86_f2994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 31) = a (.wire 2 35) * a (.virt 78) := by
  have c22107 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22108 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22109 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_7
  simp only [← c22107, ← c22108, ← c22109] at e_337_7
  have hr := e_337_7
  linear_combination hr

theorem publicBatchWrapper86_f2995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 35) = a (.wire 2 35) * a (.virt 79) := by
  have c22110 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22111 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22112 := (publicBatchWrapper86_copies691 a h).1
  have e_337_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_8
  simp only [← c22110, ← c22111, ← c22112] at e_337_8
  have hr := e_337_8
  linear_combination hr

theorem publicBatchWrapper86_f2996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 39) = a (.wire 2 35) * a (.virt 80) := by
  have c22113 := (publicBatchWrapper86_copies691 a h).2.1
  have c22114 := (publicBatchWrapper86_copies691 a h).2.2.1
  have c22115 := (publicBatchWrapper86_copies691 a h).2.2.2.1
  have e_337_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_9
  simp only [← c22113, ← c22114, ← c22115] at e_337_9
  have hr := e_337_9
  linear_combination hr

theorem publicBatchWrapper86_f2997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 43) = a (.wire 2 35) * a (.virt 81) := by
  have c22116 := (publicBatchWrapper86_copies691 a h).2.2.2.2.1
  have c22117 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.1
  have c22118 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.1
  have e_337_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_10
  simp only [← c22116, ← c22117, ← c22118] at e_337_10
  have hr := e_337_10
  linear_combination hr

theorem publicBatchWrapper86_f2998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 47) = a (.wire 2 35) * a (.virt 82) := by
  have c22119 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.1
  have c22120 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.1
  have c22121 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.1
  have e_337_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_11
  simp only [← c22119, ← c22120, ← c22121] at e_337_11
  have hr := e_337_11
  linear_combination hr

theorem publicBatchWrapper86_f2999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 51) = a (.wire 2 35) * a (.virt 83) := by
  have c22122 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22123 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22124 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_12
  simp only [← c22122, ← c22123, ← c22124] at e_337_12
  have hr := e_337_12
  linear_combination hr

theorem publicBatchWrapper86_f3000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 55) = a (.wire 2 35) * a (.virt 84) := by
  have c22125 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22126 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22127 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_13
  simp only [← c22125, ← c22126, ← c22127] at e_337_13
  have hr := e_337_13
  linear_combination hr

theorem publicBatchWrapper86_f3001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 59) = a (.wire 2 35) * a (.virt 85) := by
  have c22128 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22129 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22130 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_14
  simp only [← c22128, ← c22129, ← c22130] at e_337_14
  have hr := e_337_14
  linear_combination hr

theorem publicBatchWrapper86_f3002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 63) = a (.wire 2 35) * a (.virt 86) := by
  have c22131 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22132 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22133 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_15
  simp only [← c22131, ← c22132, ← c22133] at e_337_15
  have hr := e_337_15
  linear_combination hr

theorem publicBatchWrapper86_f3003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 67) = a (.wire 2 35) * a (.virt 87) := by
  have c22134 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22135 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22136 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_16
  simp only [← c22134, ← c22135, ← c22136] at e_337_16
  have hr := e_337_16
  linear_combination hr

theorem publicBatchWrapper86_f3004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 71) = a (.wire 2 35) * a (.virt 88) := by
  have c22137 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22138 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22139 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_17
  simp only [← c22137, ← c22138, ← c22139] at e_337_17
  have hr := e_337_17
  linear_combination hr

theorem publicBatchWrapper86_f3005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 75) = a (.wire 2 35) * a (.virt 89) := by
  have c22140 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22141 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22142 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_18
  simp only [← c22140, ← c22141, ← c22142] at e_337_18
  have hr := e_337_18
  linear_combination hr

theorem publicBatchWrapper86_f3006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 79) = a (.wire 2 35) * a (.virt 90) := by
  have c22143 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22144 := (publicBatchWrapper86_copies692 a h).1
  have c22145 := (publicBatchWrapper86_copies692 a h).2.1
  have e_337_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_19
  simp only [← c22143, ← c22144, ← c22145] at e_337_19
  have hr := e_337_19
  linear_combination hr

theorem publicBatchWrapper86_f3007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 3) = a (.wire 2 35) * a (.virt 91) := by
  have c22146 := (publicBatchWrapper86_copies692 a h).2.2.1
  have c22147 := (publicBatchWrapper86_copies692 a h).2.2.2.1
  have c22148 := (publicBatchWrapper86_copies692 a h).2.2.2.2.1
  have e_338_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_0
  simp only [← c22146, ← c22147, ← c22148] at e_338_0
  have hr := e_338_0
  linear_combination hr

theorem publicBatchWrapper86_f3008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 7) = a (.wire 2 35) * a (.virt 92) := by
  have c22149 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.1
  have c22150 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.1
  have c22151 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.1
  have e_338_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_1
  simp only [← c22149, ← c22150, ← c22151] at e_338_1
  have hr := e_338_1
  linear_combination hr

theorem publicBatchWrapper86_f3009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 11) = a (.wire 2 35) * a (.virt 93) := by
  have c22152 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.1
  have c22153 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.1
  have c22154 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_338_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_2
  simp only [← c22152, ← c22153, ← c22154] at e_338_2
  have hr := e_338_2
  linear_combination hr

theorem publicBatchWrapper86_f3010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 15) = a (.wire 2 35) * a (.virt 94) := by
  have c22155 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22156 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22157 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_3
  simp only [← c22155, ← c22156, ← c22157] at e_338_3
  have hr := e_338_3
  linear_combination hr

theorem publicBatchWrapper86_f3011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 19) = a (.wire 2 35) * a (.virt 95) := by
  have c22158 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22159 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22160 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_4
  simp only [← c22158, ← c22159, ← c22160] at e_338_4
  have hr := e_338_4
  linear_combination hr

theorem publicBatchWrapper86_f3012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 23) = a (.wire 2 35) * a (.virt 96) := by
  have c22161 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22162 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22163 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_5
  simp only [← c22161, ← c22162, ← c22163] at e_338_5
  have hr := e_338_5
  linear_combination hr

theorem publicBatchWrapper86_f3013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 27) = a (.wire 2 35) * a (.virt 97) := by
  have c22164 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22165 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22166 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_6
  simp only [← c22164, ← c22165, ← c22166] at e_338_6
  have hr := e_338_6
  linear_combination hr

theorem publicBatchWrapper86_f3014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 31) = a (.wire 2 35) * a (.virt 98) := by
  have c22167 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22168 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22169 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_7
  simp only [← c22167, ← c22168, ← c22169] at e_338_7
  have hr := e_338_7
  linear_combination hr

theorem publicBatchWrapper86_f3015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 35) = a (.wire 2 35) * a (.virt 99) := by
  have c22170 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22171 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22172 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_8
  simp only [← c22170, ← c22171, ← c22172] at e_338_8
  have hr := e_338_8
  linear_combination hr

theorem publicBatchWrapper86_f3016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 39) = a (.wire 2 35) * a (.virt 100) := by
  have c22173 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22174 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22175 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_338_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_9
  simp only [← c22173, ← c22174, ← c22175] at e_338_9
  have hr := e_338_9
  linear_combination hr

theorem publicBatchWrapper86_f3017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 43) = a (.wire 2 35) * a (.virt 101) := by
  have c22176 := (publicBatchWrapper86_copies693 a h).1
  have c22177 := (publicBatchWrapper86_copies693 a h).2.1
  have c22178 := (publicBatchWrapper86_copies693 a h).2.2.1
  have e_338_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_10
  simp only [← c22176, ← c22177, ← c22178] at e_338_10
  have hr := e_338_10
  linear_combination hr

theorem publicBatchWrapper86_f3018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 47) = a (.wire 2 35) * a (.virt 102) := by
  have c22179 := (publicBatchWrapper86_copies693 a h).2.2.2.1
  have c22180 := (publicBatchWrapper86_copies693 a h).2.2.2.2.1
  have c22181 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.1
  have e_338_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_11
  simp only [← c22179, ← c22180, ← c22181] at e_338_11
  have hr := e_338_11
  linear_combination hr

theorem publicBatchWrapper86_f3019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 51) = a (.wire 2 35) * a (.virt 103) := by
  have c22182 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.1
  have c22183 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.1
  have c22184 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.1
  have e_338_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_12
  simp only [← c22182, ← c22183, ← c22184] at e_338_12
  have hr := e_338_12
  linear_combination hr

theorem publicBatchWrapper86_f3020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 55) = a (.wire 2 35) * a (.virt 104) := by
  have c22185 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.1
  have c22186 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22187 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_13
  simp only [← c22185, ← c22186, ← c22187] at e_338_13
  have hr := e_338_13
  linear_combination hr

theorem publicBatchWrapper86_f3021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 59) = a (.wire 2 35) * a (.virt 105) := by
  have c22188 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22189 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22190 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_14
  simp only [← c22188, ← c22189, ← c22190] at e_338_14
  have hr := e_338_14
  linear_combination hr

theorem publicBatchWrapper86_f3022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 63) = a (.wire 2 35) * a (.virt 106) := by
  have c22191 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22192 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22193 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_15
  simp only [← c22191, ← c22192, ← c22193] at e_338_15
  have hr := e_338_15
  linear_combination hr

theorem publicBatchWrapper86_f3023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 67) = a (.wire 2 35) * a (.virt 107) := by
  have c22194 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22195 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22196 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_16
  simp only [← c22194, ← c22195, ← c22196] at e_338_16
  have hr := e_338_16
  linear_combination hr

theorem publicBatchWrapper86_f3024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 71) = a (.wire 2 35) * a (.virt 108) := by
  have c22197 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22198 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22199 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_17
  simp only [← c22197, ← c22198, ← c22199] at e_338_17
  have hr := e_338_17
  linear_combination hr

theorem publicBatchWrapper86_f3025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 75) = a (.wire 2 35) * a (.virt 109) := by
  have c22200 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22201 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22202 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_18
  simp only [← c22200, ← c22201, ← c22202] at e_338_18
  have hr := e_338_18
  linear_combination hr

theorem publicBatchWrapper86_f3026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 79) = a (.wire 2 35) * a (.virt 110) := by
  have c22203 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22204 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22205 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_19
  simp only [← c22203, ← c22204, ← c22205] at e_338_19
  have hr := e_338_19
  linear_combination hr

theorem publicBatchWrapper86_f3027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 3) = a (.wire 2 35) * a (.virt 111) := by
  have c22206 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22207 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22208 := (publicBatchWrapper86_copies694 a h).1
  have e_339_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_0
  simp only [← c22206, ← c22207, ← c22208] at e_339_0
  have hr := e_339_0
  linear_combination hr

theorem publicBatchWrapper86_f3028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 7) = a (.wire 2 35) * a (.virt 112) := by
  have c22209 := (publicBatchWrapper86_copies694 a h).2.1
  have c22210 := (publicBatchWrapper86_copies694 a h).2.2.1
  have c22211 := (publicBatchWrapper86_copies694 a h).2.2.2.1
  have e_339_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_1
  simp only [← c22209, ← c22210, ← c22211] at e_339_1
  have hr := e_339_1
  linear_combination hr

theorem publicBatchWrapper86_f3029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 11) = a (.wire 2 35) * a (.virt 113) := by
  have c22212 := (publicBatchWrapper86_copies694 a h).2.2.2.2.1
  have c22213 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.1
  have c22214 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.1
  have e_339_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_2
  simp only [← c22212, ← c22213, ← c22214] at e_339_2
  have hr := e_339_2
  linear_combination hr

theorem publicBatchWrapper86_f3030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 15) = a (.wire 2 35) * a (.virt 114) := by
  have c22215 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.1
  have c22216 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.1
  have c22217 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.1
  have e_339_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_3
  simp only [← c22215, ← c22216, ← c22217] at e_339_3
  have hr := e_339_3
  linear_combination hr

theorem publicBatchWrapper86_f3031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 19) = a (.wire 2 35) * a (.virt 115) := by
  have c22218 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22219 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22220 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_4
  simp only [← c22218, ← c22219, ← c22220] at e_339_4
  have hr := e_339_4
  linear_combination hr

theorem publicBatchWrapper86_f3032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 23) = a (.wire 2 35) * a (.virt 116) := by
  have c22221 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22222 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22223 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_5
  simp only [← c22221, ← c22222, ← c22223] at e_339_5
  have hr := e_339_5
  linear_combination hr

theorem publicBatchWrapper86_f3033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 27) = a (.wire 2 35) * a (.virt 117) := by
  have c22224 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22225 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22226 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_6
  simp only [← c22224, ← c22225, ← c22226] at e_339_6
  have hr := e_339_6
  linear_combination hr

theorem publicBatchWrapper86_f3034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 31) = a (.wire 2 35) * a (.virt 118) := by
  have c22227 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22228 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22229 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_7
  simp only [← c22227, ← c22228, ← c22229] at e_339_7
  have hr := e_339_7
  linear_combination hr

theorem publicBatchWrapper86_f3035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 35) = a (.wire 2 35) * a (.virt 119) := by
  have c22230 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22231 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22232 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_8
  simp only [← c22230, ← c22231, ← c22232] at e_339_8
  have hr := e_339_8
  linear_combination hr

theorem publicBatchWrapper86_f3036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 39) = a (.wire 2 35) * a (.virt 120) := by
  have c22233 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22234 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22235 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_9
  simp only [← c22233, ← c22234, ← c22235] at e_339_9
  have hr := e_339_9
  linear_combination hr

theorem publicBatchWrapper86_f3037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 43) = a (.wire 2 35) * a (.virt 121) := by
  have c22236 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22237 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22238 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_10
  simp only [← c22236, ← c22237, ← c22238] at e_339_10
  have hr := e_339_10
  linear_combination hr

theorem publicBatchWrapper86_f3038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 47) = a (.wire 2 35) * a (.virt 122) := by
  have c22239 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22240 := (publicBatchWrapper86_copies695 a h).1
  have c22241 := (publicBatchWrapper86_copies695 a h).2.1
  have e_339_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_11
  simp only [← c22239, ← c22240, ← c22241] at e_339_11
  have hr := e_339_11
  linear_combination hr

theorem publicBatchWrapper86_f3039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 51) = a (.wire 2 35) * a (.virt 123) := by
  have c22242 := (publicBatchWrapper86_copies695 a h).2.2.1
  have c22243 := (publicBatchWrapper86_copies695 a h).2.2.2.1
  have c22244 := (publicBatchWrapper86_copies695 a h).2.2.2.2.1
  have e_339_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_12
  simp only [← c22242, ← c22243, ← c22244] at e_339_12
  have hr := e_339_12
  linear_combination hr

theorem publicBatchWrapper86_f3040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 55) = a (.wire 2 35) * a (.virt 124) := by
  have c22245 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.1
  have c22246 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.1
  have c22247 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.1
  have e_339_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_13
  simp only [← c22245, ← c22246, ← c22247] at e_339_13
  have hr := e_339_13
  linear_combination hr

theorem publicBatchWrapper86_f3041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 59) = a (.wire 2 35) * a (.virt 125) := by
  have c22248 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.1
  have c22249 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.1
  have c22250 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_339_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_14
  simp only [← c22248, ← c22249, ← c22250] at e_339_14
  have hr := e_339_14
  linear_combination hr

theorem publicBatchWrapper86_f3042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 63) = a (.wire 2 35) * a (.virt 126) := by
  have c22251 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22252 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22253 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_15
  simp only [← c22251, ← c22252, ← c22253] at e_339_15
  have hr := e_339_15
  linear_combination hr

theorem publicBatchWrapper86_f3043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 67) = a (.wire 2 35) * a (.virt 127) := by
  have c22254 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22255 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22256 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_16
  simp only [← c22254, ← c22255, ← c22256] at e_339_16
  have hr := e_339_16
  linear_combination hr

theorem publicBatchWrapper86_f3044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 71) = a (.wire 2 35) * a (.virt 128) := by
  have c22257 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22258 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22259 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_17
  simp only [← c22257, ← c22258, ← c22259] at e_339_17
  have hr := e_339_17
  linear_combination hr

theorem publicBatchWrapper86_f3045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 75) = a (.wire 2 35) * a (.virt 129) := by
  have c22260 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22261 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22262 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_18
  simp only [← c22260, ← c22261, ← c22262] at e_339_18
  have hr := e_339_18
  linear_combination hr

theorem publicBatchWrapper86_f3046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 79) = a (.wire 2 35) * a (.virt 130) := by
  have c22263 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22264 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22265 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_19
  simp only [← c22263, ← c22264, ← c22265] at e_339_19
  have hr := e_339_19
  linear_combination hr

theorem publicBatchWrapper86_f3047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 3) = a (.wire 2 35) * a (.virt 131) := by
  have c22266 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22267 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22268 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_0
  simp only [← c22266, ← c22267, ← c22268] at e_340_0
  have hr := e_340_0
  linear_combination hr

theorem publicBatchWrapper86_f3048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 7) = a (.wire 2 35) * a (.virt 132) := by
  have c22269 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22270 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22271 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_340_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_1
  simp only [← c22269, ← c22270, ← c22271] at e_340_1
  have hr := e_340_1
  linear_combination hr

theorem publicBatchWrapper86_f3049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 11) = a (.wire 2 35) * a (.virt 133) := by
  have c22272 := (publicBatchWrapper86_copies696 a h).1
  have c22273 := (publicBatchWrapper86_copies696 a h).2.1
  have c22274 := (publicBatchWrapper86_copies696 a h).2.2.1
  have e_340_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_2
  simp only [← c22272, ← c22273, ← c22274] at e_340_2
  have hr := e_340_2
  linear_combination hr

theorem publicBatchWrapper86_f3050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 15) = a (.wire 2 35) * a (.virt 134) := by
  have c22275 := (publicBatchWrapper86_copies696 a h).2.2.2.1
  have c22276 := (publicBatchWrapper86_copies696 a h).2.2.2.2.1
  have c22277 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.1
  have e_340_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_3
  simp only [← c22275, ← c22276, ← c22277] at e_340_3
  have hr := e_340_3
  linear_combination hr

theorem publicBatchWrapper86_f3051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 19) = a (.wire 2 35) * a (.virt 135) := by
  have c22278 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.1
  have c22279 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.1
  have c22280 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.1
  have e_340_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_4
  simp only [← c22278, ← c22279, ← c22280] at e_340_4
  have hr := e_340_4
  linear_combination hr

theorem publicBatchWrapper86_f3052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 23) = a (.wire 2 35) * a (.virt 136) := by
  have c22281 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.1
  have c22282 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22283 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_5
  simp only [← c22281, ← c22282, ← c22283] at e_340_5
  have hr := e_340_5
  linear_combination hr

theorem publicBatchWrapper86_f3053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 27) = a (.wire 2 35) * a (.virt 137) := by
  have c22284 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22285 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22286 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_6
  simp only [← c22284, ← c22285, ← c22286] at e_340_6
  have hr := e_340_6
  linear_combination hr

theorem publicBatchWrapper86_f3054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 31) = a (.wire 2 35) * a (.virt 138) := by
  have c22287 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22288 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22289 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_7
  simp only [← c22287, ← c22288, ← c22289] at e_340_7
  have hr := e_340_7
  linear_combination hr

theorem publicBatchWrapper86_f3055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 35) = a (.wire 2 35) * a (.virt 139) := by
  have c22290 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22291 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22292 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_8
  simp only [← c22290, ← c22291, ← c22292] at e_340_8
  have hr := e_340_8
  linear_combination hr

theorem publicBatchWrapper86_f3056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 39) = a (.wire 2 35) * a (.virt 140) := by
  have c22293 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22294 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22295 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_9
  simp only [← c22293, ← c22294, ← c22295] at e_340_9
  have hr := e_340_9
  linear_combination hr

theorem publicBatchWrapper86_f3057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 43) = a (.wire 2 35) * a (.virt 141) := by
  have c22296 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22297 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22298 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_10
  simp only [← c22296, ← c22297, ← c22298] at e_340_10
  have hr := e_340_10
  linear_combination hr

theorem publicBatchWrapper86_f3058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 47) = a (.wire 2 35) * a (.virt 142) := by
  have c22299 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22300 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22301 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_11
  simp only [← c22299, ← c22300, ← c22301] at e_340_11
  have hr := e_340_11
  linear_combination hr

theorem publicBatchWrapper86_f3059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 51) = a (.wire 2 35) * a (.virt 143) := by
  have c22302 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22303 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22304 := (publicBatchWrapper86_copies697 a h).1
  have e_340_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_12
  simp only [← c22302, ← c22303, ← c22304] at e_340_12
  have hr := e_340_12
  linear_combination hr

theorem publicBatchWrapper86_f3060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 55) = a (.wire 2 35) * a (.virt 144) := by
  have c22305 := (publicBatchWrapper86_copies697 a h).2.1
  have c22306 := (publicBatchWrapper86_copies697 a h).2.2.1
  have c22307 := (publicBatchWrapper86_copies697 a h).2.2.2.1
  have e_340_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_13
  simp only [← c22305, ← c22306, ← c22307] at e_340_13
  have hr := e_340_13
  linear_combination hr

theorem publicBatchWrapper86_f3061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 59) = a (.wire 2 35) * a (.virt 145) := by
  have c22308 := (publicBatchWrapper86_copies697 a h).2.2.2.2.1
  have c22309 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.1
  have c22310 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.1
  have e_340_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_14
  simp only [← c22308, ← c22309, ← c22310] at e_340_14
  have hr := e_340_14
  linear_combination hr

theorem publicBatchWrapper86_f3062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 63) = a (.wire 2 35) * a (.virt 146) := by
  have c22311 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.1
  have c22312 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.1
  have c22313 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.1
  have e_340_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_15
  simp only [← c22311, ← c22312, ← c22313] at e_340_15
  have hr := e_340_15
  linear_combination hr

theorem publicBatchWrapper86_f3063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 67) = a (.wire 2 35) * a (.virt 147) := by
  have c22314 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22315 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22316 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_16
  simp only [← c22314, ← c22315, ← c22316] at e_340_16
  have hr := e_340_16
  linear_combination hr

theorem publicBatchWrapper86_f3064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 71) = a (.wire 2 35) * a (.virt 148) := by
  have c22317 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22318 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22319 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_17
  simp only [← c22317, ← c22318, ← c22319] at e_340_17
  have hr := e_340_17
  linear_combination hr

theorem publicBatchWrapper86_f3065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 75) = a (.wire 2 35) * a (.virt 149) := by
  have c22320 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22321 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22322 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_18
  simp only [← c22320, ← c22321, ← c22322] at e_340_18
  have hr := e_340_18
  linear_combination hr

theorem publicBatchWrapper86_f3066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 79) = a (.wire 2 35) * a (.virt 150) := by
  have c22323 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22324 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22325 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_19
  simp only [← c22323, ← c22324, ← c22325] at e_340_19
  have hr := e_340_19
  linear_combination hr

theorem publicBatchWrapper86_f3067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 3) = a (.wire 2 35) * a (.virt 151) := by
  have c22326 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22327 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22328 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_0
  simp only [← c22326, ← c22327, ← c22328] at e_341_0
  have hr := e_341_0
  linear_combination hr

theorem publicBatchWrapper86_f3068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 7) = a (.wire 2 35) * a (.virt 152) := by
  have c22329 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22330 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22331 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_1
  simp only [← c22329, ← c22330, ← c22331] at e_341_1
  have hr := e_341_1
  linear_combination hr

theorem publicBatchWrapper86_f3069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 11) = a (.wire 2 35) * a (.virt 153) := by
  have c22332 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22333 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22334 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_2
  simp only [← c22332, ← c22333, ← c22334] at e_341_2
  have hr := e_341_2
  linear_combination hr

theorem publicBatchWrapper86_f3070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 15) = a (.wire 2 35) * a (.virt 154) := by
  have c22335 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22336 := (publicBatchWrapper86_copies698 a h).1
  have c22337 := (publicBatchWrapper86_copies698 a h).2.1
  have e_341_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_3
  simp only [← c22335, ← c22336, ← c22337] at e_341_3
  have hr := e_341_3
  linear_combination hr

theorem publicBatchWrapper86_f3071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 19) = a (.wire 2 35) * a (.virt 155) := by
  have c22338 := (publicBatchWrapper86_copies698 a h).2.2.1
  have c22339 := (publicBatchWrapper86_copies698 a h).2.2.2.1
  have c22340 := (publicBatchWrapper86_copies698 a h).2.2.2.2.1
  have e_341_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_4
  simp only [← c22338, ← c22339, ← c22340] at e_341_4
  have hr := e_341_4
  linear_combination hr

theorem publicBatchWrapper86_f3072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 23) = a (.wire 2 35) * a (.virt 156) := by
  have c22341 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.1
  have c22342 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.1
  have c22343 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.1
  have e_341_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_5
  simp only [← c22341, ← c22342, ← c22343] at e_341_5
  have hr := e_341_5
  linear_combination hr

theorem publicBatchWrapper86_f3073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 27) = a (.wire 2 35) * a (.virt 157) := by
  have c22344 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.1
  have c22345 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.1
  have c22346 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_341_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_6
  simp only [← c22344, ← c22345, ← c22346] at e_341_6
  have hr := e_341_6
  linear_combination hr

theorem publicBatchWrapper86_f3074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 31) = a (.wire 2 35) * a (.virt 158) := by
  have c22347 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22348 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22349 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_7
  simp only [← c22347, ← c22348, ← c22349] at e_341_7
  have hr := e_341_7
  linear_combination hr

theorem publicBatchWrapper86_f3075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 35) = a (.wire 2 35) * a (.virt 159) := by
  have c22350 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22351 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22352 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_8
  simp only [← c22350, ← c22351, ← c22352] at e_341_8
  have hr := e_341_8
  linear_combination hr

theorem publicBatchWrapper86_f3076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 39) = a (.wire 2 35) * a (.virt 160) := by
  have c22353 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22354 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22355 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_9
  simp only [← c22353, ← c22354, ← c22355] at e_341_9
  have hr := e_341_9
  linear_combination hr

theorem publicBatchWrapper86_f3077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 43) = a (.wire 2 35) * a (.virt 161) := by
  have c22356 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22357 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22358 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_10
  simp only [← c22356, ← c22357, ← c22358] at e_341_10
  have hr := e_341_10
  linear_combination hr

theorem publicBatchWrapper86_f3078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 47) = a (.wire 2 35) * a (.virt 162) := by
  have c22359 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22360 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22361 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_11
  simp only [← c22359, ← c22360, ← c22361] at e_341_11
  have hr := e_341_11
  linear_combination hr

theorem publicBatchWrapper86_f3079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 51) = a (.wire 2 35) * a (.virt 163) := by
  have c22362 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22363 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22364 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_12
  simp only [← c22362, ← c22363, ← c22364] at e_341_12
  have hr := e_341_12
  linear_combination hr

theorem publicBatchWrapper86_f3080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 55) = a (.wire 2 35) * a (.virt 164) := by
  have c22365 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22366 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22367 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_341_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_13
  simp only [← c22365, ← c22366, ← c22367] at e_341_13
  have hr := e_341_13
  linear_combination hr

theorem publicBatchWrapper86_f3081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 59) = a (.wire 2 35) * a (.virt 165) := by
  have c22368 := (publicBatchWrapper86_copies699 a h).1
  have c22369 := (publicBatchWrapper86_copies699 a h).2.1
  have c22370 := (publicBatchWrapper86_copies699 a h).2.2.1
  have e_341_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_14
  simp only [← c22368, ← c22369, ← c22370] at e_341_14
  have hr := e_341_14
  linear_combination hr

theorem publicBatchWrapper86_f3082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 63) = a (.wire 2 35) * a (.virt 166) := by
  have c22371 := (publicBatchWrapper86_copies699 a h).2.2.2.1
  have c22372 := (publicBatchWrapper86_copies699 a h).2.2.2.2.1
  have c22373 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.1
  have e_341_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_15
  simp only [← c22371, ← c22372, ← c22373] at e_341_15
  have hr := e_341_15
  linear_combination hr

theorem publicBatchWrapper86_f3083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 67) = a (.wire 2 35) * a (.virt 167) := by
  have c22374 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.1
  have c22375 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.1
  have c22376 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.1
  have e_341_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_16
  simp only [← c22374, ← c22375, ← c22376] at e_341_16
  have hr := e_341_16
  linear_combination hr

theorem publicBatchWrapper86_f3084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 71) = a (.wire 2 71) * a (.virt 210) := by
  have c22377 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.1
  have c22378 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22379 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_17
  simp only [← c22377, ← c22378, ← c22379] at e_341_17
  have hr := e_341_17
  linear_combination hr

theorem publicBatchWrapper86_f3085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 75) = a (.wire 2 71) * a (.virt 211) := by
  have c22380 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22381 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22382 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_18
  simp only [← c22380, ← c22381, ← c22382] at e_341_18
  have hr := e_341_18
  linear_combination hr

theorem publicBatchWrapper86_f3086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 79) = a (.wire 2 71) * a (.virt 212) := by
  have c22383 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22384 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22385 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_19
  simp only [← c22383, ← c22384, ← c22385] at e_341_19
  have hr := e_341_19
  linear_combination hr

theorem publicBatchWrapper86_f3087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 3) = a (.wire 2 71) * a (.virt 213) := by
  have c22386 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22387 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22388 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_0
  simp only [← c22386, ← c22387, ← c22388] at e_342_0
  have hr := e_342_0
  linear_combination hr

theorem publicBatchWrapper86_f3088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 7) = a (.wire 2 71) * a (.virt 214) := by
  have c22389 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22390 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22391 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_1
  simp only [← c22389, ← c22390, ← c22391] at e_342_1
  have hr := e_342_1
  linear_combination hr

theorem publicBatchWrapper86_f3089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 11) = a (.wire 2 71) * a (.virt 215) := by
  have c22392 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22393 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22394 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_2
  simp only [← c22392, ← c22393, ← c22394] at e_342_2
  have hr := e_342_2
  linear_combination hr

theorem publicBatchWrapper86_f3090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 15) = a (.wire 2 71) * a (.virt 216) := by
  have c22395 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22396 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22397 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_3
  simp only [← c22395, ← c22396, ← c22397] at e_342_3
  have hr := e_342_3
  linear_combination hr

theorem publicBatchWrapper86_f3091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 19) = a (.wire 2 71) * a (.virt 217) := by
  have c22398 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22399 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22400 := (publicBatchWrapper86_copies700 a h).1
  have e_342_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_4
  simp only [← c22398, ← c22399, ← c22400] at e_342_4
  have hr := e_342_4
  linear_combination hr

theorem publicBatchWrapper86_f3092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 23) = a (.wire 2 71) * a (.virt 218) := by
  have c22401 := (publicBatchWrapper86_copies700 a h).2.1
  have c22402 := (publicBatchWrapper86_copies700 a h).2.2.1
  have c22403 := (publicBatchWrapper86_copies700 a h).2.2.2.1
  have e_342_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_5
  simp only [← c22401, ← c22402, ← c22403] at e_342_5
  have hr := e_342_5
  linear_combination hr

theorem publicBatchWrapper86_f3093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 27) = a (.wire 2 71) * a (.virt 219) := by
  have c22404 := (publicBatchWrapper86_copies700 a h).2.2.2.2.1
  have c22405 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.1
  have c22406 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.1
  have e_342_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_6
  simp only [← c22404, ← c22405, ← c22406] at e_342_6
  have hr := e_342_6
  linear_combination hr

theorem publicBatchWrapper86_f3094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 31) = a (.wire 2 71) * a (.virt 220) := by
  have c22407 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.1
  have c22408 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.1
  have c22409 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.1
  have e_342_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_7
  simp only [← c22407, ← c22408, ← c22409] at e_342_7
  have hr := e_342_7
  linear_combination hr

theorem publicBatchWrapper86_f3095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 35) = a (.wire 2 71) * a (.virt 221) := by
  have c22410 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22411 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22412 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_8
  simp only [← c22410, ← c22411, ← c22412] at e_342_8
  have hr := e_342_8
  linear_combination hr

theorem publicBatchWrapper86_f3096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 39) = a (.wire 2 71) * a (.virt 222) := by
  have c22413 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22414 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22415 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_9
  simp only [← c22413, ← c22414, ← c22415] at e_342_9
  have hr := e_342_9
  linear_combination hr

theorem publicBatchWrapper86_f3097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 43) = a (.wire 2 71) * a (.virt 223) := by
  have c22416 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22417 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22418 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_10
  simp only [← c22416, ← c22417, ← c22418] at e_342_10
  have hr := e_342_10
  linear_combination hr

theorem publicBatchWrapper86_f3098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 47) = a (.wire 2 71) * a (.virt 224) := by
  have c22419 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22420 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22421 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_11
  simp only [← c22419, ← c22420, ← c22421] at e_342_11
  have hr := e_342_11
  linear_combination hr

theorem publicBatchWrapper86_f3099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 51) = a (.wire 2 71) * a (.virt 225) := by
  have c22422 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22423 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22424 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_12
  simp only [← c22422, ← c22423, ← c22424] at e_342_12
  have hr := e_342_12
  linear_combination hr

theorem publicBatchWrapper86_f3100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 55) = a (.wire 2 71) * a (.virt 226) := by
  have c22425 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22426 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22427 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_13
  simp only [← c22425, ← c22426, ← c22427] at e_342_13
  have hr := e_342_13
  linear_combination hr

theorem publicBatchWrapper86_f3101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 59) = a (.wire 2 71) * a (.virt 227) := by
  have c22428 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22429 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22430 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_14
  simp only [← c22428, ← c22429, ← c22430] at e_342_14
  have hr := e_342_14
  linear_combination hr

theorem publicBatchWrapper86_f3102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 63) = a (.wire 2 71) * a (.virt 228) := by
  have c22431 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22432 := (publicBatchWrapper86_copies701 a h).1
  have c22433 := (publicBatchWrapper86_copies701 a h).2.1
  have e_342_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_15
  simp only [← c22431, ← c22432, ← c22433] at e_342_15
  have hr := e_342_15
  linear_combination hr

theorem publicBatchWrapper86_f3103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 67) = a (.wire 2 71) * a (.virt 229) := by
  have c22434 := (publicBatchWrapper86_copies701 a h).2.2.1
  have c22435 := (publicBatchWrapper86_copies701 a h).2.2.2.1
  have c22436 := (publicBatchWrapper86_copies701 a h).2.2.2.2.1
  have e_342_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_16
  simp only [← c22434, ← c22435, ← c22436] at e_342_16
  have hr := e_342_16
  linear_combination hr

theorem publicBatchWrapper86_f3104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 71) = a (.wire 2 71) * a (.virt 230) := by
  have c22437 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.1
  have c22438 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.1
  have c22439 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.1
  have e_342_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_17
  simp only [← c22437, ← c22438, ← c22439] at e_342_17
  have hr := e_342_17
  linear_combination hr

theorem publicBatchWrapper86_f3105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 75) = a (.wire 2 71) * a (.virt 231) := by
  have c22440 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.1
  have c22441 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.1
  have c22442 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_342_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_18
  simp only [← c22440, ← c22441, ← c22442] at e_342_18
  have hr := e_342_18
  linear_combination hr

theorem publicBatchWrapper86_f3106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 79) = a (.wire 2 71) * a (.virt 232) := by
  have c22443 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22444 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22445 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_19
  simp only [← c22443, ← c22444, ← c22445] at e_342_19
  have hr := e_342_19
  linear_combination hr

theorem publicBatchWrapper86_f3107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 3) = a (.wire 2 71) * a (.virt 233) := by
  have c22446 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22447 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22448 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_0
  simp only [← c22446, ← c22447, ← c22448] at e_343_0
  have hr := e_343_0
  linear_combination hr

theorem publicBatchWrapper86_f3108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 7) = a (.wire 2 71) * a (.virt 234) := by
  have c22449 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22450 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22451 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_1
  simp only [← c22449, ← c22450, ← c22451] at e_343_1
  have hr := e_343_1
  linear_combination hr

theorem publicBatchWrapper86_f3109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 11) = a (.wire 2 71) * a (.virt 235) := by
  have c22452 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22453 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22454 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_2
  simp only [← c22452, ← c22453, ← c22454] at e_343_2
  have hr := e_343_2
  linear_combination hr

theorem publicBatchWrapper86_f3110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 15) = a (.wire 2 71) * a (.virt 236) := by
  have c22455 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22456 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22457 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_3
  simp only [← c22455, ← c22456, ← c22457] at e_343_3
  have hr := e_343_3
  linear_combination hr

theorem publicBatchWrapper86_f3111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 19) = a (.wire 2 71) * a (.virt 237) := by
  have c22458 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22459 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22460 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_4
  simp only [← c22458, ← c22459, ← c22460] at e_343_4
  have hr := e_343_4
  linear_combination hr

theorem publicBatchWrapper86_f3112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 23) = a (.wire 2 71) * a (.virt 238) := by
  have c22461 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22462 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22463 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_343_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_5
  simp only [← c22461, ← c22462, ← c22463] at e_343_5
  have hr := e_343_5
  linear_combination hr

theorem publicBatchWrapper86_f3113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 27) = a (.wire 2 71) * a (.virt 239) := by
  have c22464 := (publicBatchWrapper86_copies702 a h).1
  have c22465 := (publicBatchWrapper86_copies702 a h).2.1
  have c22466 := (publicBatchWrapper86_copies702 a h).2.2.1
  have e_343_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_6
  simp only [← c22464, ← c22465, ← c22466] at e_343_6
  have hr := e_343_6
  linear_combination hr

theorem publicBatchWrapper86_f3114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 31) = a (.wire 2 71) * a (.virt 240) := by
  have c22467 := (publicBatchWrapper86_copies702 a h).2.2.2.1
  have c22468 := (publicBatchWrapper86_copies702 a h).2.2.2.2.1
  have c22469 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.1
  have e_343_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_7
  simp only [← c22467, ← c22468, ← c22469] at e_343_7
  have hr := e_343_7
  linear_combination hr

theorem publicBatchWrapper86_f3115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 35) = a (.wire 2 71) * a (.virt 241) := by
  have c22470 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.1
  have c22471 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.1
  have c22472 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.1
  have e_343_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_8
  simp only [← c22470, ← c22471, ← c22472] at e_343_8
  have hr := e_343_8
  linear_combination hr

theorem publicBatchWrapper86_f3116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 39) = a (.wire 2 71) * a (.virt 242) := by
  have c22473 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.1
  have c22474 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22475 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_9
  simp only [← c22473, ← c22474, ← c22475] at e_343_9
  have hr := e_343_9
  linear_combination hr

theorem publicBatchWrapper86_f3117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 43) = a (.wire 2 71) * a (.virt 243) := by
  have c22476 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22477 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22478 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_10
  simp only [← c22476, ← c22477, ← c22478] at e_343_10
  have hr := e_343_10
  linear_combination hr

theorem publicBatchWrapper86_f3118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 47) = a (.wire 2 71) * a (.virt 244) := by
  have c22479 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22480 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22481 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_11
  simp only [← c22479, ← c22480, ← c22481] at e_343_11
  have hr := e_343_11
  linear_combination hr

theorem publicBatchWrapper86_f3119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 51) = a (.wire 2 71) * a (.virt 245) := by
  have c22482 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22483 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22484 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_12
  simp only [← c22482, ← c22483, ← c22484] at e_343_12
  have hr := e_343_12
  linear_combination hr

theorem publicBatchWrapper86_f3120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 55) = a (.wire 2 71) * a (.virt 246) := by
  have c22485 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22486 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22487 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_13
  simp only [← c22485, ← c22486, ← c22487] at e_343_13
  have hr := e_343_13
  linear_combination hr

theorem publicBatchWrapper86_f3121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 59) = a (.wire 2 71) * a (.virt 247) := by
  have c22488 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22489 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22490 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_14
  simp only [← c22488, ← c22489, ← c22490] at e_343_14
  have hr := e_343_14
  linear_combination hr

theorem publicBatchWrapper86_f3122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 63) = a (.wire 2 71) * a (.virt 248) := by
  have c22491 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22492 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22493 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_15
  simp only [← c22491, ← c22492, ← c22493] at e_343_15
  have hr := e_343_15
  linear_combination hr

theorem publicBatchWrapper86_f3123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 67) = a (.wire 2 71) * a (.virt 249) := by
  have c22494 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22495 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22496 := (publicBatchWrapper86_copies703 a h).1
  have e_343_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_16
  simp only [← c22494, ← c22495, ← c22496] at e_343_16
  have hr := e_343_16
  linear_combination hr

theorem publicBatchWrapper86_f3124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 71) = a (.wire 2 71) * a (.virt 250) := by
  have c22497 := (publicBatchWrapper86_copies703 a h).2.1
  have c22498 := (publicBatchWrapper86_copies703 a h).2.2.1
  have c22499 := (publicBatchWrapper86_copies703 a h).2.2.2.1
  have e_343_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_17
  simp only [← c22497, ← c22498, ← c22499] at e_343_17
  have hr := e_343_17
  linear_combination hr

theorem publicBatchWrapper86_f3125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 75) = a (.wire 2 71) * a (.virt 251) := by
  have c22500 := (publicBatchWrapper86_copies703 a h).2.2.2.2.1
  have c22501 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.1
  have c22502 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.1
  have e_343_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_18
  simp only [← c22500, ← c22501, ← c22502] at e_343_18
  have hr := e_343_18
  linear_combination hr

theorem publicBatchWrapper86_f3126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 79) = a (.wire 2 71) * a (.virt 252) := by
  have c22503 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.1
  have c22504 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.1
  have c22505 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.1
  have e_343_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_19
  simp only [← c22503, ← c22504, ← c22505] at e_343_19
  have hr := e_343_19
  linear_combination hr

theorem publicBatchWrapper86_f3127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 3) = a (.wire 2 71) * a (.virt 253) := by
  have c22506 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22507 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22508 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_0
  simp only [← c22506, ← c22507, ← c22508] at e_344_0
  have hr := e_344_0
  linear_combination hr

theorem publicBatchWrapper86_f3128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 7) = a (.wire 2 71) * a (.virt 254) := by
  have c22509 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22510 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22511 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_1
  simp only [← c22509, ← c22510, ← c22511] at e_344_1
  have hr := e_344_1
  linear_combination hr

theorem publicBatchWrapper86_f3129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 11) = a (.wire 2 71) * a (.virt 255) := by
  have c22512 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22513 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22514 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_2
  simp only [← c22512, ← c22513, ← c22514] at e_344_2
  have hr := e_344_2
  linear_combination hr

theorem publicBatchWrapper86_f3130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 15) = a (.wire 2 71) * a (.virt 256) := by
  have c22515 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22516 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22517 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_3
  simp only [← c22515, ← c22516, ← c22517] at e_344_3
  have hr := e_344_3
  linear_combination hr

theorem publicBatchWrapper86_f3131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 19) = a (.wire 2 71) * a (.virt 257) := by
  have c22518 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22519 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22520 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_4
  simp only [← c22518, ← c22519, ← c22520] at e_344_4
  have hr := e_344_4
  linear_combination hr

theorem publicBatchWrapper86_f3132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 23) = a (.wire 2 71) * a (.virt 258) := by
  have c22521 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22522 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22523 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_5
  simp only [← c22521, ← c22522, ← c22523] at e_344_5
  have hr := e_344_5
  linear_combination hr

theorem publicBatchWrapper86_f3133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 27) = a (.wire 2 71) * a (.virt 259) := by
  have c22524 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22525 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22526 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_6
  simp only [← c22524, ← c22525, ← c22526] at e_344_6
  have hr := e_344_6
  linear_combination hr

theorem publicBatchWrapper86_f3134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 31) = a (.wire 2 71) * a (.virt 260) := by
  have c22527 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22528 := (publicBatchWrapper86_copies704 a h).1
  have c22529 := (publicBatchWrapper86_copies704 a h).2.1
  have e_344_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_7
  simp only [← c22527, ← c22528, ← c22529] at e_344_7
  have hr := e_344_7
  linear_combination hr

theorem publicBatchWrapper86_f3135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 35) = a (.wire 2 71) * a (.virt 261) := by
  have c22530 := (publicBatchWrapper86_copies704 a h).2.2.1
  have c22531 := (publicBatchWrapper86_copies704 a h).2.2.2.1
  have c22532 := (publicBatchWrapper86_copies704 a h).2.2.2.2.1
  have e_344_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_8
  simp only [← c22530, ← c22531, ← c22532] at e_344_8
  have hr := e_344_8
  linear_combination hr

theorem publicBatchWrapper86_f3136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 39) = a (.wire 2 71) * a (.virt 262) := by
  have c22533 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.1
  have c22534 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.1
  have c22535 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.1
  have e_344_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_9
  simp only [← c22533, ← c22534, ← c22535] at e_344_9
  have hr := e_344_9
  linear_combination hr

theorem publicBatchWrapper86_f3137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 43) = a (.wire 2 71) * a (.virt 263) := by
  have c22536 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.1
  have c22537 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.1
  have c22538 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_344_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_10
  simp only [← c22536, ← c22537, ← c22538] at e_344_10
  have hr := e_344_10
  linear_combination hr

theorem publicBatchWrapper86_f3138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 47) = a (.wire 2 71) * a (.virt 264) := by
  have c22539 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22540 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22541 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_11
  simp only [← c22539, ← c22540, ← c22541] at e_344_11
  have hr := e_344_11
  linear_combination hr

theorem publicBatchWrapper86_f3139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 51) = a (.wire 2 71) * a (.virt 265) := by
  have c22542 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22543 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22544 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_12
  simp only [← c22542, ← c22543, ← c22544] at e_344_12
  have hr := e_344_12
  linear_combination hr

theorem publicBatchWrapper86_f3140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 55) = a (.wire 2 71) * a (.virt 266) := by
  have c22545 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22546 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22547 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_13
  simp only [← c22545, ← c22546, ← c22547] at e_344_13
  have hr := e_344_13
  linear_combination hr

theorem publicBatchWrapper86_f3141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 59) = a (.wire 2 71) * a (.virt 267) := by
  have c22548 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22549 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22550 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_14
  simp only [← c22548, ← c22549, ← c22550] at e_344_14
  have hr := e_344_14
  linear_combination hr

theorem publicBatchWrapper86_f3142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 63) = a (.wire 2 71) * a (.virt 268) := by
  have c22551 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22552 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22553 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_15
  simp only [← c22551, ← c22552, ← c22553] at e_344_15
  have hr := e_344_15
  linear_combination hr

theorem publicBatchWrapper86_f3143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 67) = a (.wire 2 71) * a (.virt 269) := by
  have c22554 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22555 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22556 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_16
  simp only [← c22554, ← c22555, ← c22556] at e_344_16
  have hr := e_344_16
  linear_combination hr

theorem publicBatchWrapper86_f3144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 71) = a (.wire 2 71) * a (.virt 270) := by
  have c22557 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22558 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22559 := (publicBatchWrapper86_copies704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_344_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_17
  simp only [← c22557, ← c22558, ← c22559] at e_344_17
  have hr := e_344_17
  linear_combination hr

theorem publicBatchWrapper86_f3145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 75) = a (.wire 2 71) * a (.virt 271) := by
  have c22560 := (publicBatchWrapper86_copies705 a h).1
  have c22561 := (publicBatchWrapper86_copies705 a h).2.1
  have c22562 := (publicBatchWrapper86_copies705 a h).2.2.1
  have e_344_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_18
  simp only [← c22560, ← c22561, ← c22562] at e_344_18
  have hr := e_344_18
  linear_combination hr

theorem publicBatchWrapper86_f3146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 79) = a (.wire 2 71) * a (.virt 272) := by
  have c22563 := (publicBatchWrapper86_copies705 a h).2.2.2.1
  have c22564 := (publicBatchWrapper86_copies705 a h).2.2.2.2.1
  have c22565 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.1
  have e_344_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_19
  simp only [← c22563, ← c22564, ← c22565] at e_344_19
  have hr := e_344_19
  linear_combination hr

theorem publicBatchWrapper86_f3147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 3) = a (.wire 2 71) * a (.virt 273) := by
  have c22566 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.1
  have c22567 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.1
  have c22568 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.1
  have e_345_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_0
  simp only [← c22566, ← c22567, ← c22568] at e_345_0
  have hr := e_345_0
  linear_combination hr

theorem publicBatchWrapper86_f3148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 7) = a (.wire 2 71) * a (.virt 274) := by
  have c22569 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.1
  have c22570 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22571 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_1
  simp only [← c22569, ← c22570, ← c22571] at e_345_1
  have hr := e_345_1
  linear_combination hr

theorem publicBatchWrapper86_f3149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 11) = a (.wire 2 71) * a (.virt 275) := by
  have c22572 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22573 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22574 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_2
  simp only [← c22572, ← c22573, ← c22574] at e_345_2
  have hr := e_345_2
  linear_combination hr

theorem publicBatchWrapper86_f3150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 15) = a (.wire 2 71) * a (.virt 276) := by
  have c22575 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22576 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22577 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_3
  simp only [← c22575, ← c22576, ← c22577] at e_345_3
  have hr := e_345_3
  linear_combination hr

theorem publicBatchWrapper86_f3151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 19) = a (.wire 2 71) * a (.virt 277) := by
  have c22578 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22579 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22580 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_4
  simp only [← c22578, ← c22579, ← c22580] at e_345_4
  have hr := e_345_4
  linear_combination hr

theorem publicBatchWrapper86_f3152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 23) = a (.wire 2 71) * a (.virt 278) := by
  have c22581 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22582 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22583 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_5
  simp only [← c22581, ← c22582, ← c22583] at e_345_5
  have hr := e_345_5
  linear_combination hr

theorem publicBatchWrapper86_f3153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 27) = a (.wire 2 71) * a (.virt 279) := by
  have c22584 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22585 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22586 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_6
  simp only [← c22584, ← c22585, ← c22586] at e_345_6
  have hr := e_345_6
  linear_combination hr

theorem publicBatchWrapper86_f3154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 31) = a (.wire 2 71) * a (.virt 280) := by
  have c22587 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22588 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22589 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_7
  simp only [← c22587, ← c22588, ← c22589] at e_345_7
  have hr := e_345_7
  linear_combination hr

theorem publicBatchWrapper86_f3155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 35) = a (.wire 2 71) * a (.virt 281) := by
  have c22590 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22591 := (publicBatchWrapper86_copies705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22592 := (publicBatchWrapper86_copies706 a h).1
  have e_345_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_8
  simp only [← c22590, ← c22591, ← c22592] at e_345_8
  have hr := e_345_8
  linear_combination hr

theorem publicBatchWrapper86_f3156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 39) = a (.wire 2 71) * a (.virt 282) := by
  have c22593 := (publicBatchWrapper86_copies706 a h).2.1
  have c22594 := (publicBatchWrapper86_copies706 a h).2.2.1
  have c22595 := (publicBatchWrapper86_copies706 a h).2.2.2.1
  have e_345_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_9
  simp only [← c22593, ← c22594, ← c22595] at e_345_9
  have hr := e_345_9
  linear_combination hr

theorem publicBatchWrapper86_f3157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 43) = a (.wire 2 71) * a (.virt 283) := by
  have c22596 := (publicBatchWrapper86_copies706 a h).2.2.2.2.1
  have c22597 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.1
  have c22598 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.1
  have e_345_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_10
  simp only [← c22596, ← c22597, ← c22598] at e_345_10
  have hr := e_345_10
  linear_combination hr

theorem publicBatchWrapper86_f3158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 47) = a (.wire 2 71) * a (.virt 284) := by
  have c22599 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.1
  have c22600 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.1
  have c22601 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.1
  have e_345_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_11
  simp only [← c22599, ← c22600, ← c22601] at e_345_11
  have hr := e_345_11
  linear_combination hr

theorem publicBatchWrapper86_f3159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 51) = a (.wire 2 71) * a (.virt 285) := by
  have c22602 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22603 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22604 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_12
  simp only [← c22602, ← c22603, ← c22604] at e_345_12
  have hr := e_345_12
  linear_combination hr

theorem publicBatchWrapper86_f3160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 55) = a (.wire 2 71) * a (.virt 286) := by
  have c22605 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22606 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22607 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_13
  simp only [← c22605, ← c22606, ← c22607] at e_345_13
  have hr := e_345_13
  linear_combination hr

theorem publicBatchWrapper86_f3161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 59) = a (.wire 2 71) * a (.virt 287) := by
  have c22608 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22609 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22610 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_14
  simp only [← c22608, ← c22609, ← c22610] at e_345_14
  have hr := e_345_14
  linear_combination hr

theorem publicBatchWrapper86_f3162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 63) = a (.wire 2 71) * a (.virt 288) := by
  have c22611 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22612 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22613 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_15
  simp only [← c22611, ← c22612, ← c22613] at e_345_15
  have hr := e_345_15
  linear_combination hr

theorem publicBatchWrapper86_f3163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 67) = a (.wire 2 71) * a (.virt 289) := by
  have c22614 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22615 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22616 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_16
  simp only [← c22614, ← c22615, ← c22616] at e_345_16
  have hr := e_345_16
  linear_combination hr

theorem publicBatchWrapper86_f3164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 71) = a (.wire 2 71) * a (.virt 290) := by
  have c22617 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22618 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22619 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_17
  simp only [← c22617, ← c22618, ← c22619] at e_345_17
  have hr := e_345_17
  linear_combination hr

theorem publicBatchWrapper86_f3165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 75) = a (.wire 2 71) * a (.virt 291) := by
  have c22620 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22621 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22622 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_18
  simp only [← c22620, ← c22621, ← c22622] at e_345_18
  have hr := e_345_18
  linear_combination hr

theorem publicBatchWrapper86_f3166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 79) = a (.wire 2 71) * a (.virt 292) := by
  have c22623 := (publicBatchWrapper86_copies706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22624 := (publicBatchWrapper86_copies707 a h).1
  have c22625 := (publicBatchWrapper86_copies707 a h).2.1
  have e_345_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_19
  simp only [← c22623, ← c22624, ← c22625] at e_345_19
  have hr := e_345_19
  linear_combination hr

theorem publicBatchWrapper86_f3167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 3) = a (.wire 2 71) * a (.virt 293) := by
  have c22626 := (publicBatchWrapper86_copies707 a h).2.2.1
  have c22627 := (publicBatchWrapper86_copies707 a h).2.2.2.1
  have c22628 := (publicBatchWrapper86_copies707 a h).2.2.2.2.1
  have e_346_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_0
  simp only [← c22626, ← c22627, ← c22628] at e_346_0
  have hr := e_346_0
  linear_combination hr

theorem publicBatchWrapper86_f3168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 7) = a (.wire 2 71) * a (.virt 294) := by
  have c22629 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.1
  have c22630 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.1
  have c22631 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.1
  have e_346_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_1
  simp only [← c22629, ← c22630, ← c22631] at e_346_1
  have hr := e_346_1
  linear_combination hr

theorem publicBatchWrapper86_f3169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 11) = a (.wire 2 71) * a (.virt 295) := by
  have c22632 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.1
  have c22633 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.1
  have c22634 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_346_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_2
  simp only [← c22632, ← c22633, ← c22634] at e_346_2
  have hr := e_346_2
  linear_combination hr

theorem publicBatchWrapper86_f3170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 15) = a (.wire 2 71) * a (.virt 296) := by
  have c22635 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22636 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22637 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_3
  simp only [← c22635, ← c22636, ← c22637] at e_346_3
  have hr := e_346_3
  linear_combination hr

theorem publicBatchWrapper86_f3171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 19) = a (.wire 2 71) * a (.virt 297) := by
  have c22638 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22639 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22640 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_4
  simp only [← c22638, ← c22639, ← c22640] at e_346_4
  have hr := e_346_4
  linear_combination hr

theorem publicBatchWrapper86_f3172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 23) = a (.wire 2 71) * a (.virt 298) := by
  have c22641 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22642 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22643 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_5
  simp only [← c22641, ← c22642, ← c22643] at e_346_5
  have hr := e_346_5
  linear_combination hr

theorem publicBatchWrapper86_f3173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 27) = a (.wire 2 71) * a (.virt 299) := by
  have c22644 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22645 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22646 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_6
  simp only [← c22644, ← c22645, ← c22646] at e_346_6
  have hr := e_346_6
  linear_combination hr

theorem publicBatchWrapper86_f3174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 31) = a (.wire 2 71) * a (.virt 300) := by
  have c22647 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22648 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22649 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_7
  simp only [← c22647, ← c22648, ← c22649] at e_346_7
  have hr := e_346_7
  linear_combination hr

theorem publicBatchWrapper86_f3175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 35) = a (.wire 2 71) * a (.virt 301) := by
  have c22650 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22651 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22652 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_8
  simp only [← c22650, ← c22651, ← c22652] at e_346_8
  have hr := e_346_8
  linear_combination hr

theorem publicBatchWrapper86_f3176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 39) = a (.wire 2 71) * a (.virt 302) := by
  have c22653 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22654 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22655 := (publicBatchWrapper86_copies707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_346_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_9
  simp only [← c22653, ← c22654, ← c22655] at e_346_9
  have hr := e_346_9
  linear_combination hr

theorem publicBatchWrapper86_f3177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 43) = a (.wire 2 71) * a (.virt 303) := by
  have c22656 := (publicBatchWrapper86_copies708 a h).1
  have c22657 := (publicBatchWrapper86_copies708 a h).2.1
  have c22658 := (publicBatchWrapper86_copies708 a h).2.2.1
  have e_346_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_10
  simp only [← c22656, ← c22657, ← c22658] at e_346_10
  have hr := e_346_10
  linear_combination hr

theorem publicBatchWrapper86_f3178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 47) = a (.wire 2 71) * a (.virt 304) := by
  have c22659 := (publicBatchWrapper86_copies708 a h).2.2.2.1
  have c22660 := (publicBatchWrapper86_copies708 a h).2.2.2.2.1
  have c22661 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.1
  have e_346_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_11
  simp only [← c22659, ← c22660, ← c22661] at e_346_11
  have hr := e_346_11
  linear_combination hr

theorem publicBatchWrapper86_f3179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 51) = a (.wire 2 71) * a (.virt 305) := by
  have c22662 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.1
  have c22663 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.1
  have c22664 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.1
  have e_346_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_12
  simp only [← c22662, ← c22663, ← c22664] at e_346_12
  have hr := e_346_12
  linear_combination hr

theorem publicBatchWrapper86_f3180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 55) = a (.wire 2 71) * a (.virt 306) := by
  have c22665 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.1
  have c22666 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22667 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_13
  simp only [← c22665, ← c22666, ← c22667] at e_346_13
  have hr := e_346_13
  linear_combination hr

theorem publicBatchWrapper86_f3181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 59) = a (.wire 2 71) * a (.virt 307) := by
  have c22668 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22669 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22670 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_14
  simp only [← c22668, ← c22669, ← c22670] at e_346_14
  have hr := e_346_14
  linear_combination hr

theorem publicBatchWrapper86_f3182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 63) = a (.wire 2 71) * a (.virt 308) := by
  have c22671 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22672 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22673 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_15
  simp only [← c22671, ← c22672, ← c22673] at e_346_15
  have hr := e_346_15
  linear_combination hr

theorem publicBatchWrapper86_f3183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 67) = a (.wire 2 71) * a (.virt 309) := by
  have c22674 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22675 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22676 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_16
  simp only [← c22674, ← c22675, ← c22676] at e_346_16
  have hr := e_346_16
  linear_combination hr

theorem publicBatchWrapper86_f3184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 71) = a (.wire 2 71) * a (.virt 310) := by
  have c22677 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22678 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22679 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_17
  simp only [← c22677, ← c22678, ← c22679] at e_346_17
  have hr := e_346_17
  linear_combination hr

theorem publicBatchWrapper86_f3185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 75) = a (.wire 2 71) * a (.virt 311) := by
  have c22680 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22681 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22682 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_18
  simp only [← c22680, ← c22681, ← c22682] at e_346_18
  have hr := e_346_18
  linear_combination hr

theorem publicBatchWrapper86_f3186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 79) = a (.wire 2 71) * a (.virt 312) := by
  have c22683 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22684 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22685 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_19
  simp only [← c22683, ← c22684, ← c22685] at e_346_19
  have hr := e_346_19
  linear_combination hr

theorem publicBatchWrapper86_f3187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 3) = a (.wire 2 71) * a (.virt 313) := by
  have c22686 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22687 := (publicBatchWrapper86_copies708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22688 := (publicBatchWrapper86_copies709 a h).1
  have e_347_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_0
  simp only [← c22686, ← c22687, ← c22688] at e_347_0
  have hr := e_347_0
  linear_combination hr

theorem publicBatchWrapper86_f3188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 7) = a (.wire 2 71) * a (.virt 314) := by
  have c22689 := (publicBatchWrapper86_copies709 a h).2.1
  have c22690 := (publicBatchWrapper86_copies709 a h).2.2.1
  have c22691 := (publicBatchWrapper86_copies709 a h).2.2.2.1
  have e_347_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_1
  simp only [← c22689, ← c22690, ← c22691] at e_347_1
  have hr := e_347_1
  linear_combination hr

theorem publicBatchWrapper86_f3189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 11) = a (.wire 2 71) * a (.virt 315) := by
  have c22692 := (publicBatchWrapper86_copies709 a h).2.2.2.2.1
  have c22693 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.1
  have c22694 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.1
  have e_347_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_2
  simp only [← c22692, ← c22693, ← c22694] at e_347_2
  have hr := e_347_2
  linear_combination hr

theorem publicBatchWrapper86_f3190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 15) = a (.wire 2 71) * a (.virt 316) := by
  have c22695 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.1
  have c22696 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.1
  have c22697 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.1
  have e_347_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_3
  simp only [← c22695, ← c22696, ← c22697] at e_347_3
  have hr := e_347_3
  linear_combination hr

theorem publicBatchWrapper86_f3191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 19) = a (.wire 2 71) * a (.virt 317) := by
  have c22698 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22699 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22700 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_4
  simp only [← c22698, ← c22699, ← c22700] at e_347_4
  have hr := e_347_4
  linear_combination hr

theorem publicBatchWrapper86_f3192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 23) = a (.wire 2 71) * a (.virt 318) := by
  have c22701 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22702 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22703 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_5
  simp only [← c22701, ← c22702, ← c22703] at e_347_5
  have hr := e_347_5
  linear_combination hr

theorem publicBatchWrapper86_f3193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 27) = a (.wire 2 71) * a (.virt 319) := by
  have c22704 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22705 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22706 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_6
  simp only [← c22704, ← c22705, ← c22706] at e_347_6
  have hr := e_347_6
  linear_combination hr

theorem publicBatchWrapper86_f3194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 31) = a (.wire 2 71) * a (.virt 320) := by
  have c22707 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22708 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22709 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_7
  simp only [← c22707, ← c22708, ← c22709] at e_347_7
  have hr := e_347_7
  linear_combination hr

theorem publicBatchWrapper86_f3195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 35) = a (.wire 2 71) * a (.virt 321) := by
  have c22710 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22711 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22712 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_8
  simp only [← c22710, ← c22711, ← c22712] at e_347_8
  have hr := e_347_8
  linear_combination hr

theorem publicBatchWrapper86_f3196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 39) = a (.wire 2 71) * a (.virt 322) := by
  have c22713 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22714 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22715 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_9
  simp only [← c22713, ← c22714, ← c22715] at e_347_9
  have hr := e_347_9
  linear_combination hr

theorem publicBatchWrapper86_f3197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 43) = a (.wire 2 71) * a (.virt 323) := by
  have c22716 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22717 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22718 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_10
  simp only [← c22716, ← c22717, ← c22718] at e_347_10
  have hr := e_347_10
  linear_combination hr

theorem publicBatchWrapper86_f3198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 47) = a (.wire 2 71) * a (.virt 324) := by
  have c22719 := (publicBatchWrapper86_copies709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22720 := (publicBatchWrapper86_copies710 a h).1
  have c22721 := (publicBatchWrapper86_copies710 a h).2.1
  have e_347_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_11
  simp only [← c22719, ← c22720, ← c22721] at e_347_11
  have hr := e_347_11
  linear_combination hr

theorem publicBatchWrapper86_f3199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 51) = a (.wire 2 71) * a (.virt 325) := by
  have c22722 := (publicBatchWrapper86_copies710 a h).2.2.1
  have c22723 := (publicBatchWrapper86_copies710 a h).2.2.2.1
  have c22724 := (publicBatchWrapper86_copies710 a h).2.2.2.2.1
  have e_347_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_12
  simp only [← c22722, ← c22723, ← c22724] at e_347_12
  have hr := e_347_12
  linear_combination hr

theorem publicBatchWrapper86_f3200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 55) = a (.wire 2 71) * a (.virt 326) := by
  have c22725 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.1
  have c22726 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.1
  have c22727 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.1
  have e_347_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_13
  simp only [← c22725, ← c22726, ← c22727] at e_347_13
  have hr := e_347_13
  linear_combination hr

theorem publicBatchWrapper86_f3201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 59) = a (.wire 2 71) * a (.virt 327) := by
  have c22728 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.1
  have c22729 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.1
  have c22730 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_347_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_14
  simp only [← c22728, ← c22729, ← c22730] at e_347_14
  have hr := e_347_14
  linear_combination hr

theorem publicBatchWrapper86_f3202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 63) = a (.wire 2 71) * a (.virt 328) := by
  have c22731 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22732 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22733 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_15
  simp only [← c22731, ← c22732, ← c22733] at e_347_15
  have hr := e_347_15
  linear_combination hr

theorem publicBatchWrapper86_f3203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 67) = a (.wire 2 71) * a (.virt 329) := by
  have c22734 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22735 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22736 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_16
  simp only [← c22734, ← c22735, ← c22736] at e_347_16
  have hr := e_347_16
  linear_combination hr

theorem publicBatchWrapper86_f3204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 71) = a (.wire 2 71) * a (.virt 330) := by
  have c22737 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22738 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22739 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_17
  simp only [← c22737, ← c22738, ← c22739] at e_347_17
  have hr := e_347_17
  linear_combination hr

theorem publicBatchWrapper86_f3205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 75) = a (.wire 2 71) * a (.virt 331) := by
  have c22740 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22741 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22742 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_18
  simp only [← c22740, ← c22741, ← c22742] at e_347_18
  have hr := e_347_18
  linear_combination hr

theorem publicBatchWrapper86_f3206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 79) = a (.wire 2 71) * a (.virt 332) := by
  have c22743 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22744 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22745 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_19
  simp only [← c22743, ← c22744, ← c22745] at e_347_19
  have hr := e_347_19
  linear_combination hr

theorem publicBatchWrapper86_f3207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 3) = a (.wire 2 71) * a (.virt 333) := by
  have c22746 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22747 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22748 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_0
  simp only [← c22746, ← c22747, ← c22748] at e_348_0
  have hr := e_348_0
  linear_combination hr

theorem publicBatchWrapper86_f3208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 7) = a (.wire 2 71) * a (.virt 334) := by
  have c22749 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22750 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22751 := (publicBatchWrapper86_copies710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_348_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_1
  simp only [← c22749, ← c22750, ← c22751] at e_348_1
  have hr := e_348_1
  linear_combination hr

theorem publicBatchWrapper86_f3209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 11) = a (.wire 2 71) * a (.virt 335) := by
  have c22752 := (publicBatchWrapper86_copies711 a h).1
  have c22753 := (publicBatchWrapper86_copies711 a h).2.1
  have c22754 := (publicBatchWrapper86_copies711 a h).2.2.1
  have e_348_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_2
  simp only [← c22752, ← c22753, ← c22754] at e_348_2
  have hr := e_348_2
  linear_combination hr

theorem publicBatchWrapper86_f3210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 15) = a (.wire 2 71) * a (.virt 336) := by
  have c22755 := (publicBatchWrapper86_copies711 a h).2.2.2.1
  have c22756 := (publicBatchWrapper86_copies711 a h).2.2.2.2.1
  have c22757 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.1
  have e_348_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_3
  simp only [← c22755, ← c22756, ← c22757] at e_348_3
  have hr := e_348_3
  linear_combination hr

theorem publicBatchWrapper86_f3211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 19) = a (.wire 2 71) * a (.virt 337) := by
  have c22758 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.1
  have c22759 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.1
  have c22760 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.1
  have e_348_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_4
  simp only [← c22758, ← c22759, ← c22760] at e_348_4
  have hr := e_348_4
  linear_combination hr

theorem publicBatchWrapper86_f3212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 23) = a (.wire 2 71) * a (.virt 338) := by
  have c22761 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.1
  have c22762 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22763 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_5
  simp only [← c22761, ← c22762, ← c22763] at e_348_5
  have hr := e_348_5
  linear_combination hr

theorem publicBatchWrapper86_f3213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 27) = a (.wire 2 71) * a (.virt 339) := by
  have c22764 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22765 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22766 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_6
  simp only [← c22764, ← c22765, ← c22766] at e_348_6
  have hr := e_348_6
  linear_combination hr

theorem publicBatchWrapper86_f3214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 31) = a (.wire 2 71) * a (.virt 340) := by
  have c22767 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22768 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22769 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_7
  simp only [← c22767, ← c22768, ← c22769] at e_348_7
  have hr := e_348_7
  linear_combination hr

theorem publicBatchWrapper86_f3215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 35) = a (.wire 2 71) * a (.virt 341) := by
  have c22770 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22771 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22772 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_8
  simp only [← c22770, ← c22771, ← c22772] at e_348_8
  have hr := e_348_8
  linear_combination hr

theorem publicBatchWrapper86_f3216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 39) = a (.wire 2 71) * a (.virt 342) := by
  have c22773 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22774 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22775 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_9
  simp only [← c22773, ← c22774, ← c22775] at e_348_9
  have hr := e_348_9
  linear_combination hr

theorem publicBatchWrapper86_f3217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 43) = a (.wire 2 71) * a (.virt 343) := by
  have c22776 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22777 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22778 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_10
  simp only [← c22776, ← c22777, ← c22778] at e_348_10
  have hr := e_348_10
  linear_combination hr

theorem publicBatchWrapper86_f3218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 47) = a (.wire 2 71) * a (.virt 344) := by
  have c22779 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22780 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22781 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_11
  simp only [← c22779, ← c22780, ← c22781] at e_348_11
  have hr := e_348_11
  linear_combination hr

theorem publicBatchWrapper86_f3219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 51) = a (.wire 2 71) * a (.virt 345) := by
  have c22782 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22783 := (publicBatchWrapper86_copies711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22784 := (publicBatchWrapper86_copies712 a h).1
  have e_348_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_12
  simp only [← c22782, ← c22783, ← c22784] at e_348_12
  have hr := e_348_12
  linear_combination hr

theorem publicBatchWrapper86_f3220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 55) = a (.wire 2 71) * a (.virt 346) := by
  have c22785 := (publicBatchWrapper86_copies712 a h).2.1
  have c22786 := (publicBatchWrapper86_copies712 a h).2.2.1
  have c22787 := (publicBatchWrapper86_copies712 a h).2.2.2.1
  have e_348_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_13
  simp only [← c22785, ← c22786, ← c22787] at e_348_13
  have hr := e_348_13
  linear_combination hr

theorem publicBatchWrapper86_f3221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 59) = a (.wire 2 71) * a (.virt 347) := by
  have c22788 := (publicBatchWrapper86_copies712 a h).2.2.2.2.1
  have c22789 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.1
  have c22790 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.1
  have e_348_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_14
  simp only [← c22788, ← c22789, ← c22790] at e_348_14
  have hr := e_348_14
  linear_combination hr

theorem publicBatchWrapper86_f3222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 63) = a (.wire 2 71) * a (.virt 348) := by
  have c22791 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.1
  have c22792 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.1
  have c22793 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.1
  have e_348_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_15
  simp only [← c22791, ← c22792, ← c22793] at e_348_15
  have hr := e_348_15
  linear_combination hr

theorem publicBatchWrapper86_f3223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 67) = a (.wire 2 71) * a (.virt 349) := by
  have c22794 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22795 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22796 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_16
  simp only [← c22794, ← c22795, ← c22796] at e_348_16
  have hr := e_348_16
  linear_combination hr

theorem publicBatchWrapper86_f3224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 71) = a (.wire 2 71) * a (.virt 350) := by
  have c22797 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22798 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22799 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_17
  simp only [← c22797, ← c22798, ← c22799] at e_348_17
  have hr := e_348_17
  linear_combination hr

theorem publicBatchWrapper86_f3225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 75) = a (.wire 2 71) * a (.virt 351) := by
  have c22800 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22801 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22802 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_18
  simp only [← c22800, ← c22801, ← c22802] at e_348_18
  have hr := e_348_18
  linear_combination hr

theorem publicBatchWrapper86_f3226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 79) = a (.wire 2 71) * a (.virt 352) := by
  have c22803 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22804 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22805 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_19
  simp only [← c22803, ← c22804, ← c22805] at e_348_19
  have hr := e_348_19
  linear_combination hr

theorem publicBatchWrapper86_f3227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 3) = a (.wire 2 71) * a (.virt 353) := by
  have c22806 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22807 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22808 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_0
  simp only [← c22806, ← c22807, ← c22808] at e_349_0
  have hr := e_349_0
  linear_combination hr

theorem publicBatchWrapper86_f3228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 7) = a (.wire 2 71) * a (.virt 354) := by
  have c22809 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22810 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22811 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_1
  simp only [← c22809, ← c22810, ← c22811] at e_349_1
  have hr := e_349_1
  linear_combination hr

theorem publicBatchWrapper86_f3229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 11) = a (.wire 2 71) * a (.virt 355) := by
  have c22812 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22813 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22814 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_2
  simp only [← c22812, ← c22813, ← c22814] at e_349_2
  have hr := e_349_2
  linear_combination hr

theorem publicBatchWrapper86_f3230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 15) = a (.wire 2 71) * a (.virt 356) := by
  have c22815 := (publicBatchWrapper86_copies712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22816 := (publicBatchWrapper86_copies713 a h).1
  have c22817 := (publicBatchWrapper86_copies713 a h).2.1
  have e_349_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_3
  simp only [← c22815, ← c22816, ← c22817] at e_349_3
  have hr := e_349_3
  linear_combination hr

theorem publicBatchWrapper86_f3231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 19) = a (.wire 2 71) * a (.virt 357) := by
  have c22818 := (publicBatchWrapper86_copies713 a h).2.2.1
  have c22819 := (publicBatchWrapper86_copies713 a h).2.2.2.1
  have c22820 := (publicBatchWrapper86_copies713 a h).2.2.2.2.1
  have e_349_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_4
  simp only [← c22818, ← c22819, ← c22820] at e_349_4
  have hr := e_349_4
  linear_combination hr

theorem publicBatchWrapper86_f3232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 23) = a (.wire 2 71) * a (.virt 358) := by
  have c22821 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.1
  have c22822 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.1
  have c22823 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.1
  have e_349_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_5
  simp only [← c22821, ← c22822, ← c22823] at e_349_5
  have hr := e_349_5
  linear_combination hr

theorem publicBatchWrapper86_f3233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 27) = a (.wire 2 71) * a (.virt 359) := by
  have c22824 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.1
  have c22825 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.1
  have c22826 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_349_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_6
  simp only [← c22824, ← c22825, ← c22826] at e_349_6
  have hr := e_349_6
  linear_combination hr

theorem publicBatchWrapper86_f3234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 31) = a (.wire 2 71) * a (.virt 360) := by
  have c22827 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22828 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22829 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_7
  simp only [← c22827, ← c22828, ← c22829] at e_349_7
  have hr := e_349_7
  linear_combination hr

theorem publicBatchWrapper86_f3235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 35) = a (.wire 2 71) * a (.virt 361) := by
  have c22830 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22831 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22832 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_8
  simp only [← c22830, ← c22831, ← c22832] at e_349_8
  have hr := e_349_8
  linear_combination hr

theorem publicBatchWrapper86_f3236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 39) = a (.wire 2 71) * a (.virt 362) := by
  have c22833 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22834 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22835 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_9
  simp only [← c22833, ← c22834, ← c22835] at e_349_9
  have hr := e_349_9
  linear_combination hr

theorem publicBatchWrapper86_f3237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 43) = a (.wire 2 71) * a (.virt 363) := by
  have c22836 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22837 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22838 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_10
  simp only [← c22836, ← c22837, ← c22838] at e_349_10
  have hr := e_349_10
  linear_combination hr

theorem publicBatchWrapper86_f3238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 47) = a (.wire 2 71) * a (.virt 364) := by
  have c22839 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22840 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22841 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_11
  simp only [← c22839, ← c22840, ← c22841] at e_349_11
  have hr := e_349_11
  linear_combination hr

theorem publicBatchWrapper86_f3239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 51) = a (.wire 2 71) * a (.virt 365) := by
  have c22842 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22843 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22844 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_12
  simp only [← c22842, ← c22843, ← c22844] at e_349_12
  have hr := e_349_12
  linear_combination hr

theorem publicBatchWrapper86_f3240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 55) = a (.wire 2 71) * a (.virt 366) := by
  have c22845 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22846 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22847 := (publicBatchWrapper86_copies713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_349_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_13
  simp only [← c22845, ← c22846, ← c22847] at e_349_13
  have hr := e_349_13
  linear_combination hr

theorem publicBatchWrapper86_f3241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 59) = a (.wire 2 71) * a (.virt 367) := by
  have c22848 := (publicBatchWrapper86_copies714 a h).1
  have c22849 := (publicBatchWrapper86_copies714 a h).2.1
  have c22850 := (publicBatchWrapper86_copies714 a h).2.2.1
  have e_349_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_14
  simp only [← c22848, ← c22849, ← c22850] at e_349_14
  have hr := e_349_14
  linear_combination hr

theorem publicBatchWrapper86_f3242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 63) = a (.wire 2 71) * a (.virt 368) := by
  have c22851 := (publicBatchWrapper86_copies714 a h).2.2.2.1
  have c22852 := (publicBatchWrapper86_copies714 a h).2.2.2.2.1
  have c22853 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.1
  have e_349_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_15
  simp only [← c22851, ← c22852, ← c22853] at e_349_15
  have hr := e_349_15
  linear_combination hr

theorem publicBatchWrapper86_f3243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 67) = a (.wire 2 71) * a (.virt 369) := by
  have c22854 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.1
  have c22855 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.1
  have c22856 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.1
  have e_349_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_16
  simp only [← c22854, ← c22855, ← c22856] at e_349_16
  have hr := e_349_16
  linear_combination hr

theorem publicBatchWrapper86_f3244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 71) = a (.wire 4 27) * a (.virt 410) := by
  have c22857 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.1
  have c22858 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22859 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_17
  simp only [← c22857, ← c22858, ← c22859] at e_349_17
  have hr := e_349_17
  linear_combination hr

theorem publicBatchWrapper86_f3245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 75) = a (.wire 4 27) * a (.virt 411) := by
  have c22860 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22861 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22862 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_18
  simp only [← c22860, ← c22861, ← c22862] at e_349_18
  have hr := e_349_18
  linear_combination hr

theorem publicBatchWrapper86_f3246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 79) = a (.wire 4 27) * a (.virt 412) := by
  have c22863 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22864 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22865 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_19
  simp only [← c22863, ← c22864, ← c22865] at e_349_19
  have hr := e_349_19
  linear_combination hr

theorem publicBatchWrapper86_f3247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 3) = a (.wire 4 27) * a (.virt 413) := by
  have c22866 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22867 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22868 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_0
  simp only [← c22866, ← c22867, ← c22868] at e_350_0
  have hr := e_350_0
  linear_combination hr

theorem publicBatchWrapper86_f3248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 7) = a (.wire 4 27) * a (.virt 414) := by
  have c22869 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22870 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22871 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_1
  simp only [← c22869, ← c22870, ← c22871] at e_350_1
  have hr := e_350_1
  linear_combination hr

theorem publicBatchWrapper86_f3249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 11) = a (.wire 4 27) * a (.virt 415) := by
  have c22872 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22873 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22874 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_2
  simp only [← c22872, ← c22873, ← c22874] at e_350_2
  have hr := e_350_2
  linear_combination hr

theorem publicBatchWrapper86_f3250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 15) = a (.wire 4 27) * a (.virt 416) := by
  have c22875 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22876 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22877 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_3
  simp only [← c22875, ← c22876, ← c22877] at e_350_3
  have hr := e_350_3
  linear_combination hr

theorem publicBatchWrapper86_f3251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 19) = a (.wire 4 27) * a (.virt 417) := by
  have c22878 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22879 := (publicBatchWrapper86_copies714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22880 := (publicBatchWrapper86_copies715 a h).1
  have e_350_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_4
  simp only [← c22878, ← c22879, ← c22880] at e_350_4
  have hr := e_350_4
  linear_combination hr

theorem publicBatchWrapper86_f3252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 23) = a (.wire 4 27) * a (.virt 418) := by
  have c22881 := (publicBatchWrapper86_copies715 a h).2.1
  have c22882 := (publicBatchWrapper86_copies715 a h).2.2.1
  have c22883 := (publicBatchWrapper86_copies715 a h).2.2.2.1
  have e_350_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_5
  simp only [← c22881, ← c22882, ← c22883] at e_350_5
  have hr := e_350_5
  linear_combination hr

theorem publicBatchWrapper86_f3253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 27) = a (.wire 4 27) * a (.virt 419) := by
  have c22884 := (publicBatchWrapper86_copies715 a h).2.2.2.2.1
  have c22885 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.1
  have c22886 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.1
  have e_350_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_6
  simp only [← c22884, ← c22885, ← c22886] at e_350_6
  have hr := e_350_6
  linear_combination hr

theorem publicBatchWrapper86_f3254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 31) = a (.wire 4 27) * a (.virt 420) := by
  have c22887 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.1
  have c22888 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.1
  have c22889 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.1
  have e_350_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_7
  simp only [← c22887, ← c22888, ← c22889] at e_350_7
  have hr := e_350_7
  linear_combination hr

theorem publicBatchWrapper86_f3255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 35) = a (.wire 4 27) * a (.virt 421) := by
  have c22890 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22891 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22892 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_8
  simp only [← c22890, ← c22891, ← c22892] at e_350_8
  have hr := e_350_8
  linear_combination hr

theorem publicBatchWrapper86_f3256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 39) = a (.wire 4 27) * a (.virt 422) := by
  have c22893 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22894 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22895 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_9
  simp only [← c22893, ← c22894, ← c22895] at e_350_9
  have hr := e_350_9
  linear_combination hr

theorem publicBatchWrapper86_f3257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 43) = a (.wire 4 27) * a (.virt 423) := by
  have c22896 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22897 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22898 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_10
  simp only [← c22896, ← c22897, ← c22898] at e_350_10
  have hr := e_350_10
  linear_combination hr

theorem publicBatchWrapper86_f3258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 47) = a (.wire 4 27) * a (.virt 424) := by
  have c22899 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22900 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22901 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_11
  simp only [← c22899, ← c22900, ← c22901] at e_350_11
  have hr := e_350_11
  linear_combination hr

theorem publicBatchWrapper86_f3259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 51) = a (.wire 4 27) * a (.virt 425) := by
  have c22902 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22903 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22904 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_12
  simp only [← c22902, ← c22903, ← c22904] at e_350_12
  have hr := e_350_12
  linear_combination hr

theorem publicBatchWrapper86_f3260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 55) = a (.wire 4 27) * a (.virt 426) := by
  have c22905 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22906 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22907 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_13
  simp only [← c22905, ← c22906, ← c22907] at e_350_13
  have hr := e_350_13
  linear_combination hr

theorem publicBatchWrapper86_f3261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 59) = a (.wire 4 27) * a (.virt 427) := by
  have c22908 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22909 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22910 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_14
  simp only [← c22908, ← c22909, ← c22910] at e_350_14
  have hr := e_350_14
  linear_combination hr

theorem publicBatchWrapper86_f3262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 63) = a (.wire 4 27) * a (.virt 428) := by
  have c22911 := (publicBatchWrapper86_copies715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22912 := (publicBatchWrapper86_copies716 a h).1
  have c22913 := (publicBatchWrapper86_copies716 a h).2.1
  have e_350_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_15
  simp only [← c22911, ← c22912, ← c22913] at e_350_15
  have hr := e_350_15
  linear_combination hr

theorem publicBatchWrapper86_f3263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 67) = a (.wire 4 27) * a (.virt 429) := by
  have c22914 := (publicBatchWrapper86_copies716 a h).2.2.1
  have c22915 := (publicBatchWrapper86_copies716 a h).2.2.2.1
  have c22916 := (publicBatchWrapper86_copies716 a h).2.2.2.2.1
  have e_350_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_16
  simp only [← c22914, ← c22915, ← c22916] at e_350_16
  have hr := e_350_16
  linear_combination hr

theorem publicBatchWrapper86_f3264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 71) = a (.wire 4 27) * a (.virt 430) := by
  have c22917 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.1
  have c22918 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.1
  have c22919 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.1
  have e_350_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_17
  simp only [← c22917, ← c22918, ← c22919] at e_350_17
  have hr := e_350_17
  linear_combination hr

theorem publicBatchWrapper86_f3265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 75) = a (.wire 4 27) * a (.virt 431) := by
  have c22920 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.1
  have c22921 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.1
  have c22922 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_350_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_18
  simp only [← c22920, ← c22921, ← c22922] at e_350_18
  have hr := e_350_18
  linear_combination hr

theorem publicBatchWrapper86_f3266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 79) = a (.wire 4 27) * a (.virt 432) := by
  have c22923 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22924 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22925 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_19
  simp only [← c22923, ← c22924, ← c22925] at e_350_19
  have hr := e_350_19
  linear_combination hr

theorem publicBatchWrapper86_f3267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 3) = a (.wire 4 27) * a (.virt 433) := by
  have c22926 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22927 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22928 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_0
  simp only [← c22926, ← c22927, ← c22928] at e_351_0
  have hr := e_351_0
  linear_combination hr

theorem publicBatchWrapper86_f3268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 7) = a (.wire 4 27) * a (.virt 434) := by
  have c22929 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22930 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22931 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_1
  simp only [← c22929, ← c22930, ← c22931] at e_351_1
  have hr := e_351_1
  linear_combination hr

theorem publicBatchWrapper86_f3269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 11) = a (.wire 4 27) * a (.virt 435) := by
  have c22932 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22933 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22934 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_2
  simp only [← c22932, ← c22933, ← c22934] at e_351_2
  have hr := e_351_2
  linear_combination hr

theorem publicBatchWrapper86_f3270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 15) = a (.wire 4 27) * a (.virt 436) := by
  have c22935 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22936 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22937 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_3
  simp only [← c22935, ← c22936, ← c22937] at e_351_3
  have hr := e_351_3
  linear_combination hr

theorem publicBatchWrapper86_f3271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 19) = a (.wire 4 27) * a (.virt 437) := by
  have c22938 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22939 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22940 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_4
  simp only [← c22938, ← c22939, ← c22940] at e_351_4
  have hr := e_351_4
  linear_combination hr

theorem publicBatchWrapper86_f3272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 23) = a (.wire 4 27) * a (.virt 438) := by
  have c22941 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22942 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22943 := (publicBatchWrapper86_copies716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_351_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_5
  simp only [← c22941, ← c22942, ← c22943] at e_351_5
  have hr := e_351_5
  linear_combination hr

theorem publicBatchWrapper86_f3273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 27) = a (.wire 4 27) * a (.virt 439) := by
  have c22944 := (publicBatchWrapper86_copies717 a h).1
  have c22945 := (publicBatchWrapper86_copies717 a h).2.1
  have c22946 := (publicBatchWrapper86_copies717 a h).2.2.1
  have e_351_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_6
  simp only [← c22944, ← c22945, ← c22946] at e_351_6
  have hr := e_351_6
  linear_combination hr

theorem publicBatchWrapper86_f3274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 31) = a (.wire 4 27) * a (.virt 440) := by
  have c22947 := (publicBatchWrapper86_copies717 a h).2.2.2.1
  have c22948 := (publicBatchWrapper86_copies717 a h).2.2.2.2.1
  have c22949 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.1
  have e_351_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_7
  simp only [← c22947, ← c22948, ← c22949] at e_351_7
  have hr := e_351_7
  linear_combination hr

theorem publicBatchWrapper86_f3275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 35) = a (.wire 4 27) * a (.virt 441) := by
  have c22950 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.1
  have c22951 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.1
  have c22952 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.1
  have e_351_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_8
  simp only [← c22950, ← c22951, ← c22952] at e_351_8
  have hr := e_351_8
  linear_combination hr

theorem publicBatchWrapper86_f3276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 39) = a (.wire 4 27) * a (.virt 442) := by
  have c22953 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.1
  have c22954 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22955 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_9
  simp only [← c22953, ← c22954, ← c22955] at e_351_9
  have hr := e_351_9
  linear_combination hr

theorem publicBatchWrapper86_f3277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 43) = a (.wire 4 27) * a (.virt 443) := by
  have c22956 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22957 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22958 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_10
  simp only [← c22956, ← c22957, ← c22958] at e_351_10
  have hr := e_351_10
  linear_combination hr

theorem publicBatchWrapper86_f3278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 47) = a (.wire 4 27) * a (.virt 444) := by
  have c22959 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22960 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22961 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_11
  simp only [← c22959, ← c22960, ← c22961] at e_351_11
  have hr := e_351_11
  linear_combination hr

theorem publicBatchWrapper86_f3279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 51) = a (.wire 4 27) * a (.virt 445) := by
  have c22962 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22963 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22964 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_12
  simp only [← c22962, ← c22963, ← c22964] at e_351_12
  have hr := e_351_12
  linear_combination hr

theorem publicBatchWrapper86_f3280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 55) = a (.wire 4 27) * a (.virt 446) := by
  have c22965 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22966 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22967 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_13
  simp only [← c22965, ← c22966, ← c22967] at e_351_13
  have hr := e_351_13
  linear_combination hr

theorem publicBatchWrapper86_f3281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 59) = a (.wire 4 27) * a (.virt 447) := by
  have c22968 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22969 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22970 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_14
  simp only [← c22968, ← c22969, ← c22970] at e_351_14
  have hr := e_351_14
  linear_combination hr

theorem publicBatchWrapper86_f3282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 63) = a (.wire 4 27) * a (.virt 448) := by
  have c22971 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22972 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22973 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_15
  simp only [← c22971, ← c22972, ← c22973] at e_351_15
  have hr := e_351_15
  linear_combination hr

theorem publicBatchWrapper86_f3283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 67) = a (.wire 4 27) * a (.virt 449) := by
  have c22974 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22975 := (publicBatchWrapper86_copies717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22976 := (publicBatchWrapper86_copies718 a h).1
  have e_351_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_16
  simp only [← c22974, ← c22975, ← c22976] at e_351_16
  have hr := e_351_16
  linear_combination hr

theorem publicBatchWrapper86_f3284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 71) = a (.wire 4 27) * a (.virt 450) := by
  have c22977 := (publicBatchWrapper86_copies718 a h).2.1
  have c22978 := (publicBatchWrapper86_copies718 a h).2.2.1
  have c22979 := (publicBatchWrapper86_copies718 a h).2.2.2.1
  have e_351_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_17
  simp only [← c22977, ← c22978, ← c22979] at e_351_17
  have hr := e_351_17
  linear_combination hr

theorem publicBatchWrapper86_f3285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 75) = a (.wire 4 27) * a (.virt 451) := by
  have c22980 := (publicBatchWrapper86_copies718 a h).2.2.2.2.1
  have c22981 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.1
  have c22982 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.1
  have e_351_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_18
  simp only [← c22980, ← c22981, ← c22982] at e_351_18
  have hr := e_351_18
  linear_combination hr

theorem publicBatchWrapper86_f3286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 79) = a (.wire 4 27) * a (.virt 452) := by
  have c22983 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.1
  have c22984 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.1
  have c22985 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.1
  have e_351_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_19
  simp only [← c22983, ← c22984, ← c22985] at e_351_19
  have hr := e_351_19
  linear_combination hr

theorem publicBatchWrapper86_f3287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 3) = a (.wire 4 27) * a (.virt 453) := by
  have c22986 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22987 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22988 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_0
  simp only [← c22986, ← c22987, ← c22988] at e_352_0
  have hr := e_352_0
  linear_combination hr

theorem publicBatchWrapper86_f3288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 7) = a (.wire 4 27) * a (.virt 454) := by
  have c22989 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22990 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22991 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_1
  simp only [← c22989, ← c22990, ← c22991] at e_352_1
  have hr := e_352_1
  linear_combination hr

theorem publicBatchWrapper86_f3289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 11) = a (.wire 4 27) * a (.virt 455) := by
  have c22992 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22993 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22994 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_2
  simp only [← c22992, ← c22993, ← c22994] at e_352_2
  have hr := e_352_2
  linear_combination hr

theorem publicBatchWrapper86_f3290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 15) = a (.wire 4 27) * a (.virt 456) := by
  have c22995 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22996 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22997 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_3
  simp only [← c22995, ← c22996, ← c22997] at e_352_3
  have hr := e_352_3
  linear_combination hr

theorem publicBatchWrapper86_f3291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 19) = a (.wire 4 27) * a (.virt 457) := by
  have c22998 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22999 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23000 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_4
  simp only [← c22998, ← c22999, ← c23000] at e_352_4
  have hr := e_352_4
  linear_combination hr

theorem publicBatchWrapper86_f3292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 23) = a (.wire 4 27) * a (.virt 458) := by
  have c23001 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23002 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23003 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_5
  simp only [← c23001, ← c23002, ← c23003] at e_352_5
  have hr := e_352_5
  linear_combination hr

theorem publicBatchWrapper86_f3293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 27) = a (.wire 4 27) * a (.virt 459) := by
  have c23004 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23005 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23006 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_6
  simp only [← c23004, ← c23005, ← c23006] at e_352_6
  have hr := e_352_6
  linear_combination hr

theorem publicBatchWrapper86_f3294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 31) = a (.wire 4 27) * a (.virt 460) := by
  have c23007 := (publicBatchWrapper86_copies718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23008 := (publicBatchWrapper86_copies719 a h).1
  have c23009 := (publicBatchWrapper86_copies719 a h).2.1
  have e_352_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_7
  simp only [← c23007, ← c23008, ← c23009] at e_352_7
  have hr := e_352_7
  linear_combination hr

theorem publicBatchWrapper86_f3295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 35) = a (.wire 4 27) * a (.virt 461) := by
  have c23010 := (publicBatchWrapper86_copies719 a h).2.2.1
  have c23011 := (publicBatchWrapper86_copies719 a h).2.2.2.1
  have c23012 := (publicBatchWrapper86_copies719 a h).2.2.2.2.1
  have e_352_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_8
  simp only [← c23010, ← c23011, ← c23012] at e_352_8
  have hr := e_352_8
  linear_combination hr

theorem publicBatchWrapper86_f3296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 39) = a (.wire 4 27) * a (.virt 462) := by
  have c23013 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.1
  have c23014 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.1
  have c23015 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.1
  have e_352_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_9
  simp only [← c23013, ← c23014, ← c23015] at e_352_9
  have hr := e_352_9
  linear_combination hr

theorem publicBatchWrapper86_f3297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 43) = a (.wire 4 27) * a (.virt 463) := by
  have c23016 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.1
  have c23017 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.1
  have c23018 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_352_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_10
  simp only [← c23016, ← c23017, ← c23018] at e_352_10
  have hr := e_352_10
  linear_combination hr

theorem publicBatchWrapper86_f3298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 47) = a (.wire 4 27) * a (.virt 464) := by
  have c23019 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23020 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23021 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_11
  simp only [← c23019, ← c23020, ← c23021] at e_352_11
  have hr := e_352_11
  linear_combination hr

theorem publicBatchWrapper86_f3299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 51) = a (.wire 4 27) * a (.virt 465) := by
  have c23022 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23023 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23024 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_12
  simp only [← c23022, ← c23023, ← c23024] at e_352_12
  have hr := e_352_12
  linear_combination hr

theorem publicBatchWrapper86_f3300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 55) = a (.wire 4 27) * a (.virt 466) := by
  have c23025 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23026 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23027 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_13
  simp only [← c23025, ← c23026, ← c23027] at e_352_13
  have hr := e_352_13
  linear_combination hr

theorem publicBatchWrapper86_f3301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 59) = a (.wire 4 27) * a (.virt 467) := by
  have c23028 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23029 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23030 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_14
  simp only [← c23028, ← c23029, ← c23030] at e_352_14
  have hr := e_352_14
  linear_combination hr

theorem publicBatchWrapper86_f3302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 63) = a (.wire 4 27) * a (.virt 468) := by
  have c23031 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23032 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23033 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_15
  simp only [← c23031, ← c23032, ← c23033] at e_352_15
  have hr := e_352_15
  linear_combination hr

theorem publicBatchWrapper86_f3303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 67) = a (.wire 4 27) * a (.virt 469) := by
  have c23034 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23035 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23036 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_16
  simp only [← c23034, ← c23035, ← c23036] at e_352_16
  have hr := e_352_16
  linear_combination hr

theorem publicBatchWrapper86_f3304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 71) = a (.wire 4 27) * a (.virt 470) := by
  have c23037 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23038 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23039 := (publicBatchWrapper86_copies719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_352_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_17
  simp only [← c23037, ← c23038, ← c23039] at e_352_17
  have hr := e_352_17
  linear_combination hr

theorem publicBatchWrapper86_f3305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 75) = a (.wire 4 27) * a (.virt 471) := by
  have c23040 := (publicBatchWrapper86_copies720 a h).1
  have c23041 := (publicBatchWrapper86_copies720 a h).2.1
  have c23042 := (publicBatchWrapper86_copies720 a h).2.2.1
  have e_352_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_18
  simp only [← c23040, ← c23041, ← c23042] at e_352_18
  have hr := e_352_18
  linear_combination hr

theorem publicBatchWrapper86_f3306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 79) = a (.wire 4 27) * a (.virt 472) := by
  have c23043 := (publicBatchWrapper86_copies720 a h).2.2.2.1
  have c23044 := (publicBatchWrapper86_copies720 a h).2.2.2.2.1
  have c23045 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.1
  have e_352_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_19
  simp only [← c23043, ← c23044, ← c23045] at e_352_19
  have hr := e_352_19
  linear_combination hr

theorem publicBatchWrapper86_f3307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 3) = a (.wire 4 27) * a (.virt 473) := by
  have c23046 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.1
  have c23047 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.1
  have c23048 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.1
  have e_353_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_0
  simp only [← c23046, ← c23047, ← c23048] at e_353_0
  have hr := e_353_0
  linear_combination hr

theorem publicBatchWrapper86_f3308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 7) = a (.wire 4 27) * a (.virt 474) := by
  have c23049 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.1
  have c23050 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23051 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_1
  simp only [← c23049, ← c23050, ← c23051] at e_353_1
  have hr := e_353_1
  linear_combination hr

theorem publicBatchWrapper86_f3309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 11) = a (.wire 4 27) * a (.virt 475) := by
  have c23052 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23053 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23054 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_2
  simp only [← c23052, ← c23053, ← c23054] at e_353_2
  have hr := e_353_2
  linear_combination hr

theorem publicBatchWrapper86_f3310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 15) = a (.wire 4 27) * a (.virt 476) := by
  have c23055 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23056 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23057 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_3
  simp only [← c23055, ← c23056, ← c23057] at e_353_3
  have hr := e_353_3
  linear_combination hr

theorem publicBatchWrapper86_f3311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 19) = a (.wire 4 27) * a (.virt 477) := by
  have c23058 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23059 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23060 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_4
  simp only [← c23058, ← c23059, ← c23060] at e_353_4
  have hr := e_353_4
  linear_combination hr

theorem publicBatchWrapper86_f3312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 23) = a (.wire 4 27) * a (.virt 478) := by
  have c23061 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23062 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23063 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_5
  simp only [← c23061, ← c23062, ← c23063] at e_353_5
  have hr := e_353_5
  linear_combination hr

theorem publicBatchWrapper86_f3313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 27) = a (.wire 4 27) * a (.virt 479) := by
  have c23064 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23065 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23066 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_6
  simp only [← c23064, ← c23065, ← c23066] at e_353_6
  have hr := e_353_6
  linear_combination hr

theorem publicBatchWrapper86_f3314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 31) = a (.wire 4 27) * a (.virt 480) := by
  have c23067 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23068 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23069 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_7
  simp only [← c23067, ← c23068, ← c23069] at e_353_7
  have hr := e_353_7
  linear_combination hr

theorem publicBatchWrapper86_f3315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 35) = a (.wire 4 27) * a (.virt 481) := by
  have c23070 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23071 := (publicBatchWrapper86_copies720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23072 := (publicBatchWrapper86_copies721 a h).1
  have e_353_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_8
  simp only [← c23070, ← c23071, ← c23072] at e_353_8
  have hr := e_353_8
  linear_combination hr

theorem publicBatchWrapper86_f3316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 39) = a (.wire 4 27) * a (.virt 482) := by
  have c23073 := (publicBatchWrapper86_copies721 a h).2.1
  have c23074 := (publicBatchWrapper86_copies721 a h).2.2.1
  have c23075 := (publicBatchWrapper86_copies721 a h).2.2.2.1
  have e_353_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_9
  simp only [← c23073, ← c23074, ← c23075] at e_353_9
  have hr := e_353_9
  linear_combination hr

theorem publicBatchWrapper86_f3317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 43) = a (.wire 4 27) * a (.virt 483) := by
  have c23076 := (publicBatchWrapper86_copies721 a h).2.2.2.2.1
  have c23077 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.1
  have c23078 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.1
  have e_353_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_10
  simp only [← c23076, ← c23077, ← c23078] at e_353_10
  have hr := e_353_10
  linear_combination hr

theorem publicBatchWrapper86_f3318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 47) = a (.wire 4 27) * a (.virt 484) := by
  have c23079 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.1
  have c23080 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.1
  have c23081 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.1
  have e_353_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_11
  simp only [← c23079, ← c23080, ← c23081] at e_353_11
  have hr := e_353_11
  linear_combination hr

theorem publicBatchWrapper86_f3319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 51) = a (.wire 4 27) * a (.virt 485) := by
  have c23082 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23083 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23084 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_12
  simp only [← c23082, ← c23083, ← c23084] at e_353_12
  have hr := e_353_12
  linear_combination hr

theorem publicBatchWrapper86_f3320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 55) = a (.wire 4 27) * a (.virt 486) := by
  have c23085 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23086 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23087 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_13
  simp only [← c23085, ← c23086, ← c23087] at e_353_13
  have hr := e_353_13
  linear_combination hr

theorem publicBatchWrapper86_f3321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 59) = a (.wire 4 27) * a (.virt 487) := by
  have c23088 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23089 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23090 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_14
  simp only [← c23088, ← c23089, ← c23090] at e_353_14
  have hr := e_353_14
  linear_combination hr

theorem publicBatchWrapper86_f3322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 63) = a (.wire 4 27) * a (.virt 488) := by
  have c23091 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23092 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23093 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_15
  simp only [← c23091, ← c23092, ← c23093] at e_353_15
  have hr := e_353_15
  linear_combination hr

theorem publicBatchWrapper86_f3323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 67) = a (.wire 4 27) * a (.virt 489) := by
  have c23094 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23095 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23096 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_16
  simp only [← c23094, ← c23095, ← c23096] at e_353_16
  have hr := e_353_16
  linear_combination hr

theorem publicBatchWrapper86_f3324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 71) = a (.wire 4 27) * a (.virt 490) := by
  have c23097 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23098 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23099 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_17
  simp only [← c23097, ← c23098, ← c23099] at e_353_17
  have hr := e_353_17
  linear_combination hr

theorem publicBatchWrapper86_f3325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 75) = a (.wire 4 27) * a (.virt 491) := by
  have c23100 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23101 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23102 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_18
  simp only [← c23100, ← c23101, ← c23102] at e_353_18
  have hr := e_353_18
  linear_combination hr

theorem publicBatchWrapper86_f3326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 79) = a (.wire 4 27) * a (.virt 492) := by
  have c23103 := (publicBatchWrapper86_copies721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23104 := (publicBatchWrapper86_copies722 a h).1
  have c23105 := (publicBatchWrapper86_copies722 a h).2.1
  have e_353_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_19
  simp only [← c23103, ← c23104, ← c23105] at e_353_19
  have hr := e_353_19
  linear_combination hr

theorem publicBatchWrapper86_f3327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 3) = a (.wire 4 27) * a (.virt 493) := by
  have c23106 := (publicBatchWrapper86_copies722 a h).2.2.1
  have c23107 := (publicBatchWrapper86_copies722 a h).2.2.2.1
  have c23108 := (publicBatchWrapper86_copies722 a h).2.2.2.2.1
  have e_354_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_0
  simp only [← c23106, ← c23107, ← c23108] at e_354_0
  have hr := e_354_0
  linear_combination hr

theorem publicBatchWrapper86_f3328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 7) = a (.wire 4 27) * a (.virt 494) := by
  have c23109 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.1
  have c23110 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.1
  have c23111 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.1
  have e_354_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_1
  simp only [← c23109, ← c23110, ← c23111] at e_354_1
  have hr := e_354_1
  linear_combination hr

theorem publicBatchWrapper86_f3329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 11) = a (.wire 4 27) * a (.virt 495) := by
  have c23112 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.1
  have c23113 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.1
  have c23114 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_354_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_2
  simp only [← c23112, ← c23113, ← c23114] at e_354_2
  have hr := e_354_2
  linear_combination hr

theorem publicBatchWrapper86_f3330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 15) = a (.wire 4 27) * a (.virt 496) := by
  have c23115 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23116 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23117 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_3
  simp only [← c23115, ← c23116, ← c23117] at e_354_3
  have hr := e_354_3
  linear_combination hr

theorem publicBatchWrapper86_f3331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 19) = a (.wire 4 27) * a (.virt 497) := by
  have c23118 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23119 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23120 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_4
  simp only [← c23118, ← c23119, ← c23120] at e_354_4
  have hr := e_354_4
  linear_combination hr

theorem publicBatchWrapper86_f3332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 23) = a (.wire 4 27) * a (.virt 498) := by
  have c23121 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23122 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23123 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_5
  simp only [← c23121, ← c23122, ← c23123] at e_354_5
  have hr := e_354_5
  linear_combination hr

theorem publicBatchWrapper86_f3333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 27) = a (.wire 4 27) * a (.virt 499) := by
  have c23124 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23125 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23126 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_6
  simp only [← c23124, ← c23125, ← c23126] at e_354_6
  have hr := e_354_6
  linear_combination hr

theorem publicBatchWrapper86_f3334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 31) = a (.wire 4 27) * a (.virt 500) := by
  have c23127 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23128 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23129 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_7
  simp only [← c23127, ← c23128, ← c23129] at e_354_7
  have hr := e_354_7
  linear_combination hr

theorem publicBatchWrapper86_f3335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 35) = a (.wire 4 27) * a (.virt 501) := by
  have c23130 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23131 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23132 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_8
  simp only [← c23130, ← c23131, ← c23132] at e_354_8
  have hr := e_354_8
  linear_combination hr

theorem publicBatchWrapper86_f3336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 39) = a (.wire 4 27) * a (.virt 502) := by
  have c23133 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23134 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23135 := (publicBatchWrapper86_copies722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_354_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_9
  simp only [← c23133, ← c23134, ← c23135] at e_354_9
  have hr := e_354_9
  linear_combination hr

theorem publicBatchWrapper86_f3337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 43) = a (.wire 4 27) * a (.virt 503) := by
  have c23136 := (publicBatchWrapper86_copies723 a h).1
  have c23137 := (publicBatchWrapper86_copies723 a h).2.1
  have c23138 := (publicBatchWrapper86_copies723 a h).2.2.1
  have e_354_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_10
  simp only [← c23136, ← c23137, ← c23138] at e_354_10
  have hr := e_354_10
  linear_combination hr

theorem publicBatchWrapper86_f3338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 47) = a (.wire 4 27) * a (.virt 504) := by
  have c23139 := (publicBatchWrapper86_copies723 a h).2.2.2.1
  have c23140 := (publicBatchWrapper86_copies723 a h).2.2.2.2.1
  have c23141 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.1
  have e_354_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_11
  simp only [← c23139, ← c23140, ← c23141] at e_354_11
  have hr := e_354_11
  linear_combination hr

theorem publicBatchWrapper86_f3339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 51) = a (.wire 4 27) * a (.virt 505) := by
  have c23142 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.1
  have c23143 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.1
  have c23144 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.1
  have e_354_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_12
  simp only [← c23142, ← c23143, ← c23144] at e_354_12
  have hr := e_354_12
  linear_combination hr

theorem publicBatchWrapper86_f3340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 55) = a (.wire 4 27) * a (.virt 506) := by
  have c23145 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.1
  have c23146 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23147 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_13
  simp only [← c23145, ← c23146, ← c23147] at e_354_13
  have hr := e_354_13
  linear_combination hr

theorem publicBatchWrapper86_f3341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 59) = a (.wire 4 27) * a (.virt 507) := by
  have c23148 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23149 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23150 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_14
  simp only [← c23148, ← c23149, ← c23150] at e_354_14
  have hr := e_354_14
  linear_combination hr

theorem publicBatchWrapper86_f3342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 63) = a (.wire 4 27) * a (.virt 508) := by
  have c23151 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23152 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23153 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_15
  simp only [← c23151, ← c23152, ← c23153] at e_354_15
  have hr := e_354_15
  linear_combination hr

theorem publicBatchWrapper86_f3343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 67) = a (.wire 4 27) * a (.virt 509) := by
  have c23154 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23155 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23156 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_16
  simp only [← c23154, ← c23155, ← c23156] at e_354_16
  have hr := e_354_16
  linear_combination hr

theorem publicBatchWrapper86_f3344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 71) = a (.wire 4 27) * a (.virt 510) := by
  have c23157 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23158 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23159 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_17
  simp only [← c23157, ← c23158, ← c23159] at e_354_17
  have hr := e_354_17
  linear_combination hr

theorem publicBatchWrapper86_f3345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 75) = a (.wire 4 27) * a (.virt 511) := by
  have c23160 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23161 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23162 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_18
  simp only [← c23160, ← c23161, ← c23162] at e_354_18
  have hr := e_354_18
  linear_combination hr

theorem publicBatchWrapper86_f3346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 354 79) = a (.wire 4 27) * a (.virt 512) := by
  have c23163 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23164 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23165 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_354_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row354 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_354_19
  simp only [← c23163, ← c23164, ← c23165] at e_354_19
  have hr := e_354_19
  linear_combination hr

theorem publicBatchWrapper86_f3347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 3) = a (.wire 4 27) * a (.virt 513) := by
  have c23166 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23167 := (publicBatchWrapper86_copies723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23168 := (publicBatchWrapper86_copies724 a h).1
  have e_355_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_0
  simp only [← c23166, ← c23167, ← c23168] at e_355_0
  have hr := e_355_0
  linear_combination hr

theorem publicBatchWrapper86_f3348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 7) = a (.wire 4 27) * a (.virt 514) := by
  have c23169 := (publicBatchWrapper86_copies724 a h).2.1
  have c23170 := (publicBatchWrapper86_copies724 a h).2.2.1
  have c23171 := (publicBatchWrapper86_copies724 a h).2.2.2.1
  have e_355_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_1
  simp only [← c23169, ← c23170, ← c23171] at e_355_1
  have hr := e_355_1
  linear_combination hr

theorem publicBatchWrapper86_f3349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 11) = a (.wire 4 27) * a (.virt 515) := by
  have c23172 := (publicBatchWrapper86_copies724 a h).2.2.2.2.1
  have c23173 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.1
  have c23174 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.1
  have e_355_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_2
  simp only [← c23172, ← c23173, ← c23174] at e_355_2
  have hr := e_355_2
  linear_combination hr

theorem publicBatchWrapper86_f3350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 15) = a (.wire 4 27) * a (.virt 516) := by
  have c23175 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.1
  have c23176 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.1
  have c23177 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.1
  have e_355_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_3
  simp only [← c23175, ← c23176, ← c23177] at e_355_3
  have hr := e_355_3
  linear_combination hr

theorem publicBatchWrapper86_f3351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 19) = a (.wire 4 27) * a (.virt 517) := by
  have c23178 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23179 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23180 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_4
  simp only [← c23178, ← c23179, ← c23180] at e_355_4
  have hr := e_355_4
  linear_combination hr

theorem publicBatchWrapper86_f3352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 23) = a (.wire 4 27) * a (.virt 518) := by
  have c23181 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23182 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23183 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_5
  simp only [← c23181, ← c23182, ← c23183] at e_355_5
  have hr := e_355_5
  linear_combination hr

theorem publicBatchWrapper86_f3353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 27) = a (.wire 4 27) * a (.virt 519) := by
  have c23184 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23185 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23186 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_6
  simp only [← c23184, ← c23185, ← c23186] at e_355_6
  have hr := e_355_6
  linear_combination hr

theorem publicBatchWrapper86_f3354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 31) = a (.wire 4 27) * a (.virt 520) := by
  have c23187 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23188 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23189 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_7
  simp only [← c23187, ← c23188, ← c23189] at e_355_7
  have hr := e_355_7
  linear_combination hr

theorem publicBatchWrapper86_f3355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 35) = a (.wire 4 27) * a (.virt 521) := by
  have c23190 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23191 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23192 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_8
  simp only [← c23190, ← c23191, ← c23192] at e_355_8
  have hr := e_355_8
  linear_combination hr

theorem publicBatchWrapper86_f3356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 39) = a (.wire 4 27) * a (.virt 522) := by
  have c23193 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23194 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23195 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_9
  simp only [← c23193, ← c23194, ← c23195] at e_355_9
  have hr := e_355_9
  linear_combination hr

theorem publicBatchWrapper86_f3357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 43) = a (.wire 4 27) * a (.virt 523) := by
  have c23196 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23197 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23198 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_10
  simp only [← c23196, ← c23197, ← c23198] at e_355_10
  have hr := e_355_10
  linear_combination hr

theorem publicBatchWrapper86_f3358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 47) = a (.wire 4 27) * a (.virt 524) := by
  have c23199 := (publicBatchWrapper86_copies724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23200 := (publicBatchWrapper86_copies725 a h).1
  have c23201 := (publicBatchWrapper86_copies725 a h).2.1
  have e_355_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_11
  simp only [← c23199, ← c23200, ← c23201] at e_355_11
  have hr := e_355_11
  linear_combination hr

theorem publicBatchWrapper86_f3359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 51) = a (.wire 4 27) * a (.virt 525) := by
  have c23202 := (publicBatchWrapper86_copies725 a h).2.2.1
  have c23203 := (publicBatchWrapper86_copies725 a h).2.2.2.1
  have c23204 := (publicBatchWrapper86_copies725 a h).2.2.2.2.1
  have e_355_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_12
  simp only [← c23202, ← c23203, ← c23204] at e_355_12
  have hr := e_355_12
  linear_combination hr

theorem publicBatchWrapper86_f3360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 55) = a (.wire 4 27) * a (.virt 526) := by
  have c23205 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.1
  have c23206 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.1
  have c23207 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.1
  have e_355_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_13
  simp only [← c23205, ← c23206, ← c23207] at e_355_13
  have hr := e_355_13
  linear_combination hr

theorem publicBatchWrapper86_f3361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 59) = a (.wire 4 27) * a (.virt 527) := by
  have c23208 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.1
  have c23209 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.1
  have c23210 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_355_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_14
  simp only [← c23208, ← c23209, ← c23210] at e_355_14
  have hr := e_355_14
  linear_combination hr

theorem publicBatchWrapper86_f3362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 63) = a (.wire 4 27) * a (.virt 528) := by
  have c23211 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23212 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23213 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_15
  simp only [← c23211, ← c23212, ← c23213] at e_355_15
  have hr := e_355_15
  linear_combination hr

theorem publicBatchWrapper86_f3363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 67) = a (.wire 4 27) * a (.virt 529) := by
  have c23214 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23215 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23216 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_16
  simp only [← c23214, ← c23215, ← c23216] at e_355_16
  have hr := e_355_16
  linear_combination hr

theorem publicBatchWrapper86_f3364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 71) = a (.wire 4 27) * a (.virt 530) := by
  have c23217 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23218 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23219 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_17
  simp only [← c23217, ← c23218, ← c23219] at e_355_17
  have hr := e_355_17
  linear_combination hr

theorem publicBatchWrapper86_f3365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 75) = a (.wire 4 27) * a (.virt 531) := by
  have c23220 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23221 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23222 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_18
  simp only [← c23220, ← c23221, ← c23222] at e_355_18
  have hr := e_355_18
  linear_combination hr

theorem publicBatchWrapper86_f3366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 355 79) = a (.wire 4 27) * a (.virt 532) := by
  have c23223 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23224 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23225 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_355_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row355 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_355_19
  simp only [← c23223, ← c23224, ← c23225] at e_355_19
  have hr := e_355_19
  linear_combination hr

theorem publicBatchWrapper86_f3367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 3) = a (.wire 4 27) * a (.virt 533) := by
  have c23226 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23227 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23228 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_0
  simp only [← c23226, ← c23227, ← c23228] at e_356_0
  have hr := e_356_0
  linear_combination hr

theorem publicBatchWrapper86_f3368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 7) = a (.wire 4 27) * a (.virt 534) := by
  have c23229 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23230 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23231 := (publicBatchWrapper86_copies725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_356_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_1
  simp only [← c23229, ← c23230, ← c23231] at e_356_1
  have hr := e_356_1
  linear_combination hr

theorem publicBatchWrapper86_f3369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 11) = a (.wire 4 27) * a (.virt 535) := by
  have c23232 := (publicBatchWrapper86_copies726 a h).1
  have c23233 := (publicBatchWrapper86_copies726 a h).2.1
  have c23234 := (publicBatchWrapper86_copies726 a h).2.2.1
  have e_356_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_2
  simp only [← c23232, ← c23233, ← c23234] at e_356_2
  have hr := e_356_2
  linear_combination hr

theorem publicBatchWrapper86_f3370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 15) = a (.wire 4 27) * a (.virt 536) := by
  have c23235 := (publicBatchWrapper86_copies726 a h).2.2.2.1
  have c23236 := (publicBatchWrapper86_copies726 a h).2.2.2.2.1
  have c23237 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.1
  have e_356_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_3
  simp only [← c23235, ← c23236, ← c23237] at e_356_3
  have hr := e_356_3
  linear_combination hr

theorem publicBatchWrapper86_f3371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 19) = a (.wire 4 27) * a (.virt 537) := by
  have c23238 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.1
  have c23239 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.1
  have c23240 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.1
  have e_356_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_4
  simp only [← c23238, ← c23239, ← c23240] at e_356_4
  have hr := e_356_4
  linear_combination hr

theorem publicBatchWrapper86_f3372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 23) = a (.wire 4 27) * a (.virt 538) := by
  have c23241 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.1
  have c23242 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23243 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_5
  simp only [← c23241, ← c23242, ← c23243] at e_356_5
  have hr := e_356_5
  linear_combination hr

theorem publicBatchWrapper86_f3373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 27) = a (.wire 4 27) * a (.virt 539) := by
  have c23244 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23245 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23246 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_6
  simp only [← c23244, ← c23245, ← c23246] at e_356_6
  have hr := e_356_6
  linear_combination hr

theorem publicBatchWrapper86_f3374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 31) = a (.wire 4 27) * a (.virt 540) := by
  have c23247 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23248 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23249 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_7
  simp only [← c23247, ← c23248, ← c23249] at e_356_7
  have hr := e_356_7
  linear_combination hr

theorem publicBatchWrapper86_f3375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 35) = a (.wire 4 27) * a (.virt 541) := by
  have c23250 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23251 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23252 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_8
  simp only [← c23250, ← c23251, ← c23252] at e_356_8
  have hr := e_356_8
  linear_combination hr

theorem publicBatchWrapper86_f3376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 39) = a (.wire 4 27) * a (.virt 542) := by
  have c23253 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23254 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23255 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_9
  simp only [← c23253, ← c23254, ← c23255] at e_356_9
  have hr := e_356_9
  linear_combination hr

theorem publicBatchWrapper86_f3377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 43) = a (.wire 4 27) * a (.virt 543) := by
  have c23256 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23257 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23258 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_10
  simp only [← c23256, ← c23257, ← c23258] at e_356_10
  have hr := e_356_10
  linear_combination hr

theorem publicBatchWrapper86_f3378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 47) = a (.wire 4 27) * a (.virt 544) := by
  have c23259 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23260 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23261 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_11
  simp only [← c23259, ← c23260, ← c23261] at e_356_11
  have hr := e_356_11
  linear_combination hr

theorem publicBatchWrapper86_f3379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 51) = a (.wire 4 27) * a (.virt 545) := by
  have c23262 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23263 := (publicBatchWrapper86_copies726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23264 := (publicBatchWrapper86_copies727 a h).1
  have e_356_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_12
  simp only [← c23262, ← c23263, ← c23264] at e_356_12
  have hr := e_356_12
  linear_combination hr

theorem publicBatchWrapper86_f3380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 55) = a (.wire 4 27) * a (.virt 546) := by
  have c23265 := (publicBatchWrapper86_copies727 a h).2.1
  have c23266 := (publicBatchWrapper86_copies727 a h).2.2.1
  have c23267 := (publicBatchWrapper86_copies727 a h).2.2.2.1
  have e_356_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_13
  simp only [← c23265, ← c23266, ← c23267] at e_356_13
  have hr := e_356_13
  linear_combination hr

theorem publicBatchWrapper86_f3381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 59) = a (.wire 4 27) * a (.virt 547) := by
  have c23268 := (publicBatchWrapper86_copies727 a h).2.2.2.2.1
  have c23269 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.1
  have c23270 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.1
  have e_356_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_14
  simp only [← c23268, ← c23269, ← c23270] at e_356_14
  have hr := e_356_14
  linear_combination hr

theorem publicBatchWrapper86_f3382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 63) = a (.wire 4 27) * a (.virt 548) := by
  have c23271 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.1
  have c23272 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.1
  have c23273 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.1
  have e_356_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_15
  simp only [← c23271, ← c23272, ← c23273] at e_356_15
  have hr := e_356_15
  linear_combination hr

theorem publicBatchWrapper86_f3383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 67) = a (.wire 4 27) * a (.virt 549) := by
  have c23274 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23275 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23276 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_16
  simp only [← c23274, ← c23275, ← c23276] at e_356_16
  have hr := e_356_16
  linear_combination hr

theorem publicBatchWrapper86_f3384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 71) = a (.wire 4 27) * a (.virt 550) := by
  have c23277 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23278 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23279 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_17
  simp only [← c23277, ← c23278, ← c23279] at e_356_17
  have hr := e_356_17
  linear_combination hr

theorem publicBatchWrapper86_f3385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 75) = a (.wire 4 27) * a (.virt 551) := by
  have c23280 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23281 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23282 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_18
  simp only [← c23280, ← c23281, ← c23282] at e_356_18
  have hr := e_356_18
  linear_combination hr

theorem publicBatchWrapper86_f3386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 356 79) = a (.wire 4 27) * a (.virt 552) := by
  have c23283 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23284 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23285 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_356_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row356 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_356_19
  simp only [← c23283, ← c23284, ← c23285] at e_356_19
  have hr := e_356_19
  linear_combination hr

theorem publicBatchWrapper86_f3387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 3) = a (.wire 4 27) * a (.virt 553) := by
  have c23286 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23287 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23288 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_0
  simp only [← c23286, ← c23287, ← c23288] at e_357_0
  have hr := e_357_0
  linear_combination hr

theorem publicBatchWrapper86_f3388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 7) = a (.wire 4 27) * a (.virt 554) := by
  have c23289 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23290 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23291 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_1
  simp only [← c23289, ← c23290, ← c23291] at e_357_1
  have hr := e_357_1
  linear_combination hr

theorem publicBatchWrapper86_f3389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 11) = a (.wire 4 27) * a (.virt 555) := by
  have c23292 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23293 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23294 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_2
  simp only [← c23292, ← c23293, ← c23294] at e_357_2
  have hr := e_357_2
  linear_combination hr

theorem publicBatchWrapper86_f3390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 15) = a (.wire 4 27) * a (.virt 556) := by
  have c23295 := (publicBatchWrapper86_copies727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23296 := (publicBatchWrapper86_copies728 a h).1
  have c23297 := (publicBatchWrapper86_copies728 a h).2.1
  have e_357_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_3
  simp only [← c23295, ← c23296, ← c23297] at e_357_3
  have hr := e_357_3
  linear_combination hr

theorem publicBatchWrapper86_f3391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 19) = a (.wire 4 27) * a (.virt 557) := by
  have c23298 := (publicBatchWrapper86_copies728 a h).2.2.1
  have c23299 := (publicBatchWrapper86_copies728 a h).2.2.2.1
  have c23300 := (publicBatchWrapper86_copies728 a h).2.2.2.2.1
  have e_357_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_4
  simp only [← c23298, ← c23299, ← c23300] at e_357_4
  have hr := e_357_4
  linear_combination hr

theorem publicBatchWrapper86_f3392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 23) = a (.wire 4 27) * a (.virt 558) := by
  have c23301 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.1
  have c23302 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.1
  have c23303 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.1
  have e_357_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_5
  simp only [← c23301, ← c23302, ← c23303] at e_357_5
  have hr := e_357_5
  linear_combination hr

theorem publicBatchWrapper86_f3393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 27) = a (.wire 4 27) * a (.virt 559) := by
  have c23304 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.1
  have c23305 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.1
  have c23306 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_357_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_6
  simp only [← c23304, ← c23305, ← c23306] at e_357_6
  have hr := e_357_6
  linear_combination hr

theorem publicBatchWrapper86_f3394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 31) = a (.wire 4 27) * a (.virt 560) := by
  have c23307 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23308 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23309 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_7
  simp only [← c23307, ← c23308, ← c23309] at e_357_7
  have hr := e_357_7
  linear_combination hr

theorem publicBatchWrapper86_f3395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 35) = a (.wire 4 27) * a (.virt 561) := by
  have c23310 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23311 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23312 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_8
  simp only [← c23310, ← c23311, ← c23312] at e_357_8
  have hr := e_357_8
  linear_combination hr

theorem publicBatchWrapper86_f3396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 39) = a (.wire 4 27) * a (.virt 562) := by
  have c23313 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23314 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23315 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_9
  simp only [← c23313, ← c23314, ← c23315] at e_357_9
  have hr := e_357_9
  linear_combination hr

theorem publicBatchWrapper86_f3397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 43) = a (.wire 4 27) * a (.virt 563) := by
  have c23316 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23317 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23318 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_10
  simp only [← c23316, ← c23317, ← c23318] at e_357_10
  have hr := e_357_10
  linear_combination hr

theorem publicBatchWrapper86_f3398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 47) = a (.wire 4 27) * a (.virt 564) := by
  have c23319 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23320 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23321 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_11
  simp only [← c23319, ← c23320, ← c23321] at e_357_11
  have hr := e_357_11
  linear_combination hr

theorem publicBatchWrapper86_f3399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 51) = a (.wire 4 27) * a (.virt 565) := by
  have c23322 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23323 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23324 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_12
  simp only [← c23322, ← c23323, ← c23324] at e_357_12
  have hr := e_357_12
  linear_combination hr

theorem publicBatchWrapper86_f3400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 55) = a (.wire 4 27) * a (.virt 566) := by
  have c23325 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23326 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23327 := (publicBatchWrapper86_copies728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_357_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_13
  simp only [← c23325, ← c23326, ← c23327] at e_357_13
  have hr := e_357_13
  linear_combination hr

theorem publicBatchWrapper86_f3401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 59) = a (.wire 4 27) * a (.virt 567) := by
  have c23328 := (publicBatchWrapper86_copies729 a h).1
  have c23329 := (publicBatchWrapper86_copies729 a h).2.1
  have c23330 := (publicBatchWrapper86_copies729 a h).2.2.1
  have e_357_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_14
  simp only [← c23328, ← c23329, ← c23330] at e_357_14
  have hr := e_357_14
  linear_combination hr

theorem publicBatchWrapper86_f3402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 63) = a (.wire 4 27) * a (.virt 568) := by
  have c23331 := (publicBatchWrapper86_copies729 a h).2.2.2.1
  have c23332 := (publicBatchWrapper86_copies729 a h).2.2.2.2.1
  have c23333 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.1
  have e_357_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_15
  simp only [← c23331, ← c23332, ← c23333] at e_357_15
  have hr := e_357_15
  linear_combination hr

theorem publicBatchWrapper86_f3403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 67) = a (.wire 4 27) * a (.virt 569) := by
  have c23334 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.1
  have c23335 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.1
  have c23336 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.1
  have e_357_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_16
  simp only [← c23334, ← c23335, ← c23336] at e_357_16
  have hr := e_357_16
  linear_combination hr

theorem publicBatchWrapper86_f3404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 71) = a (.wire 4 63) * a (.virt 610) := by
  have c23337 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.1
  have c23338 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23339 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_17
  simp only [← c23337, ← c23338, ← c23339] at e_357_17
  have hr := e_357_17
  linear_combination hr

theorem publicBatchWrapper86_f3405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 75) = a (.wire 4 63) * a (.virt 611) := by
  have c23340 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23341 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23342 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_18
  simp only [← c23340, ← c23341, ← c23342] at e_357_18
  have hr := e_357_18
  linear_combination hr

theorem publicBatchWrapper86_f3406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 357 79) = a (.wire 4 63) * a (.virt 612) := by
  have c23343 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23344 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23345 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_357_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row357 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_357_19
  simp only [← c23343, ← c23344, ← c23345] at e_357_19
  have hr := e_357_19
  linear_combination hr

theorem publicBatchWrapper86_f3407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 3) = a (.wire 4 63) * a (.virt 613) := by
  have c23346 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23347 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23348 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_0
  simp only [← c23346, ← c23347, ← c23348] at e_358_0
  have hr := e_358_0
  linear_combination hr

theorem publicBatchWrapper86_f3408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 7) = a (.wire 4 63) * a (.virt 614) := by
  have c23349 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23350 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23351 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_1
  simp only [← c23349, ← c23350, ← c23351] at e_358_1
  have hr := e_358_1
  linear_combination hr

theorem publicBatchWrapper86_f3409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 11) = a (.wire 4 63) * a (.virt 615) := by
  have c23352 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23353 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23354 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_2
  simp only [← c23352, ← c23353, ← c23354] at e_358_2
  have hr := e_358_2
  linear_combination hr

theorem publicBatchWrapper86_f3410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 15) = a (.wire 4 63) * a (.virt 616) := by
  have c23355 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23356 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23357 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_3
  simp only [← c23355, ← c23356, ← c23357] at e_358_3
  have hr := e_358_3
  linear_combination hr

theorem publicBatchWrapper86_f3411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 19) = a (.wire 4 63) * a (.virt 617) := by
  have c23358 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23359 := (publicBatchWrapper86_copies729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23360 := (publicBatchWrapper86_copies730 a h).1
  have e_358_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_4
  simp only [← c23358, ← c23359, ← c23360] at e_358_4
  have hr := e_358_4
  linear_combination hr

theorem publicBatchWrapper86_f3412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 23) = a (.wire 4 63) * a (.virt 618) := by
  have c23361 := (publicBatchWrapper86_copies730 a h).2.1
  have c23362 := (publicBatchWrapper86_copies730 a h).2.2.1
  have c23363 := (publicBatchWrapper86_copies730 a h).2.2.2.1
  have e_358_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_5
  simp only [← c23361, ← c23362, ← c23363] at e_358_5
  have hr := e_358_5
  linear_combination hr

theorem publicBatchWrapper86_f3413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 27) = a (.wire 4 63) * a (.virt 619) := by
  have c23364 := (publicBatchWrapper86_copies730 a h).2.2.2.2.1
  have c23365 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.1
  have c23366 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.1
  have e_358_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_6
  simp only [← c23364, ← c23365, ← c23366] at e_358_6
  have hr := e_358_6
  linear_combination hr

theorem publicBatchWrapper86_f3414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 31) = a (.wire 4 63) * a (.virt 620) := by
  have c23367 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.1
  have c23368 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.1
  have c23369 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.1
  have e_358_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_7
  simp only [← c23367, ← c23368, ← c23369] at e_358_7
  have hr := e_358_7
  linear_combination hr

theorem publicBatchWrapper86_f3415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 35) = a (.wire 4 63) * a (.virt 621) := by
  have c23370 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23371 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23372 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_8
  simp only [← c23370, ← c23371, ← c23372] at e_358_8
  have hr := e_358_8
  linear_combination hr

theorem publicBatchWrapper86_f3416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 39) = a (.wire 4 63) * a (.virt 622) := by
  have c23373 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23374 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23375 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_9
  simp only [← c23373, ← c23374, ← c23375] at e_358_9
  have hr := e_358_9
  linear_combination hr

theorem publicBatchWrapper86_f3417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 43) = a (.wire 4 63) * a (.virt 623) := by
  have c23376 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23377 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23378 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_10
  simp only [← c23376, ← c23377, ← c23378] at e_358_10
  have hr := e_358_10
  linear_combination hr

theorem publicBatchWrapper86_f3418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 47) = a (.wire 4 63) * a (.virt 624) := by
  have c23379 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23380 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23381 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_11
  simp only [← c23379, ← c23380, ← c23381] at e_358_11
  have hr := e_358_11
  linear_combination hr

theorem publicBatchWrapper86_f3419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 51) = a (.wire 4 63) * a (.virt 625) := by
  have c23382 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23383 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23384 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_12
  simp only [← c23382, ← c23383, ← c23384] at e_358_12
  have hr := e_358_12
  linear_combination hr

theorem publicBatchWrapper86_f3420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 55) = a (.wire 4 63) * a (.virt 626) := by
  have c23385 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23386 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23387 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_13
  simp only [← c23385, ← c23386, ← c23387] at e_358_13
  have hr := e_358_13
  linear_combination hr

theorem publicBatchWrapper86_f3421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 59) = a (.wire 4 63) * a (.virt 627) := by
  have c23388 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23389 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23390 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_14
  simp only [← c23388, ← c23389, ← c23390] at e_358_14
  have hr := e_358_14
  linear_combination hr

theorem publicBatchWrapper86_f3422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 63) = a (.wire 4 63) * a (.virt 628) := by
  have c23391 := (publicBatchWrapper86_copies730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23392 := (publicBatchWrapper86_copies731 a h).1
  have c23393 := (publicBatchWrapper86_copies731 a h).2.1
  have e_358_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_15
  simp only [← c23391, ← c23392, ← c23393] at e_358_15
  have hr := e_358_15
  linear_combination hr

theorem publicBatchWrapper86_f3423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 67) = a (.wire 4 63) * a (.virt 629) := by
  have c23394 := (publicBatchWrapper86_copies731 a h).2.2.1
  have c23395 := (publicBatchWrapper86_copies731 a h).2.2.2.1
  have c23396 := (publicBatchWrapper86_copies731 a h).2.2.2.2.1
  have e_358_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_16
  simp only [← c23394, ← c23395, ← c23396] at e_358_16
  have hr := e_358_16
  linear_combination hr

theorem publicBatchWrapper86_f3424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 71) = a (.wire 4 63) * a (.virt 630) := by
  have c23397 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.1
  have c23398 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.1
  have c23399 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.1
  have e_358_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_17
  simp only [← c23397, ← c23398, ← c23399] at e_358_17
  have hr := e_358_17
  linear_combination hr

theorem publicBatchWrapper86_f3425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 75) = a (.wire 4 63) * a (.virt 631) := by
  have c23400 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.1
  have c23401 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.1
  have c23402 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_358_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_18
  simp only [← c23400, ← c23401, ← c23402] at e_358_18
  have hr := e_358_18
  linear_combination hr

theorem publicBatchWrapper86_f3426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 358 79) = a (.wire 4 63) * a (.virt 632) := by
  have c23403 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23404 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23405 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_358_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row358 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_358_19
  simp only [← c23403, ← c23404, ← c23405] at e_358_19
  have hr := e_358_19
  linear_combination hr

theorem publicBatchWrapper86_f3427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 3) = a (.wire 4 63) * a (.virt 633) := by
  have c23406 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23407 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23408 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_0
  simp only [← c23406, ← c23407, ← c23408] at e_359_0
  have hr := e_359_0
  linear_combination hr

theorem publicBatchWrapper86_f3428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 7) = a (.wire 4 63) * a (.virt 634) := by
  have c23409 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23410 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23411 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_1
  simp only [← c23409, ← c23410, ← c23411] at e_359_1
  have hr := e_359_1
  linear_combination hr

theorem publicBatchWrapper86_f3429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 11) = a (.wire 4 63) * a (.virt 635) := by
  have c23412 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23413 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23414 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_2
  simp only [← c23412, ← c23413, ← c23414] at e_359_2
  have hr := e_359_2
  linear_combination hr

theorem publicBatchWrapper86_f3430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 15) = a (.wire 4 63) * a (.virt 636) := by
  have c23415 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23416 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23417 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_3
  simp only [← c23415, ← c23416, ← c23417] at e_359_3
  have hr := e_359_3
  linear_combination hr

theorem publicBatchWrapper86_f3431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 19) = a (.wire 4 63) * a (.virt 637) := by
  have c23418 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23419 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23420 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_4
  simp only [← c23418, ← c23419, ← c23420] at e_359_4
  have hr := e_359_4
  linear_combination hr

theorem publicBatchWrapper86_f3432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 23) = a (.wire 4 63) * a (.virt 638) := by
  have c23421 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23422 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23423 := (publicBatchWrapper86_copies731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_359_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_5
  simp only [← c23421, ← c23422, ← c23423] at e_359_5
  have hr := e_359_5
  linear_combination hr

theorem publicBatchWrapper86_f3433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 27) = a (.wire 4 63) * a (.virt 639) := by
  have c23424 := (publicBatchWrapper86_copies732 a h).1
  have c23425 := (publicBatchWrapper86_copies732 a h).2.1
  have c23426 := (publicBatchWrapper86_copies732 a h).2.2.1
  have e_359_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_6
  simp only [← c23424, ← c23425, ← c23426] at e_359_6
  have hr := e_359_6
  linear_combination hr

theorem publicBatchWrapper86_f3434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 31) = a (.wire 4 63) * a (.virt 640) := by
  have c23427 := (publicBatchWrapper86_copies732 a h).2.2.2.1
  have c23428 := (publicBatchWrapper86_copies732 a h).2.2.2.2.1
  have c23429 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.1
  have e_359_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_7
  simp only [← c23427, ← c23428, ← c23429] at e_359_7
  have hr := e_359_7
  linear_combination hr

theorem publicBatchWrapper86_f3435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 35) = a (.wire 4 63) * a (.virt 641) := by
  have c23430 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.1
  have c23431 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.1
  have c23432 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.1
  have e_359_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_8
  simp only [← c23430, ← c23431, ← c23432] at e_359_8
  have hr := e_359_8
  linear_combination hr

theorem publicBatchWrapper86_f3436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 39) = a (.wire 4 63) * a (.virt 642) := by
  have c23433 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.1
  have c23434 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23435 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_9
  simp only [← c23433, ← c23434, ← c23435] at e_359_9
  have hr := e_359_9
  linear_combination hr

theorem publicBatchWrapper86_f3437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 43) = a (.wire 4 63) * a (.virt 643) := by
  have c23436 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23437 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23438 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_10
  simp only [← c23436, ← c23437, ← c23438] at e_359_10
  have hr := e_359_10
  linear_combination hr

theorem publicBatchWrapper86_f3438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 47) = a (.wire 4 63) * a (.virt 644) := by
  have c23439 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23440 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23441 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_11
  simp only [← c23439, ← c23440, ← c23441] at e_359_11
  have hr := e_359_11
  linear_combination hr

theorem publicBatchWrapper86_f3439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 51) = a (.wire 4 63) * a (.virt 645) := by
  have c23442 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23443 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23444 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_12
  simp only [← c23442, ← c23443, ← c23444] at e_359_12
  have hr := e_359_12
  linear_combination hr

theorem publicBatchWrapper86_f3440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 55) = a (.wire 4 63) * a (.virt 646) := by
  have c23445 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23446 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23447 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_13
  simp only [← c23445, ← c23446, ← c23447] at e_359_13
  have hr := e_359_13
  linear_combination hr

theorem publicBatchWrapper86_f3441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 59) = a (.wire 4 63) * a (.virt 647) := by
  have c23448 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23449 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23450 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_14
  simp only [← c23448, ← c23449, ← c23450] at e_359_14
  have hr := e_359_14
  linear_combination hr

theorem publicBatchWrapper86_f3442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 63) = a (.wire 4 63) * a (.virt 648) := by
  have c23451 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23452 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23453 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_359_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_15
  simp only [← c23451, ← c23452, ← c23453] at e_359_15
  have hr := e_359_15
  linear_combination hr

theorem publicBatchWrapper86_f3443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 67) = a (.wire 4 63) * a (.virt 649) := by
  have c23454 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23455 := (publicBatchWrapper86_copies732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23456 := (publicBatchWrapper86_copies733 a h).1
  have e_359_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_16
  simp only [← c23454, ← c23455, ← c23456] at e_359_16
  have hr := e_359_16
  linear_combination hr

theorem publicBatchWrapper86_f3444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 71) = a (.wire 4 63) * a (.virt 650) := by
  have c23457 := (publicBatchWrapper86_copies733 a h).2.1
  have c23458 := (publicBatchWrapper86_copies733 a h).2.2.1
  have c23459 := (publicBatchWrapper86_copies733 a h).2.2.2.1
  have e_359_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_17
  simp only [← c23457, ← c23458, ← c23459] at e_359_17
  have hr := e_359_17
  linear_combination hr

theorem publicBatchWrapper86_f3445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 75) = a (.wire 4 63) * a (.virt 651) := by
  have c23460 := (publicBatchWrapper86_copies733 a h).2.2.2.2.1
  have c23461 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.1
  have c23462 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.1
  have e_359_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_18
  simp only [← c23460, ← c23461, ← c23462] at e_359_18
  have hr := e_359_18
  linear_combination hr

theorem publicBatchWrapper86_f3446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 359 79) = a (.wire 4 63) * a (.virt 652) := by
  have c23463 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.1
  have c23464 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.1
  have c23465 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.1
  have e_359_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row359 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_359_19
  simp only [← c23463, ← c23464, ← c23465] at e_359_19
  have hr := e_359_19
  linear_combination hr

theorem publicBatchWrapper86_f3447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 3) = a (.wire 4 63) * a (.virt 653) := by
  have c23466 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23467 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23468 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_0
  simp only [← c23466, ← c23467, ← c23468] at e_360_0
  have hr := e_360_0
  linear_combination hr

theorem publicBatchWrapper86_f3448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 7) = a (.wire 4 63) * a (.virt 654) := by
  have c23469 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23470 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23471 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_1
  simp only [← c23469, ← c23470, ← c23471] at e_360_1
  have hr := e_360_1
  linear_combination hr

theorem publicBatchWrapper86_f3449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 11) = a (.wire 4 63) * a (.virt 655) := by
  have c23472 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23473 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23474 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_2
  simp only [← c23472, ← c23473, ← c23474] at e_360_2
  have hr := e_360_2
  linear_combination hr

theorem publicBatchWrapper86_f3450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 15) = a (.wire 4 63) * a (.virt 656) := by
  have c23475 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23476 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23477 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_3
  simp only [← c23475, ← c23476, ← c23477] at e_360_3
  have hr := e_360_3
  linear_combination hr

theorem publicBatchWrapper86_f3451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 19) = a (.wire 4 63) * a (.virt 657) := by
  have c23478 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23479 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23480 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_4
  simp only [← c23478, ← c23479, ← c23480] at e_360_4
  have hr := e_360_4
  linear_combination hr

theorem publicBatchWrapper86_f3452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 23) = a (.wire 4 63) * a (.virt 658) := by
  have c23481 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23482 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23483 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_5
  simp only [← c23481, ← c23482, ← c23483] at e_360_5
  have hr := e_360_5
  linear_combination hr

theorem publicBatchWrapper86_f3453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 27) = a (.wire 4 63) * a (.virt 659) := by
  have c23484 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23485 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23486 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_6
  simp only [← c23484, ← c23485, ← c23486] at e_360_6
  have hr := e_360_6
  linear_combination hr

theorem publicBatchWrapper86_f3454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 31) = a (.wire 4 63) * a (.virt 660) := by
  have c23487 := (publicBatchWrapper86_copies733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23488 := (publicBatchWrapper86_copies734 a h).1
  have c23489 := (publicBatchWrapper86_copies734 a h).2.1
  have e_360_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_7
  simp only [← c23487, ← c23488, ← c23489] at e_360_7
  have hr := e_360_7
  linear_combination hr

theorem publicBatchWrapper86_f3455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 35) = a (.wire 4 63) * a (.virt 661) := by
  have c23490 := (publicBatchWrapper86_copies734 a h).2.2.1
  have c23491 := (publicBatchWrapper86_copies734 a h).2.2.2.1
  have c23492 := (publicBatchWrapper86_copies734 a h).2.2.2.2.1
  have e_360_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_8
  simp only [← c23490, ← c23491, ← c23492] at e_360_8
  have hr := e_360_8
  linear_combination hr

theorem publicBatchWrapper86_f3456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 39) = a (.wire 4 63) * a (.virt 662) := by
  have c23493 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.1
  have c23494 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.1
  have c23495 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.1
  have e_360_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_9
  simp only [← c23493, ← c23494, ← c23495] at e_360_9
  have hr := e_360_9
  linear_combination hr

theorem publicBatchWrapper86_f3457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 43) = a (.wire 4 63) * a (.virt 663) := by
  have c23496 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.1
  have c23497 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.1
  have c23498 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_360_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_10
  simp only [← c23496, ← c23497, ← c23498] at e_360_10
  have hr := e_360_10
  linear_combination hr

theorem publicBatchWrapper86_f3458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 47) = a (.wire 4 63) * a (.virt 664) := by
  have c23499 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23500 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23501 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_11
  simp only [← c23499, ← c23500, ← c23501] at e_360_11
  have hr := e_360_11
  linear_combination hr

theorem publicBatchWrapper86_f3459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 51) = a (.wire 4 63) * a (.virt 665) := by
  have c23502 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23503 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23504 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_12
  simp only [← c23502, ← c23503, ← c23504] at e_360_12
  have hr := e_360_12
  linear_combination hr

theorem publicBatchWrapper86_f3460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 55) = a (.wire 4 63) * a (.virt 666) := by
  have c23505 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23506 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23507 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_13
  simp only [← c23505, ← c23506, ← c23507] at e_360_13
  have hr := e_360_13
  linear_combination hr

theorem publicBatchWrapper86_f3461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 59) = a (.wire 4 63) * a (.virt 667) := by
  have c23508 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23509 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23510 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_14
  simp only [← c23508, ← c23509, ← c23510] at e_360_14
  have hr := e_360_14
  linear_combination hr

theorem publicBatchWrapper86_f3462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 63) = a (.wire 4 63) * a (.virt 668) := by
  have c23511 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23512 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23513 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_15
  simp only [← c23511, ← c23512, ← c23513] at e_360_15
  have hr := e_360_15
  linear_combination hr

theorem publicBatchWrapper86_f3463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 67) = a (.wire 4 63) * a (.virt 669) := by
  have c23514 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23515 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23516 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_360_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_16
  simp only [← c23514, ← c23515, ← c23516] at e_360_16
  have hr := e_360_16
  linear_combination hr

theorem publicBatchWrapper86_f3464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 71) = a (.wire 4 63) * a (.virt 670) := by
  have c23517 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23518 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23519 := (publicBatchWrapper86_copies734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_360_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_17
  simp only [← c23517, ← c23518, ← c23519] at e_360_17
  have hr := e_360_17
  linear_combination hr

theorem publicBatchWrapper86_f3465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 75) = a (.wire 4 63) * a (.virt 671) := by
  have c23520 := (publicBatchWrapper86_copies735 a h).1
  have c23521 := (publicBatchWrapper86_copies735 a h).2.1
  have c23522 := (publicBatchWrapper86_copies735 a h).2.2.1
  have e_360_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_18
  simp only [← c23520, ← c23521, ← c23522] at e_360_18
  have hr := e_360_18
  linear_combination hr

theorem publicBatchWrapper86_f3466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 360 79) = a (.wire 4 63) * a (.virt 672) := by
  have c23523 := (publicBatchWrapper86_copies735 a h).2.2.2.1
  have c23524 := (publicBatchWrapper86_copies735 a h).2.2.2.2.1
  have c23525 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.1
  have e_360_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row360 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_360_19
  simp only [← c23523, ← c23524, ← c23525] at e_360_19
  have hr := e_360_19
  linear_combination hr

theorem publicBatchWrapper86_f3467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 3) = a (.wire 4 63) * a (.virt 673) := by
  have c23526 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.1
  have c23527 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.1
  have c23528 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.1
  have e_361_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_0
  simp only [← c23526, ← c23527, ← c23528] at e_361_0
  have hr := e_361_0
  linear_combination hr

theorem publicBatchWrapper86_f3468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 7) = a (.wire 4 63) * a (.virt 674) := by
  have c23529 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.1
  have c23530 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23531 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_1
  simp only [← c23529, ← c23530, ← c23531] at e_361_1
  have hr := e_361_1
  linear_combination hr

theorem publicBatchWrapper86_f3469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 11) = a (.wire 4 63) * a (.virt 675) := by
  have c23532 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23533 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23534 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_2
  simp only [← c23532, ← c23533, ← c23534] at e_361_2
  have hr := e_361_2
  linear_combination hr

theorem publicBatchWrapper86_f3470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 15) = a (.wire 4 63) * a (.virt 676) := by
  have c23535 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23536 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23537 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_3
  simp only [← c23535, ← c23536, ← c23537] at e_361_3
  have hr := e_361_3
  linear_combination hr

theorem publicBatchWrapper86_f3471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 19) = a (.wire 4 63) * a (.virt 677) := by
  have c23538 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23539 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23540 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_4
  simp only [← c23538, ← c23539, ← c23540] at e_361_4
  have hr := e_361_4
  linear_combination hr

theorem publicBatchWrapper86_f3472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 23) = a (.wire 4 63) * a (.virt 678) := by
  have c23541 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23542 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23543 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_5
  simp only [← c23541, ← c23542, ← c23543] at e_361_5
  have hr := e_361_5
  linear_combination hr

theorem publicBatchWrapper86_f3473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 27) = a (.wire 4 63) * a (.virt 679) := by
  have c23544 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23545 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23546 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_6
  simp only [← c23544, ← c23545, ← c23546] at e_361_6
  have hr := e_361_6
  linear_combination hr

theorem publicBatchWrapper86_f3474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 31) = a (.wire 4 63) * a (.virt 680) := by
  have c23547 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23548 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23549 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_7
  simp only [← c23547, ← c23548, ← c23549] at e_361_7
  have hr := e_361_7
  linear_combination hr

theorem publicBatchWrapper86_f3475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 35) = a (.wire 4 63) * a (.virt 681) := by
  have c23550 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23551 := (publicBatchWrapper86_copies735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23552 := (publicBatchWrapper86_copies736 a h).1
  have e_361_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_8
  simp only [← c23550, ← c23551, ← c23552] at e_361_8
  have hr := e_361_8
  linear_combination hr

theorem publicBatchWrapper86_f3476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 39) = a (.wire 4 63) * a (.virt 682) := by
  have c23553 := (publicBatchWrapper86_copies736 a h).2.1
  have c23554 := (publicBatchWrapper86_copies736 a h).2.2.1
  have c23555 := (publicBatchWrapper86_copies736 a h).2.2.2.1
  have e_361_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_9
  simp only [← c23553, ← c23554, ← c23555] at e_361_9
  have hr := e_361_9
  linear_combination hr

theorem publicBatchWrapper86_f3477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 43) = a (.wire 4 63) * a (.virt 683) := by
  have c23556 := (publicBatchWrapper86_copies736 a h).2.2.2.2.1
  have c23557 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.1
  have c23558 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.1
  have e_361_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_10
  simp only [← c23556, ← c23557, ← c23558] at e_361_10
  have hr := e_361_10
  linear_combination hr

theorem publicBatchWrapper86_f3478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 47) = a (.wire 4 63) * a (.virt 684) := by
  have c23559 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.1
  have c23560 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.1
  have c23561 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.1
  have e_361_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_11
  simp only [← c23559, ← c23560, ← c23561] at e_361_11
  have hr := e_361_11
  linear_combination hr

theorem publicBatchWrapper86_f3479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 51) = a (.wire 4 63) * a (.virt 685) := by
  have c23562 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23563 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23564 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_12
  simp only [← c23562, ← c23563, ← c23564] at e_361_12
  have hr := e_361_12
  linear_combination hr

theorem publicBatchWrapper86_f3480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 55) = a (.wire 4 63) * a (.virt 686) := by
  have c23565 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23566 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23567 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_13
  simp only [← c23565, ← c23566, ← c23567] at e_361_13
  have hr := e_361_13
  linear_combination hr

theorem publicBatchWrapper86_f3481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 59) = a (.wire 4 63) * a (.virt 687) := by
  have c23568 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23569 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23570 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_14
  simp only [← c23568, ← c23569, ← c23570] at e_361_14
  have hr := e_361_14
  linear_combination hr

theorem publicBatchWrapper86_f3482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 63) = a (.wire 4 63) * a (.virt 688) := by
  have c23571 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23572 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23573 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_15
  simp only [← c23571, ← c23572, ← c23573] at e_361_15
  have hr := e_361_15
  linear_combination hr

theorem publicBatchWrapper86_f3483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 67) = a (.wire 4 63) * a (.virt 689) := by
  have c23574 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23575 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23576 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_16
  simp only [← c23574, ← c23575, ← c23576] at e_361_16
  have hr := e_361_16
  linear_combination hr

theorem publicBatchWrapper86_f3484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 71) = a (.wire 4 63) * a (.virt 690) := by
  have c23577 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23578 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23579 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_17
  simp only [← c23577, ← c23578, ← c23579] at e_361_17
  have hr := e_361_17
  linear_combination hr

theorem publicBatchWrapper86_f3485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 75) = a (.wire 4 63) * a (.virt 691) := by
  have c23580 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23581 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23582 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_361_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_18
  simp only [← c23580, ← c23581, ← c23582] at e_361_18
  have hr := e_361_18
  linear_combination hr

theorem publicBatchWrapper86_f3486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 361 79) = a (.wire 4 63) * a (.virt 692) := by
  have c23583 := (publicBatchWrapper86_copies736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23584 := (publicBatchWrapper86_copies737 a h).1
  have c23585 := (publicBatchWrapper86_copies737 a h).2.1
  have e_361_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row361 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_361_19
  simp only [← c23583, ← c23584, ← c23585] at e_361_19
  have hr := e_361_19
  linear_combination hr

theorem publicBatchWrapper86_f3487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 3) = a (.wire 4 63) * a (.virt 693) := by
  have c23586 := (publicBatchWrapper86_copies737 a h).2.2.1
  have c23587 := (publicBatchWrapper86_copies737 a h).2.2.2.1
  have c23588 := (publicBatchWrapper86_copies737 a h).2.2.2.2.1
  have e_362_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_0
  simp only [← c23586, ← c23587, ← c23588] at e_362_0
  have hr := e_362_0
  linear_combination hr

theorem publicBatchWrapper86_f3488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 7) = a (.wire 4 63) * a (.virt 694) := by
  have c23589 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.1
  have c23590 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.1
  have c23591 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.1
  have e_362_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_1
  simp only [← c23589, ← c23590, ← c23591] at e_362_1
  have hr := e_362_1
  linear_combination hr

theorem publicBatchWrapper86_f3489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 11) = a (.wire 4 63) * a (.virt 695) := by
  have c23592 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.1
  have c23593 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.1
  have c23594 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_362_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_2
  simp only [← c23592, ← c23593, ← c23594] at e_362_2
  have hr := e_362_2
  linear_combination hr

theorem publicBatchWrapper86_f3490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 15) = a (.wire 4 63) * a (.virt 696) := by
  have c23595 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23596 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23597 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_3
  simp only [← c23595, ← c23596, ← c23597] at e_362_3
  have hr := e_362_3
  linear_combination hr

theorem publicBatchWrapper86_f3491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 19) = a (.wire 4 63) * a (.virt 697) := by
  have c23598 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23599 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23600 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_4
  simp only [← c23598, ← c23599, ← c23600] at e_362_4
  have hr := e_362_4
  linear_combination hr

theorem publicBatchWrapper86_f3492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 23) = a (.wire 4 63) * a (.virt 698) := by
  have c23601 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23602 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23603 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_5
  simp only [← c23601, ← c23602, ← c23603] at e_362_5
  have hr := e_362_5
  linear_combination hr

theorem publicBatchWrapper86_f3493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 27) = a (.wire 4 63) * a (.virt 699) := by
  have c23604 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23605 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23606 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_6
  simp only [← c23604, ← c23605, ← c23606] at e_362_6
  have hr := e_362_6
  linear_combination hr

theorem publicBatchWrapper86_f3494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 31) = a (.wire 4 63) * a (.virt 700) := by
  have c23607 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23608 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23609 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_7
  simp only [← c23607, ← c23608, ← c23609] at e_362_7
  have hr := e_362_7
  linear_combination hr

theorem publicBatchWrapper86_f3495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 35) = a (.wire 4 63) * a (.virt 701) := by
  have c23610 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23611 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23612 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_8
  simp only [← c23610, ← c23611, ← c23612] at e_362_8
  have hr := e_362_8
  linear_combination hr

theorem publicBatchWrapper86_f3496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 39) = a (.wire 4 63) * a (.virt 702) := by
  have c23613 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23614 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23615 := (publicBatchWrapper86_copies737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_362_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_9
  simp only [← c23613, ← c23614, ← c23615] at e_362_9
  have hr := e_362_9
  linear_combination hr

theorem publicBatchWrapper86_f3497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 43) = a (.wire 4 63) * a (.virt 703) := by
  have c23616 := (publicBatchWrapper86_copies738 a h).1
  have c23617 := (publicBatchWrapper86_copies738 a h).2.1
  have c23618 := (publicBatchWrapper86_copies738 a h).2.2.1
  have e_362_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_10
  simp only [← c23616, ← c23617, ← c23618] at e_362_10
  have hr := e_362_10
  linear_combination hr

theorem publicBatchWrapper86_f3498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 47) = a (.wire 4 63) * a (.virt 704) := by
  have c23619 := (publicBatchWrapper86_copies738 a h).2.2.2.1
  have c23620 := (publicBatchWrapper86_copies738 a h).2.2.2.2.1
  have c23621 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.1
  have e_362_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_11
  simp only [← c23619, ← c23620, ← c23621] at e_362_11
  have hr := e_362_11
  linear_combination hr

theorem publicBatchWrapper86_f3499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 51) = a (.wire 4 63) * a (.virt 705) := by
  have c23622 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.1
  have c23623 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.1
  have c23624 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.1
  have e_362_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_12
  simp only [← c23622, ← c23623, ← c23624] at e_362_12
  have hr := e_362_12
  linear_combination hr

theorem publicBatchWrapper86_f3500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 55) = a (.wire 4 63) * a (.virt 706) := by
  have c23625 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.1
  have c23626 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23627 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_13
  simp only [← c23625, ← c23626, ← c23627] at e_362_13
  have hr := e_362_13
  linear_combination hr

theorem publicBatchWrapper86_f3501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 59) = a (.wire 4 63) * a (.virt 707) := by
  have c23628 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23629 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23630 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_14
  simp only [← c23628, ← c23629, ← c23630] at e_362_14
  have hr := e_362_14
  linear_combination hr

theorem publicBatchWrapper86_f3502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 63) = a (.wire 4 63) * a (.virt 708) := by
  have c23631 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23632 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23633 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_15
  simp only [← c23631, ← c23632, ← c23633] at e_362_15
  have hr := e_362_15
  linear_combination hr

theorem publicBatchWrapper86_f3503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 67) = a (.wire 4 63) * a (.virt 709) := by
  have c23634 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23635 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23636 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_16
  simp only [← c23634, ← c23635, ← c23636] at e_362_16
  have hr := e_362_16
  linear_combination hr

theorem publicBatchWrapper86_f3504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 71) = a (.wire 4 63) * a (.virt 710) := by
  have c23637 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23638 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23639 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_17
  simp only [← c23637, ← c23638, ← c23639] at e_362_17
  have hr := e_362_17
  linear_combination hr

theorem publicBatchWrapper86_f3505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 75) = a (.wire 4 63) * a (.virt 711) := by
  have c23640 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23641 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23642 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_18
  simp only [← c23640, ← c23641, ← c23642] at e_362_18
  have hr := e_362_18
  linear_combination hr

theorem publicBatchWrapper86_f3506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 362 79) = a (.wire 4 63) * a (.virt 712) := by
  have c23643 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23644 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23645 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_362_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row362 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_362_19
  simp only [← c23643, ← c23644, ← c23645] at e_362_19
  have hr := e_362_19
  linear_combination hr

theorem publicBatchWrapper86_f3507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 3) = a (.wire 4 63) * a (.virt 713) := by
  have c23646 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23647 := (publicBatchWrapper86_copies738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23648 := (publicBatchWrapper86_copies739 a h).1
  have e_363_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_0
  simp only [← c23646, ← c23647, ← c23648] at e_363_0
  have hr := e_363_0
  linear_combination hr

theorem publicBatchWrapper86_f3508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 7) = a (.wire 4 63) * a (.virt 714) := by
  have c23649 := (publicBatchWrapper86_copies739 a h).2.1
  have c23650 := (publicBatchWrapper86_copies739 a h).2.2.1
  have c23651 := (publicBatchWrapper86_copies739 a h).2.2.2.1
  have e_363_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_1
  simp only [← c23649, ← c23650, ← c23651] at e_363_1
  have hr := e_363_1
  linear_combination hr

theorem publicBatchWrapper86_f3509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 11) = a (.wire 4 63) * a (.virt 715) := by
  have c23652 := (publicBatchWrapper86_copies739 a h).2.2.2.2.1
  have c23653 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.1
  have c23654 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.1
  have e_363_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_2
  simp only [← c23652, ← c23653, ← c23654] at e_363_2
  have hr := e_363_2
  linear_combination hr

theorem publicBatchWrapper86_f3510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 15) = a (.wire 4 63) * a (.virt 716) := by
  have c23655 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.1
  have c23656 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.1
  have c23657 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.1
  have e_363_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_3
  simp only [← c23655, ← c23656, ← c23657] at e_363_3
  have hr := e_363_3
  linear_combination hr

theorem publicBatchWrapper86_f3511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 19) = a (.wire 4 63) * a (.virt 717) := by
  have c23658 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23659 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23660 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_4
  simp only [← c23658, ← c23659, ← c23660] at e_363_4
  have hr := e_363_4
  linear_combination hr

theorem publicBatchWrapper86_f3512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 23) = a (.wire 4 63) * a (.virt 718) := by
  have c23661 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23662 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23663 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_5
  simp only [← c23661, ← c23662, ← c23663] at e_363_5
  have hr := e_363_5
  linear_combination hr

theorem publicBatchWrapper86_f3513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 27) = a (.wire 4 63) * a (.virt 719) := by
  have c23664 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23665 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23666 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_6
  simp only [← c23664, ← c23665, ← c23666] at e_363_6
  have hr := e_363_6
  linear_combination hr

theorem publicBatchWrapper86_f3514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 31) = a (.wire 4 63) * a (.virt 720) := by
  have c23667 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23668 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23669 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_7
  simp only [← c23667, ← c23668, ← c23669] at e_363_7
  have hr := e_363_7
  linear_combination hr

theorem publicBatchWrapper86_f3515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 35) = a (.wire 4 63) * a (.virt 721) := by
  have c23670 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23671 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23672 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_8
  simp only [← c23670, ← c23671, ← c23672] at e_363_8
  have hr := e_363_8
  linear_combination hr

theorem publicBatchWrapper86_f3516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 39) = a (.wire 4 63) * a (.virt 722) := by
  have c23673 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23674 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23675 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_9
  simp only [← c23673, ← c23674, ← c23675] at e_363_9
  have hr := e_363_9
  linear_combination hr

theorem publicBatchWrapper86_f3517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 43) = a (.wire 4 63) * a (.virt 723) := by
  have c23676 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23677 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23678 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_10
  simp only [← c23676, ← c23677, ← c23678] at e_363_10
  have hr := e_363_10
  linear_combination hr

theorem publicBatchWrapper86_f3518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 47) = a (.wire 4 63) * a (.virt 724) := by
  have c23679 := (publicBatchWrapper86_copies739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23680 := (publicBatchWrapper86_copies740 a h).1
  have c23681 := (publicBatchWrapper86_copies740 a h).2.1
  have e_363_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_11
  simp only [← c23679, ← c23680, ← c23681] at e_363_11
  have hr := e_363_11
  linear_combination hr

theorem publicBatchWrapper86_f3519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 51) = a (.wire 4 63) * a (.virt 725) := by
  have c23682 := (publicBatchWrapper86_copies740 a h).2.2.1
  have c23683 := (publicBatchWrapper86_copies740 a h).2.2.2.1
  have c23684 := (publicBatchWrapper86_copies740 a h).2.2.2.2.1
  have e_363_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_12
  simp only [← c23682, ← c23683, ← c23684] at e_363_12
  have hr := e_363_12
  linear_combination hr

theorem publicBatchWrapper86_f3520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 55) = a (.wire 4 63) * a (.virt 726) := by
  have c23685 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.1
  have c23686 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.1
  have c23687 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.1
  have e_363_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_13
  simp only [← c23685, ← c23686, ← c23687] at e_363_13
  have hr := e_363_13
  linear_combination hr

theorem publicBatchWrapper86_f3521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 59) = a (.wire 4 63) * a (.virt 727) := by
  have c23688 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.1
  have c23689 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.1
  have c23690 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_363_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_14
  simp only [← c23688, ← c23689, ← c23690] at e_363_14
  have hr := e_363_14
  linear_combination hr

theorem publicBatchWrapper86_f3522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 63) = a (.wire 4 63) * a (.virt 728) := by
  have c23691 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23692 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23693 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_15
  simp only [← c23691, ← c23692, ← c23693] at e_363_15
  have hr := e_363_15
  linear_combination hr

theorem publicBatchWrapper86_f3523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 67) = a (.wire 4 63) * a (.virt 729) := by
  have c23694 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23695 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23696 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_16
  simp only [← c23694, ← c23695, ← c23696] at e_363_16
  have hr := e_363_16
  linear_combination hr

theorem publicBatchWrapper86_f3524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 71) = a (.wire 4 63) * a (.virt 730) := by
  have c23697 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23698 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23699 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_17
  simp only [← c23697, ← c23698, ← c23699] at e_363_17
  have hr := e_363_17
  linear_combination hr

theorem publicBatchWrapper86_f3525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 75) = a (.wire 4 63) * a (.virt 731) := by
  have c23700 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23701 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23702 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_18
  simp only [← c23700, ← c23701, ← c23702] at e_363_18
  have hr := e_363_18
  linear_combination hr

theorem publicBatchWrapper86_f3526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 363 79) = a (.wire 4 63) * a (.virt 732) := by
  have c23703 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23704 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23705 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_363_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row363 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_363_19
  simp only [← c23703, ← c23704, ← c23705] at e_363_19
  have hr := e_363_19
  linear_combination hr

theorem publicBatchWrapper86_f3527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 3) = a (.wire 4 63) * a (.virt 733) := by
  have c23706 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23707 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23708 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_0
  simp only [← c23706, ← c23707, ← c23708] at e_364_0
  have hr := e_364_0
  linear_combination hr

theorem publicBatchWrapper86_f3528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 7) = a (.wire 4 63) * a (.virt 734) := by
  have c23709 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23710 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23711 := (publicBatchWrapper86_copies740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_364_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_1
  simp only [← c23709, ← c23710, ← c23711] at e_364_1
  have hr := e_364_1
  linear_combination hr

theorem publicBatchWrapper86_f3529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 11) = a (.wire 4 63) * a (.virt 735) := by
  have c23712 := (publicBatchWrapper86_copies741 a h).1
  have c23713 := (publicBatchWrapper86_copies741 a h).2.1
  have c23714 := (publicBatchWrapper86_copies741 a h).2.2.1
  have e_364_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_2
  simp only [← c23712, ← c23713, ← c23714] at e_364_2
  have hr := e_364_2
  linear_combination hr

theorem publicBatchWrapper86_f3530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 15) = a (.wire 4 63) * a (.virt 736) := by
  have c23715 := (publicBatchWrapper86_copies741 a h).2.2.2.1
  have c23716 := (publicBatchWrapper86_copies741 a h).2.2.2.2.1
  have c23717 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.1
  have e_364_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_3
  simp only [← c23715, ← c23716, ← c23717] at e_364_3
  have hr := e_364_3
  linear_combination hr

theorem publicBatchWrapper86_f3531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 19) = a (.wire 4 63) * a (.virt 737) := by
  have c23718 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.1
  have c23719 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.1
  have c23720 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.1
  have e_364_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_4
  simp only [← c23718, ← c23719, ← c23720] at e_364_4
  have hr := e_364_4
  linear_combination hr

theorem publicBatchWrapper86_f3532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 23) = a (.wire 4 63) * a (.virt 738) := by
  have c23721 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.1
  have c23722 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23723 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_5
  simp only [← c23721, ← c23722, ← c23723] at e_364_5
  have hr := e_364_5
  linear_combination hr

theorem publicBatchWrapper86_f3533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 27) = a (.wire 4 63) * a (.virt 739) := by
  have c23724 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23725 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23726 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_6
  simp only [← c23724, ← c23725, ← c23726] at e_364_6
  have hr := e_364_6
  linear_combination hr

theorem publicBatchWrapper86_f3534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 31) = a (.wire 4 63) * a (.virt 740) := by
  have c23727 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23728 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23729 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_7
  simp only [← c23727, ← c23728, ← c23729] at e_364_7
  have hr := e_364_7
  linear_combination hr

theorem publicBatchWrapper86_f3535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 35) = a (.wire 4 63) * a (.virt 741) := by
  have c23730 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23731 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23732 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_8
  simp only [← c23730, ← c23731, ← c23732] at e_364_8
  have hr := e_364_8
  linear_combination hr

theorem publicBatchWrapper86_f3536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 39) = a (.wire 4 63) * a (.virt 742) := by
  have c23733 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23734 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23735 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_9
  simp only [← c23733, ← c23734, ← c23735] at e_364_9
  have hr := e_364_9
  linear_combination hr

theorem publicBatchWrapper86_f3537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 43) = a (.wire 4 63) * a (.virt 743) := by
  have c23736 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23737 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23738 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_10
  simp only [← c23736, ← c23737, ← c23738] at e_364_10
  have hr := e_364_10
  linear_combination hr

theorem publicBatchWrapper86_f3538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 47) = a (.wire 4 63) * a (.virt 744) := by
  have c23739 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23740 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23741 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_11
  simp only [← c23739, ← c23740, ← c23741] at e_364_11
  have hr := e_364_11
  linear_combination hr

theorem publicBatchWrapper86_f3539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 51) = a (.wire 4 63) * a (.virt 745) := by
  have c23742 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23743 := (publicBatchWrapper86_copies741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23744 := (publicBatchWrapper86_copies742 a h).1
  have e_364_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_12
  simp only [← c23742, ← c23743, ← c23744] at e_364_12
  have hr := e_364_12
  linear_combination hr

theorem publicBatchWrapper86_f3540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 55) = a (.wire 4 63) * a (.virt 746) := by
  have c23745 := (publicBatchWrapper86_copies742 a h).2.1
  have c23746 := (publicBatchWrapper86_copies742 a h).2.2.1
  have c23747 := (publicBatchWrapper86_copies742 a h).2.2.2.1
  have e_364_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_13
  simp only [← c23745, ← c23746, ← c23747] at e_364_13
  have hr := e_364_13
  linear_combination hr

theorem publicBatchWrapper86_f3541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 59) = a (.wire 4 63) * a (.virt 747) := by
  have c23748 := (publicBatchWrapper86_copies742 a h).2.2.2.2.1
  have c23749 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.1
  have c23750 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.1
  have e_364_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_14
  simp only [← c23748, ← c23749, ← c23750] at e_364_14
  have hr := e_364_14
  linear_combination hr

theorem publicBatchWrapper86_f3542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 63) = a (.wire 4 63) * a (.virt 748) := by
  have c23751 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.1
  have c23752 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.1
  have c23753 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.1
  have e_364_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_15
  simp only [← c23751, ← c23752, ← c23753] at e_364_15
  have hr := e_364_15
  linear_combination hr

theorem publicBatchWrapper86_f3543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 67) = a (.wire 4 63) * a (.virt 749) := by
  have c23754 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23755 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23756 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_16
  simp only [← c23754, ← c23755, ← c23756] at e_364_16
  have hr := e_364_16
  linear_combination hr

theorem publicBatchWrapper86_f3544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 71) = a (.wire 4 63) * a (.virt 750) := by
  have c23757 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23758 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23759 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_17
  simp only [← c23757, ← c23758, ← c23759] at e_364_17
  have hr := e_364_17
  linear_combination hr

theorem publicBatchWrapper86_f3545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 75) = a (.wire 4 63) * a (.virt 751) := by
  have c23760 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23761 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23762 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_18
  simp only [← c23760, ← c23761, ← c23762] at e_364_18
  have hr := e_364_18
  linear_combination hr

theorem publicBatchWrapper86_f3546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 364 79) = a (.wire 4 63) * a (.virt 752) := by
  have c23763 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23764 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23765 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_364_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row364 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_364_19
  simp only [← c23763, ← c23764, ← c23765] at e_364_19
  have hr := e_364_19
  linear_combination hr

theorem publicBatchWrapper86_f3547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 3) = a (.wire 4 63) * a (.virt 753) := by
  have c23766 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23767 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23768 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_0
  simp only [← c23766, ← c23767, ← c23768] at e_365_0
  have hr := e_365_0
  linear_combination hr

theorem publicBatchWrapper86_f3548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 7) = a (.wire 4 63) * a (.virt 754) := by
  have c23769 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23770 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23771 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_1
  simp only [← c23769, ← c23770, ← c23771] at e_365_1
  have hr := e_365_1
  linear_combination hr

theorem publicBatchWrapper86_f3549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 11) = a (.wire 4 63) * a (.virt 755) := by
  have c23772 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23773 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23774 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_2
  simp only [← c23772, ← c23773, ← c23774] at e_365_2
  have hr := e_365_2
  linear_combination hr

theorem publicBatchWrapper86_f3550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 15) = a (.wire 4 63) * a (.virt 756) := by
  have c23775 := (publicBatchWrapper86_copies742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23776 := (publicBatchWrapper86_copies743 a h).1
  have c23777 := (publicBatchWrapper86_copies743 a h).2.1
  have e_365_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_3
  simp only [← c23775, ← c23776, ← c23777] at e_365_3
  have hr := e_365_3
  linear_combination hr

theorem publicBatchWrapper86_f3551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 19) = a (.wire 4 63) * a (.virt 757) := by
  have c23778 := (publicBatchWrapper86_copies743 a h).2.2.1
  have c23779 := (publicBatchWrapper86_copies743 a h).2.2.2.1
  have c23780 := (publicBatchWrapper86_copies743 a h).2.2.2.2.1
  have e_365_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_4
  simp only [← c23778, ← c23779, ← c23780] at e_365_4
  have hr := e_365_4
  linear_combination hr

theorem publicBatchWrapper86_f3552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 23) = a (.wire 4 63) * a (.virt 758) := by
  have c23781 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.1
  have c23782 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.1
  have c23783 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.1
  have e_365_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_5
  simp only [← c23781, ← c23782, ← c23783] at e_365_5
  have hr := e_365_5
  linear_combination hr

theorem publicBatchWrapper86_f3553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 27) = a (.wire 4 63) * a (.virt 759) := by
  have c23784 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.1
  have c23785 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.1
  have c23786 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_365_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_6
  simp only [← c23784, ← c23785, ← c23786] at e_365_6
  have hr := e_365_6
  linear_combination hr

theorem publicBatchWrapper86_f3554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 31) = a (.wire 4 63) * a (.virt 760) := by
  have c23787 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23788 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23789 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_7
  simp only [← c23787, ← c23788, ← c23789] at e_365_7
  have hr := e_365_7
  linear_combination hr

theorem publicBatchWrapper86_f3555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 35) = a (.wire 4 63) * a (.virt 761) := by
  have c23790 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23791 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23792 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_8
  simp only [← c23790, ← c23791, ← c23792] at e_365_8
  have hr := e_365_8
  linear_combination hr

theorem publicBatchWrapper86_f3556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 39) = a (.wire 4 63) * a (.virt 762) := by
  have c23793 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23794 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23795 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_9
  simp only [← c23793, ← c23794, ← c23795] at e_365_9
  have hr := e_365_9
  linear_combination hr

theorem publicBatchWrapper86_f3557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 43) = a (.wire 4 63) * a (.virt 763) := by
  have c23796 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23797 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23798 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_10
  simp only [← c23796, ← c23797, ← c23798] at e_365_10
  have hr := e_365_10
  linear_combination hr

theorem publicBatchWrapper86_f3558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 47) = a (.wire 4 63) * a (.virt 764) := by
  have c23799 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23800 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23801 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_11
  simp only [← c23799, ← c23800, ← c23801] at e_365_11
  have hr := e_365_11
  linear_combination hr

theorem publicBatchWrapper86_f3559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 51) = a (.wire 4 63) * a (.virt 765) := by
  have c23802 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23803 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23804 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_12
  simp only [← c23802, ← c23803, ← c23804] at e_365_12
  have hr := e_365_12
  linear_combination hr

theorem publicBatchWrapper86_f3560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 55) = a (.wire 4 63) * a (.virt 766) := by
  have c23805 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23806 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23807 := (publicBatchWrapper86_copies743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_365_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_13
  simp only [← c23805, ← c23806, ← c23807] at e_365_13
  have hr := e_365_13
  linear_combination hr

theorem publicBatchWrapper86_f3561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 59) = a (.wire 4 63) * a (.virt 767) := by
  have c23808 := (publicBatchWrapper86_copies744 a h).1
  have c23809 := (publicBatchWrapper86_copies744 a h).2.1
  have c23810 := (publicBatchWrapper86_copies744 a h).2.2.1
  have e_365_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_14
  simp only [← c23808, ← c23809, ← c23810] at e_365_14
  have hr := e_365_14
  linear_combination hr

theorem publicBatchWrapper86_f3562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 63) = a (.wire 4 63) * a (.virt 768) := by
  have c23811 := (publicBatchWrapper86_copies744 a h).2.2.2.1
  have c23812 := (publicBatchWrapper86_copies744 a h).2.2.2.2.1
  have c23813 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.1
  have e_365_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_15
  simp only [← c23811, ← c23812, ← c23813] at e_365_15
  have hr := e_365_15
  linear_combination hr

theorem publicBatchWrapper86_f3563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 67) = a (.wire 4 63) * a (.virt 769) := by
  have c23814 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.1
  have c23815 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.1
  have c23816 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.1
  have e_365_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_16
  simp only [← c23814, ← c23815, ← c23816] at e_365_16
  have hr := e_365_16
  linear_combination hr

theorem publicBatchWrapper86_f3564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 71) = a (.wire 7 19) * a (.virt 810) := by
  have c23817 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.1
  have c23818 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23819 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_17
  simp only [← c23817, ← c23818, ← c23819] at e_365_17
  have hr := e_365_17
  linear_combination hr

theorem publicBatchWrapper86_f3565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 75) = a (.wire 7 19) * a (.virt 811) := by
  have c23820 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23821 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23822 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_18
  simp only [← c23820, ← c23821, ← c23822] at e_365_18
  have hr := e_365_18
  linear_combination hr

theorem publicBatchWrapper86_f3566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 365 79) = a (.wire 7 19) * a (.virt 812) := by
  have c23823 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23824 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23825 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_365_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row365 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_365_19
  simp only [← c23823, ← c23824, ← c23825] at e_365_19
  have hr := e_365_19
  linear_combination hr

theorem publicBatchWrapper86_f3567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 3) = a (.wire 7 19) * a (.virt 813) := by
  have c23826 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23827 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23828 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_0
  simp only [← c23826, ← c23827, ← c23828] at e_366_0
  have hr := e_366_0
  linear_combination hr

theorem publicBatchWrapper86_f3568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 7) = a (.wire 7 19) * a (.virt 814) := by
  have c23829 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23830 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23831 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_1
  simp only [← c23829, ← c23830, ← c23831] at e_366_1
  have hr := e_366_1
  linear_combination hr

theorem publicBatchWrapper86_f3569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 11) = a (.wire 7 19) * a (.virt 815) := by
  have c23832 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23833 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23834 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_2
  simp only [← c23832, ← c23833, ← c23834] at e_366_2
  have hr := e_366_2
  linear_combination hr

theorem publicBatchWrapper86_f3570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 15) = a (.wire 7 19) * a (.virt 816) := by
  have c23835 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23836 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23837 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_3
  simp only [← c23835, ← c23836, ← c23837] at e_366_3
  have hr := e_366_3
  linear_combination hr

theorem publicBatchWrapper86_f3571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 19) = a (.wire 7 19) * a (.virt 817) := by
  have c23838 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23839 := (publicBatchWrapper86_copies744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23840 := (publicBatchWrapper86_copies745 a h).1
  have e_366_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_4
  simp only [← c23838, ← c23839, ← c23840] at e_366_4
  have hr := e_366_4
  linear_combination hr

theorem publicBatchWrapper86_f3572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 23) = a (.wire 7 19) * a (.virt 818) := by
  have c23841 := (publicBatchWrapper86_copies745 a h).2.1
  have c23842 := (publicBatchWrapper86_copies745 a h).2.2.1
  have c23843 := (publicBatchWrapper86_copies745 a h).2.2.2.1
  have e_366_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_5
  simp only [← c23841, ← c23842, ← c23843] at e_366_5
  have hr := e_366_5
  linear_combination hr

theorem publicBatchWrapper86_f3573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 27) = a (.wire 7 19) * a (.virt 819) := by
  have c23844 := (publicBatchWrapper86_copies745 a h).2.2.2.2.1
  have c23845 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.1
  have c23846 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.1
  have e_366_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_6
  simp only [← c23844, ← c23845, ← c23846] at e_366_6
  have hr := e_366_6
  linear_combination hr

theorem publicBatchWrapper86_f3574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 31) = a (.wire 7 19) * a (.virt 820) := by
  have c23847 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.1
  have c23848 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.1
  have c23849 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.1
  have e_366_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_7
  simp only [← c23847, ← c23848, ← c23849] at e_366_7
  have hr := e_366_7
  linear_combination hr

theorem publicBatchWrapper86_f3575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 35) = a (.wire 7 19) * a (.virt 821) := by
  have c23850 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23851 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23852 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_8
  simp only [← c23850, ← c23851, ← c23852] at e_366_8
  have hr := e_366_8
  linear_combination hr

theorem publicBatchWrapper86_f3576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 39) = a (.wire 7 19) * a (.virt 822) := by
  have c23853 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23854 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23855 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_9
  simp only [← c23853, ← c23854, ← c23855] at e_366_9
  have hr := e_366_9
  linear_combination hr

theorem publicBatchWrapper86_f3577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 43) = a (.wire 7 19) * a (.virt 823) := by
  have c23856 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23857 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23858 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_10
  simp only [← c23856, ← c23857, ← c23858] at e_366_10
  have hr := e_366_10
  linear_combination hr

theorem publicBatchWrapper86_f3578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 47) = a (.wire 7 19) * a (.virt 824) := by
  have c23859 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23860 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23861 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_11
  simp only [← c23859, ← c23860, ← c23861] at e_366_11
  have hr := e_366_11
  linear_combination hr

theorem publicBatchWrapper86_f3579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 51) = a (.wire 7 19) * a (.virt 825) := by
  have c23862 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23863 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23864 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_12
  simp only [← c23862, ← c23863, ← c23864] at e_366_12
  have hr := e_366_12
  linear_combination hr

theorem publicBatchWrapper86_f3580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 55) = a (.wire 7 19) * a (.virt 826) := by
  have c23865 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23866 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23867 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_13
  simp only [← c23865, ← c23866, ← c23867] at e_366_13
  have hr := e_366_13
  linear_combination hr

theorem publicBatchWrapper86_f3581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 59) = a (.wire 7 19) * a (.virt 827) := by
  have c23868 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23869 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23870 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_14
  simp only [← c23868, ← c23869, ← c23870] at e_366_14
  have hr := e_366_14
  linear_combination hr

theorem publicBatchWrapper86_f3582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 63) = a (.wire 7 19) * a (.virt 828) := by
  have c23871 := (publicBatchWrapper86_copies745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23872 := (publicBatchWrapper86_copies746 a h).1
  have c23873 := (publicBatchWrapper86_copies746 a h).2.1
  have e_366_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_15
  simp only [← c23871, ← c23872, ← c23873] at e_366_15
  have hr := e_366_15
  linear_combination hr

theorem publicBatchWrapper86_f3583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 67) = a (.wire 7 19) * a (.virt 829) := by
  have c23874 := (publicBatchWrapper86_copies746 a h).2.2.1
  have c23875 := (publicBatchWrapper86_copies746 a h).2.2.2.1
  have c23876 := (publicBatchWrapper86_copies746 a h).2.2.2.2.1
  have e_366_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_16
  simp only [← c23874, ← c23875, ← c23876] at e_366_16
  have hr := e_366_16
  linear_combination hr

theorem publicBatchWrapper86_f3584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 71) = a (.wire 7 19) * a (.virt 830) := by
  have c23877 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.1
  have c23878 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.1
  have c23879 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.1
  have e_366_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_17
  simp only [← c23877, ← c23878, ← c23879] at e_366_17
  have hr := e_366_17
  linear_combination hr

theorem publicBatchWrapper86_f3585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 75) = a (.wire 7 19) * a (.virt 831) := by
  have c23880 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.1
  have c23881 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.1
  have c23882 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_366_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_18
  simp only [← c23880, ← c23881, ← c23882] at e_366_18
  have hr := e_366_18
  linear_combination hr

theorem publicBatchWrapper86_f3586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 366 79) = a (.wire 7 19) * a (.virt 832) := by
  have c23883 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23884 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23885 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_366_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row366 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_366_19
  simp only [← c23883, ← c23884, ← c23885] at e_366_19
  have hr := e_366_19
  linear_combination hr

theorem publicBatchWrapper86_f3587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 3) = a (.wire 7 19) * a (.virt 833) := by
  have c23886 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23887 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23888 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_0
  simp only [← c23886, ← c23887, ← c23888] at e_367_0
  have hr := e_367_0
  linear_combination hr

theorem publicBatchWrapper86_f3588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 7) = a (.wire 7 19) * a (.virt 834) := by
  have c23889 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23890 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23891 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_1
  simp only [← c23889, ← c23890, ← c23891] at e_367_1
  have hr := e_367_1
  linear_combination hr

theorem publicBatchWrapper86_f3589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 11) = a (.wire 7 19) * a (.virt 835) := by
  have c23892 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23893 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23894 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_2
  simp only [← c23892, ← c23893, ← c23894] at e_367_2
  have hr := e_367_2
  linear_combination hr

theorem publicBatchWrapper86_f3590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 15) = a (.wire 7 19) * a (.virt 836) := by
  have c23895 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23896 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23897 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_3
  simp only [← c23895, ← c23896, ← c23897] at e_367_3
  have hr := e_367_3
  linear_combination hr

theorem publicBatchWrapper86_f3591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 19) = a (.wire 7 19) * a (.virt 837) := by
  have c23898 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23899 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23900 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_4
  simp only [← c23898, ← c23899, ← c23900] at e_367_4
  have hr := e_367_4
  linear_combination hr

theorem publicBatchWrapper86_f3592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 23) = a (.wire 7 19) * a (.virt 838) := by
  have c23901 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23902 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23903 := (publicBatchWrapper86_copies746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_367_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_5
  simp only [← c23901, ← c23902, ← c23903] at e_367_5
  have hr := e_367_5
  linear_combination hr

theorem publicBatchWrapper86_f3593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 27) = a (.wire 7 19) * a (.virt 839) := by
  have c23904 := (publicBatchWrapper86_copies747 a h).1
  have c23905 := (publicBatchWrapper86_copies747 a h).2.1
  have c23906 := (publicBatchWrapper86_copies747 a h).2.2.1
  have e_367_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_6
  simp only [← c23904, ← c23905, ← c23906] at e_367_6
  have hr := e_367_6
  linear_combination hr

theorem publicBatchWrapper86_f3594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 31) = a (.wire 7 19) * a (.virt 840) := by
  have c23907 := (publicBatchWrapper86_copies747 a h).2.2.2.1
  have c23908 := (publicBatchWrapper86_copies747 a h).2.2.2.2.1
  have c23909 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.1
  have e_367_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_7
  simp only [← c23907, ← c23908, ← c23909] at e_367_7
  have hr := e_367_7
  linear_combination hr

theorem publicBatchWrapper86_f3595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 35) = a (.wire 7 19) * a (.virt 841) := by
  have c23910 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.1
  have c23911 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.1
  have c23912 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.1
  have e_367_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_8
  simp only [← c23910, ← c23911, ← c23912] at e_367_8
  have hr := e_367_8
  linear_combination hr

theorem publicBatchWrapper86_f3596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 39) = a (.wire 7 19) * a (.virt 842) := by
  have c23913 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.1
  have c23914 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23915 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_9
  simp only [← c23913, ← c23914, ← c23915] at e_367_9
  have hr := e_367_9
  linear_combination hr

theorem publicBatchWrapper86_f3597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 43) = a (.wire 7 19) * a (.virt 843) := by
  have c23916 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23917 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23918 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_10
  simp only [← c23916, ← c23917, ← c23918] at e_367_10
  have hr := e_367_10
  linear_combination hr

theorem publicBatchWrapper86_f3598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 47) = a (.wire 7 19) * a (.virt 844) := by
  have c23919 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23920 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23921 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_11
  simp only [← c23919, ← c23920, ← c23921] at e_367_11
  have hr := e_367_11
  linear_combination hr

theorem publicBatchWrapper86_f3599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 51) = a (.wire 7 19) * a (.virt 845) := by
  have c23922 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23923 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23924 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_12
  simp only [← c23922, ← c23923, ← c23924] at e_367_12
  have hr := e_367_12
  linear_combination hr

theorem publicBatchWrapper86_f3600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 55) = a (.wire 7 19) * a (.virt 846) := by
  have c23925 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23926 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23927 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_13
  simp only [← c23925, ← c23926, ← c23927] at e_367_13
  have hr := e_367_13
  linear_combination hr

theorem publicBatchWrapper86_f3601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 59) = a (.wire 7 19) * a (.virt 847) := by
  have c23928 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23929 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23930 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_14
  simp only [← c23928, ← c23929, ← c23930] at e_367_14
  have hr := e_367_14
  linear_combination hr

theorem publicBatchWrapper86_f3602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 63) = a (.wire 7 19) * a (.virt 848) := by
  have c23931 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23932 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23933 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_367_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_15
  simp only [← c23931, ← c23932, ← c23933] at e_367_15
  have hr := e_367_15
  linear_combination hr

theorem publicBatchWrapper86_f3603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 67) = a (.wire 7 19) * a (.virt 849) := by
  have c23934 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23935 := (publicBatchWrapper86_copies747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23936 := (publicBatchWrapper86_copies748 a h).1
  have e_367_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_16
  simp only [← c23934, ← c23935, ← c23936] at e_367_16
  have hr := e_367_16
  linear_combination hr

theorem publicBatchWrapper86_f3604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 71) = a (.wire 7 19) * a (.virt 850) := by
  have c23937 := (publicBatchWrapper86_copies748 a h).2.1
  have c23938 := (publicBatchWrapper86_copies748 a h).2.2.1
  have c23939 := (publicBatchWrapper86_copies748 a h).2.2.2.1
  have e_367_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_17
  simp only [← c23937, ← c23938, ← c23939] at e_367_17
  have hr := e_367_17
  linear_combination hr

theorem publicBatchWrapper86_f3605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 75) = a (.wire 7 19) * a (.virt 851) := by
  have c23940 := (publicBatchWrapper86_copies748 a h).2.2.2.2.1
  have c23941 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.1
  have c23942 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.1
  have e_367_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_18
  simp only [← c23940, ← c23941, ← c23942] at e_367_18
  have hr := e_367_18
  linear_combination hr

theorem publicBatchWrapper86_f3606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 367 79) = a (.wire 7 19) * a (.virt 852) := by
  have c23943 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.1
  have c23944 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.1
  have c23945 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.1
  have e_367_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row367 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_367_19
  simp only [← c23943, ← c23944, ← c23945] at e_367_19
  have hr := e_367_19
  linear_combination hr

theorem publicBatchWrapper86_f3607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 3) = a (.wire 7 19) * a (.virt 853) := by
  have c23946 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.1
  have c23947 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23948 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_0
  simp only [← c23946, ← c23947, ← c23948] at e_368_0
  have hr := e_368_0
  linear_combination hr

theorem publicBatchWrapper86_f3608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 7) = a (.wire 7 19) * a (.virt 854) := by
  have c23949 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23950 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23951 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_1
  simp only [← c23949, ← c23950, ← c23951] at e_368_1
  have hr := e_368_1
  linear_combination hr

theorem publicBatchWrapper86_f3609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 11) = a (.wire 7 19) * a (.virt 855) := by
  have c23952 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23953 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23954 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_2
  simp only [← c23952, ← c23953, ← c23954] at e_368_2
  have hr := e_368_2
  linear_combination hr

theorem publicBatchWrapper86_f3610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 15) = a (.wire 7 19) * a (.virt 856) := by
  have c23955 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23956 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23957 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_3
  simp only [← c23955, ← c23956, ← c23957] at e_368_3
  have hr := e_368_3
  linear_combination hr

theorem publicBatchWrapper86_f3611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 19) = a (.wire 7 19) * a (.virt 857) := by
  have c23958 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23959 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23960 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_4
  simp only [← c23958, ← c23959, ← c23960] at e_368_4
  have hr := e_368_4
  linear_combination hr

theorem publicBatchWrapper86_f3612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 23) = a (.wire 7 19) * a (.virt 858) := by
  have c23961 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23962 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23963 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_5
  simp only [← c23961, ← c23962, ← c23963] at e_368_5
  have hr := e_368_5
  linear_combination hr

theorem publicBatchWrapper86_f3613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 27) = a (.wire 7 19) * a (.virt 859) := by
  have c23964 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23965 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23966 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_6
  simp only [← c23964, ← c23965, ← c23966] at e_368_6
  have hr := e_368_6
  linear_combination hr

theorem publicBatchWrapper86_f3614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 31) = a (.wire 7 19) * a (.virt 860) := by
  have c23967 := (publicBatchWrapper86_copies748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c23968 := (publicBatchWrapper86_copies749 a h).1
  have c23969 := (publicBatchWrapper86_copies749 a h).2.1
  have e_368_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_7
  simp only [← c23967, ← c23968, ← c23969] at e_368_7
  have hr := e_368_7
  linear_combination hr

theorem publicBatchWrapper86_f3615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 35) = a (.wire 7 19) * a (.virt 861) := by
  have c23970 := (publicBatchWrapper86_copies749 a h).2.2.1
  have c23971 := (publicBatchWrapper86_copies749 a h).2.2.2.1
  have c23972 := (publicBatchWrapper86_copies749 a h).2.2.2.2.1
  have e_368_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_8
  simp only [← c23970, ← c23971, ← c23972] at e_368_8
  have hr := e_368_8
  linear_combination hr

theorem publicBatchWrapper86_f3616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 39) = a (.wire 7 19) * a (.virt 862) := by
  have c23973 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.1
  have c23974 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.1
  have c23975 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.1
  have e_368_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_9
  simp only [← c23973, ← c23974, ← c23975] at e_368_9
  have hr := e_368_9
  linear_combination hr

theorem publicBatchWrapper86_f3617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 43) = a (.wire 7 19) * a (.virt 863) := by
  have c23976 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.1
  have c23977 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.1
  have c23978 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_368_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_10
  simp only [← c23976, ← c23977, ← c23978] at e_368_10
  have hr := e_368_10
  linear_combination hr

theorem publicBatchWrapper86_f3618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 47) = a (.wire 7 19) * a (.virt 864) := by
  have c23979 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c23980 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23981 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_11
  simp only [← c23979, ← c23980, ← c23981] at e_368_11
  have hr := e_368_11
  linear_combination hr

theorem publicBatchWrapper86_f3619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 51) = a (.wire 7 19) * a (.virt 865) := by
  have c23982 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23983 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23984 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_12
  simp only [← c23982, ← c23983, ← c23984] at e_368_12
  have hr := e_368_12
  linear_combination hr

theorem publicBatchWrapper86_f3620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 55) = a (.wire 7 19) * a (.virt 866) := by
  have c23985 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23986 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23987 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_13
  simp only [← c23985, ← c23986, ← c23987] at e_368_13
  have hr := e_368_13
  linear_combination hr

theorem publicBatchWrapper86_f3621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 59) = a (.wire 7 19) * a (.virt 867) := by
  have c23988 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23989 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23990 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_14
  simp only [← c23988, ← c23989, ← c23990] at e_368_14
  have hr := e_368_14
  linear_combination hr

theorem publicBatchWrapper86_f3622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 63) = a (.wire 7 19) * a (.virt 868) := by
  have c23991 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23992 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23993 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_15
  simp only [← c23991, ← c23992, ← c23993] at e_368_15
  have hr := e_368_15
  linear_combination hr

theorem publicBatchWrapper86_f3623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 67) = a (.wire 7 19) * a (.virt 869) := by
  have c23994 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23995 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23996 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_368_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_16
  simp only [← c23994, ← c23995, ← c23996] at e_368_16
  have hr := e_368_16
  linear_combination hr

theorem publicBatchWrapper86_f3624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 71) = a (.wire 7 19) * a (.virt 870) := by
  have c23997 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23998 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c23999 := (publicBatchWrapper86_copies749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_368_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_17
  simp only [← c23997, ← c23998, ← c23999] at e_368_17
  have hr := e_368_17
  linear_combination hr

theorem publicBatchWrapper86_f3625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 75) = a (.wire 7 19) * a (.virt 871) := by
  have c24000 := (publicBatchWrapper86_copies750 a h).1
  have c24001 := (publicBatchWrapper86_copies750 a h).2.1
  have c24002 := (publicBatchWrapper86_copies750 a h).2.2.1
  have e_368_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_18
  simp only [← c24000, ← c24001, ← c24002] at e_368_18
  have hr := e_368_18
  linear_combination hr

theorem publicBatchWrapper86_f3626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 368 79) = a (.wire 7 19) * a (.virt 872) := by
  have c24003 := (publicBatchWrapper86_copies750 a h).2.2.2.1
  have c24004 := (publicBatchWrapper86_copies750 a h).2.2.2.2.1
  have c24005 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.1
  have e_368_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row368 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_368_19
  simp only [← c24003, ← c24004, ← c24005] at e_368_19
  have hr := e_368_19
  linear_combination hr

theorem publicBatchWrapper86_f3627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 3) = a (.wire 7 19) * a (.virt 873) := by
  have c24006 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.1
  have c24007 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.1
  have c24008 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.1
  have e_369_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_0
  simp only [← c24006, ← c24007, ← c24008] at e_369_0
  have hr := e_369_0
  linear_combination hr

theorem publicBatchWrapper86_f3628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 7) = a (.wire 7 19) * a (.virt 874) := by
  have c24009 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.1
  have c24010 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24011 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_1
  simp only [← c24009, ← c24010, ← c24011] at e_369_1
  have hr := e_369_1
  linear_combination hr

theorem publicBatchWrapper86_f3629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 11) = a (.wire 7 19) * a (.virt 875) := by
  have c24012 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24013 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24014 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_2
  simp only [← c24012, ← c24013, ← c24014] at e_369_2
  have hr := e_369_2
  linear_combination hr

theorem publicBatchWrapper86_f3630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 15) = a (.wire 7 19) * a (.virt 876) := by
  have c24015 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24016 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24017 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_3
  simp only [← c24015, ← c24016, ← c24017] at e_369_3
  have hr := e_369_3
  linear_combination hr

theorem publicBatchWrapper86_f3631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 19) = a (.wire 7 19) * a (.virt 877) := by
  have c24018 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24019 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24020 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_4
  simp only [← c24018, ← c24019, ← c24020] at e_369_4
  have hr := e_369_4
  linear_combination hr

theorem publicBatchWrapper86_f3632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 23) = a (.wire 7 19) * a (.virt 878) := by
  have c24021 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24022 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24023 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_5
  simp only [← c24021, ← c24022, ← c24023] at e_369_5
  have hr := e_369_5
  linear_combination hr

theorem publicBatchWrapper86_f3633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 27) = a (.wire 7 19) * a (.virt 879) := by
  have c24024 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24025 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24026 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_6
  simp only [← c24024, ← c24025, ← c24026] at e_369_6
  have hr := e_369_6
  linear_combination hr

theorem publicBatchWrapper86_f3634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 31) = a (.wire 7 19) * a (.virt 880) := by
  have c24027 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24028 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24029 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_7
  simp only [← c24027, ← c24028, ← c24029] at e_369_7
  have hr := e_369_7
  linear_combination hr

theorem publicBatchWrapper86_f3635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 35) = a (.wire 7 19) * a (.virt 881) := by
  have c24030 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24031 := (publicBatchWrapper86_copies750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24032 := (publicBatchWrapper86_copies751 a h).1
  have e_369_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_8
  simp only [← c24030, ← c24031, ← c24032] at e_369_8
  have hr := e_369_8
  linear_combination hr

theorem publicBatchWrapper86_f3636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 39) = a (.wire 7 19) * a (.virt 882) := by
  have c24033 := (publicBatchWrapper86_copies751 a h).2.1
  have c24034 := (publicBatchWrapper86_copies751 a h).2.2.1
  have c24035 := (publicBatchWrapper86_copies751 a h).2.2.2.1
  have e_369_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_9
  simp only [← c24033, ← c24034, ← c24035] at e_369_9
  have hr := e_369_9
  linear_combination hr

theorem publicBatchWrapper86_f3637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 43) = a (.wire 7 19) * a (.virt 883) := by
  have c24036 := (publicBatchWrapper86_copies751 a h).2.2.2.2.1
  have c24037 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.1
  have c24038 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.1
  have e_369_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_10
  simp only [← c24036, ← c24037, ← c24038] at e_369_10
  have hr := e_369_10
  linear_combination hr

theorem publicBatchWrapper86_f3638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 47) = a (.wire 7 19) * a (.virt 884) := by
  have c24039 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.1
  have c24040 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.1
  have c24041 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.1
  have e_369_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_11
  simp only [← c24039, ← c24040, ← c24041] at e_369_11
  have hr := e_369_11
  linear_combination hr

theorem publicBatchWrapper86_f3639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 51) = a (.wire 7 19) * a (.virt 885) := by
  have c24042 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24043 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24044 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_12
  simp only [← c24042, ← c24043, ← c24044] at e_369_12
  have hr := e_369_12
  linear_combination hr

theorem publicBatchWrapper86_f3640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 55) = a (.wire 7 19) * a (.virt 886) := by
  have c24045 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24046 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24047 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_13
  simp only [← c24045, ← c24046, ← c24047] at e_369_13
  have hr := e_369_13
  linear_combination hr

theorem publicBatchWrapper86_f3641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 59) = a (.wire 7 19) * a (.virt 887) := by
  have c24048 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24049 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24050 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_14
  simp only [← c24048, ← c24049, ← c24050] at e_369_14
  have hr := e_369_14
  linear_combination hr

theorem publicBatchWrapper86_f3642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 63) = a (.wire 7 19) * a (.virt 888) := by
  have c24051 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24052 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24053 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_15
  simp only [← c24051, ← c24052, ← c24053] at e_369_15
  have hr := e_369_15
  linear_combination hr

theorem publicBatchWrapper86_f3643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 67) = a (.wire 7 19) * a (.virt 889) := by
  have c24054 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24055 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24056 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_16
  simp only [← c24054, ← c24055, ← c24056] at e_369_16
  have hr := e_369_16
  linear_combination hr

theorem publicBatchWrapper86_f3644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 71) = a (.wire 7 19) * a (.virt 890) := by
  have c24057 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24058 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24059 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_17
  simp only [← c24057, ← c24058, ← c24059] at e_369_17
  have hr := e_369_17
  linear_combination hr

theorem publicBatchWrapper86_f3645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 75) = a (.wire 7 19) * a (.virt 891) := by
  have c24060 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24061 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24062 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_369_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_18
  simp only [← c24060, ← c24061, ← c24062] at e_369_18
  have hr := e_369_18
  linear_combination hr

theorem publicBatchWrapper86_f3646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 369 79) = a (.wire 7 19) * a (.virt 892) := by
  have c24063 := (publicBatchWrapper86_copies751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24064 := (publicBatchWrapper86_copies752 a h).1
  have c24065 := (publicBatchWrapper86_copies752 a h).2.1
  have e_369_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row369 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_369_19
  simp only [← c24063, ← c24064, ← c24065] at e_369_19
  have hr := e_369_19
  linear_combination hr

theorem publicBatchWrapper86_f3647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 3) = a (.wire 7 19) * a (.virt 893) := by
  have c24066 := (publicBatchWrapper86_copies752 a h).2.2.1
  have c24067 := (publicBatchWrapper86_copies752 a h).2.2.2.1
  have c24068 := (publicBatchWrapper86_copies752 a h).2.2.2.2.1
  have e_370_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_0
  simp only [← c24066, ← c24067, ← c24068] at e_370_0
  have hr := e_370_0
  linear_combination hr

theorem publicBatchWrapper86_f3648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 7) = a (.wire 7 19) * a (.virt 894) := by
  have c24069 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.1
  have c24070 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.1
  have c24071 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.1
  have e_370_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_1
  simp only [← c24069, ← c24070, ← c24071] at e_370_1
  have hr := e_370_1
  linear_combination hr

theorem publicBatchWrapper86_f3649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 11) = a (.wire 7 19) * a (.virt 895) := by
  have c24072 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.1
  have c24073 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.1
  have c24074 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_370_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_2
  simp only [← c24072, ← c24073, ← c24074] at e_370_2
  have hr := e_370_2
  linear_combination hr

theorem publicBatchWrapper86_f3650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 15) = a (.wire 7 19) * a (.virt 896) := by
  have c24075 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24076 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24077 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_3
  simp only [← c24075, ← c24076, ← c24077] at e_370_3
  have hr := e_370_3
  linear_combination hr

theorem publicBatchWrapper86_f3651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 19) = a (.wire 7 19) * a (.virt 897) := by
  have c24078 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24079 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24080 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_4
  simp only [← c24078, ← c24079, ← c24080] at e_370_4
  have hr := e_370_4
  linear_combination hr

theorem publicBatchWrapper86_f3652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 23) = a (.wire 7 19) * a (.virt 898) := by
  have c24081 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24082 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24083 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_5
  simp only [← c24081, ← c24082, ← c24083] at e_370_5
  have hr := e_370_5
  linear_combination hr

theorem publicBatchWrapper86_f3653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 27) = a (.wire 7 19) * a (.virt 899) := by
  have c24084 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24085 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24086 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_6
  simp only [← c24084, ← c24085, ← c24086] at e_370_6
  have hr := e_370_6
  linear_combination hr

theorem publicBatchWrapper86_f3654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 31) = a (.wire 7 19) * a (.virt 900) := by
  have c24087 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24088 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24089 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_7
  simp only [← c24087, ← c24088, ← c24089] at e_370_7
  have hr := e_370_7
  linear_combination hr

theorem publicBatchWrapper86_f3655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 35) = a (.wire 7 19) * a (.virt 901) := by
  have c24090 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24091 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24092 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_8
  simp only [← c24090, ← c24091, ← c24092] at e_370_8
  have hr := e_370_8
  linear_combination hr

theorem publicBatchWrapper86_f3656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 39) = a (.wire 7 19) * a (.virt 902) := by
  have c24093 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24094 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24095 := (publicBatchWrapper86_copies752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_370_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_9
  simp only [← c24093, ← c24094, ← c24095] at e_370_9
  have hr := e_370_9
  linear_combination hr

theorem publicBatchWrapper86_f3657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 43) = a (.wire 7 19) * a (.virt 903) := by
  have c24096 := (publicBatchWrapper86_copies753 a h).1
  have c24097 := (publicBatchWrapper86_copies753 a h).2.1
  have c24098 := (publicBatchWrapper86_copies753 a h).2.2.1
  have e_370_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_10
  simp only [← c24096, ← c24097, ← c24098] at e_370_10
  have hr := e_370_10
  linear_combination hr

theorem publicBatchWrapper86_f3658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 47) = a (.wire 7 19) * a (.virt 904) := by
  have c24099 := (publicBatchWrapper86_copies753 a h).2.2.2.1
  have c24100 := (publicBatchWrapper86_copies753 a h).2.2.2.2.1
  have c24101 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.1
  have e_370_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_11
  simp only [← c24099, ← c24100, ← c24101] at e_370_11
  have hr := e_370_11
  linear_combination hr

theorem publicBatchWrapper86_f3659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 51) = a (.wire 7 19) * a (.virt 905) := by
  have c24102 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.1
  have c24103 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.1
  have c24104 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.1
  have e_370_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_12
  simp only [← c24102, ← c24103, ← c24104] at e_370_12
  have hr := e_370_12
  linear_combination hr

theorem publicBatchWrapper86_f3660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 55) = a (.wire 7 19) * a (.virt 906) := by
  have c24105 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.1
  have c24106 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24107 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_13
  simp only [← c24105, ← c24106, ← c24107] at e_370_13
  have hr := e_370_13
  linear_combination hr

theorem publicBatchWrapper86_f3661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 59) = a (.wire 7 19) * a (.virt 907) := by
  have c24108 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24109 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24110 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_14
  simp only [← c24108, ← c24109, ← c24110] at e_370_14
  have hr := e_370_14
  linear_combination hr

theorem publicBatchWrapper86_f3662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 63) = a (.wire 7 19) * a (.virt 908) := by
  have c24111 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24112 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24113 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_15
  simp only [← c24111, ← c24112, ← c24113] at e_370_15
  have hr := e_370_15
  linear_combination hr

theorem publicBatchWrapper86_f3663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 67) = a (.wire 7 19) * a (.virt 909) := by
  have c24114 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24115 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24116 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_16
  simp only [← c24114, ← c24115, ← c24116] at e_370_16
  have hr := e_370_16
  linear_combination hr

theorem publicBatchWrapper86_f3664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 71) = a (.wire 7 19) * a (.virt 910) := by
  have c24117 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24118 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24119 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_17
  simp only [← c24117, ← c24118, ← c24119] at e_370_17
  have hr := e_370_17
  linear_combination hr

theorem publicBatchWrapper86_f3665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 75) = a (.wire 7 19) * a (.virt 911) := by
  have c24120 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24121 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24122 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_18
  simp only [← c24120, ← c24121, ← c24122] at e_370_18
  have hr := e_370_18
  linear_combination hr

theorem publicBatchWrapper86_f3666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 370 79) = a (.wire 7 19) * a (.virt 912) := by
  have c24123 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24124 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24125 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_370_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row370 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_370_19
  simp only [← c24123, ← c24124, ← c24125] at e_370_19
  have hr := e_370_19
  linear_combination hr

theorem publicBatchWrapper86_f3667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 3) = a (.wire 7 19) * a (.virt 913) := by
  have c24126 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24127 := (publicBatchWrapper86_copies753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24128 := (publicBatchWrapper86_copies754 a h).1
  have e_371_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_0
  simp only [← c24126, ← c24127, ← c24128] at e_371_0
  have hr := e_371_0
  linear_combination hr

theorem publicBatchWrapper86_f3668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 7) = a (.wire 7 19) * a (.virt 914) := by
  have c24129 := (publicBatchWrapper86_copies754 a h).2.1
  have c24130 := (publicBatchWrapper86_copies754 a h).2.2.1
  have c24131 := (publicBatchWrapper86_copies754 a h).2.2.2.1
  have e_371_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_1
  simp only [← c24129, ← c24130, ← c24131] at e_371_1
  have hr := e_371_1
  linear_combination hr

theorem publicBatchWrapper86_f3669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 11) = a (.wire 7 19) * a (.virt 915) := by
  have c24132 := (publicBatchWrapper86_copies754 a h).2.2.2.2.1
  have c24133 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.1
  have c24134 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.1
  have e_371_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_2
  simp only [← c24132, ← c24133, ← c24134] at e_371_2
  have hr := e_371_2
  linear_combination hr

theorem publicBatchWrapper86_f3670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 15) = a (.wire 7 19) * a (.virt 916) := by
  have c24135 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.1
  have c24136 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.1
  have c24137 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.1
  have e_371_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_3
  simp only [← c24135, ← c24136, ← c24137] at e_371_3
  have hr := e_371_3
  linear_combination hr

theorem publicBatchWrapper86_f3671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 19) = a (.wire 7 19) * a (.virt 917) := by
  have c24138 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24139 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24140 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_4
  simp only [← c24138, ← c24139, ← c24140] at e_371_4
  have hr := e_371_4
  linear_combination hr

theorem publicBatchWrapper86_f3672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 23) = a (.wire 7 19) * a (.virt 918) := by
  have c24141 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24142 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24143 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_5
  simp only [← c24141, ← c24142, ← c24143] at e_371_5
  have hr := e_371_5
  linear_combination hr

theorem publicBatchWrapper86_f3673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 27) = a (.wire 7 19) * a (.virt 919) := by
  have c24144 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24145 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24146 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_6
  simp only [← c24144, ← c24145, ← c24146] at e_371_6
  have hr := e_371_6
  linear_combination hr

theorem publicBatchWrapper86_f3674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 31) = a (.wire 7 19) * a (.virt 920) := by
  have c24147 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24148 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24149 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_7
  simp only [← c24147, ← c24148, ← c24149] at e_371_7
  have hr := e_371_7
  linear_combination hr

theorem publicBatchWrapper86_f3675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 35) = a (.wire 7 19) * a (.virt 921) := by
  have c24150 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24151 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24152 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_8
  simp only [← c24150, ← c24151, ← c24152] at e_371_8
  have hr := e_371_8
  linear_combination hr

theorem publicBatchWrapper86_f3676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 39) = a (.wire 7 19) * a (.virt 922) := by
  have c24153 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24154 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24155 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_9
  simp only [← c24153, ← c24154, ← c24155] at e_371_9
  have hr := e_371_9
  linear_combination hr

theorem publicBatchWrapper86_f3677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 43) = a (.wire 7 19) * a (.virt 923) := by
  have c24156 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24157 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24158 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_10
  simp only [← c24156, ← c24157, ← c24158] at e_371_10
  have hr := e_371_10
  linear_combination hr

theorem publicBatchWrapper86_f3678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 47) = a (.wire 7 19) * a (.virt 924) := by
  have c24159 := (publicBatchWrapper86_copies754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24160 := (publicBatchWrapper86_copies755 a h).1
  have c24161 := (publicBatchWrapper86_copies755 a h).2.1
  have e_371_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_11
  simp only [← c24159, ← c24160, ← c24161] at e_371_11
  have hr := e_371_11
  linear_combination hr

theorem publicBatchWrapper86_f3679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 51) = a (.wire 7 19) * a (.virt 925) := by
  have c24162 := (publicBatchWrapper86_copies755 a h).2.2.1
  have c24163 := (publicBatchWrapper86_copies755 a h).2.2.2.1
  have c24164 := (publicBatchWrapper86_copies755 a h).2.2.2.2.1
  have e_371_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_12
  simp only [← c24162, ← c24163, ← c24164] at e_371_12
  have hr := e_371_12
  linear_combination hr

theorem publicBatchWrapper86_f3680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 55) = a (.wire 7 19) * a (.virt 926) := by
  have c24165 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.1
  have c24166 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.1
  have c24167 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.1
  have e_371_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_13
  simp only [← c24165, ← c24166, ← c24167] at e_371_13
  have hr := e_371_13
  linear_combination hr

theorem publicBatchWrapper86_f3681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 59) = a (.wire 7 19) * a (.virt 927) := by
  have c24168 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.1
  have c24169 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.1
  have c24170 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_371_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_14
  simp only [← c24168, ← c24169, ← c24170] at e_371_14
  have hr := e_371_14
  linear_combination hr

theorem publicBatchWrapper86_f3682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 63) = a (.wire 7 19) * a (.virt 928) := by
  have c24171 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24172 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24173 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_15
  simp only [← c24171, ← c24172, ← c24173] at e_371_15
  have hr := e_371_15
  linear_combination hr

theorem publicBatchWrapper86_f3683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 67) = a (.wire 7 19) * a (.virt 929) := by
  have c24174 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24175 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24176 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_16
  simp only [← c24174, ← c24175, ← c24176] at e_371_16
  have hr := e_371_16
  linear_combination hr

theorem publicBatchWrapper86_f3684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 71) = a (.wire 7 19) * a (.virt 930) := by
  have c24177 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24178 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24179 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_17
  simp only [← c24177, ← c24178, ← c24179] at e_371_17
  have hr := e_371_17
  linear_combination hr

theorem publicBatchWrapper86_f3685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 75) = a (.wire 7 19) * a (.virt 931) := by
  have c24180 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24181 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24182 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_18
  simp only [← c24180, ← c24181, ← c24182] at e_371_18
  have hr := e_371_18
  linear_combination hr

theorem publicBatchWrapper86_f3686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 371 79) = a (.wire 7 19) * a (.virt 932) := by
  have c24183 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24184 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24185 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_371_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row371 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_371_19
  simp only [← c24183, ← c24184, ← c24185] at e_371_19
  have hr := e_371_19
  linear_combination hr

theorem publicBatchWrapper86_f3687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 3) = a (.wire 7 19) * a (.virt 933) := by
  have c24186 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24187 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24188 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_0
  simp only [← c24186, ← c24187, ← c24188] at e_372_0
  have hr := e_372_0
  linear_combination hr

theorem publicBatchWrapper86_f3688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 7) = a (.wire 7 19) * a (.virt 934) := by
  have c24189 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24190 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24191 := (publicBatchWrapper86_copies755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_372_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_1
  simp only [← c24189, ← c24190, ← c24191] at e_372_1
  have hr := e_372_1
  linear_combination hr

theorem publicBatchWrapper86_f3689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 11) = a (.wire 7 19) * a (.virt 935) := by
  have c24192 := (publicBatchWrapper86_copies756 a h).1
  have c24193 := (publicBatchWrapper86_copies756 a h).2.1
  have c24194 := (publicBatchWrapper86_copies756 a h).2.2.1
  have e_372_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_2
  simp only [← c24192, ← c24193, ← c24194] at e_372_2
  have hr := e_372_2
  linear_combination hr

theorem publicBatchWrapper86_f3690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 15) = a (.wire 7 19) * a (.virt 936) := by
  have c24195 := (publicBatchWrapper86_copies756 a h).2.2.2.1
  have c24196 := (publicBatchWrapper86_copies756 a h).2.2.2.2.1
  have c24197 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.1
  have e_372_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_3
  simp only [← c24195, ← c24196, ← c24197] at e_372_3
  have hr := e_372_3
  linear_combination hr

theorem publicBatchWrapper86_f3691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 19) = a (.wire 7 19) * a (.virt 937) := by
  have c24198 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.1
  have c24199 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.1
  have c24200 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.1
  have e_372_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_4
  simp only [← c24198, ← c24199, ← c24200] at e_372_4
  have hr := e_372_4
  linear_combination hr

theorem publicBatchWrapper86_f3692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 23) = a (.wire 7 19) * a (.virt 938) := by
  have c24201 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.1
  have c24202 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24203 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_5
  simp only [← c24201, ← c24202, ← c24203] at e_372_5
  have hr := e_372_5
  linear_combination hr

theorem publicBatchWrapper86_f3693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 27) = a (.wire 7 19) * a (.virt 939) := by
  have c24204 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24205 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24206 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_6
  simp only [← c24204, ← c24205, ← c24206] at e_372_6
  have hr := e_372_6
  linear_combination hr

theorem publicBatchWrapper86_f3694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 31) = a (.wire 7 19) * a (.virt 940) := by
  have c24207 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24208 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24209 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_7
  simp only [← c24207, ← c24208, ← c24209] at e_372_7
  have hr := e_372_7
  linear_combination hr

theorem publicBatchWrapper86_f3695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 35) = a (.wire 7 19) * a (.virt 941) := by
  have c24210 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24211 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24212 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_8
  simp only [← c24210, ← c24211, ← c24212] at e_372_8
  have hr := e_372_8
  linear_combination hr

theorem publicBatchWrapper86_f3696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 39) = a (.wire 7 19) * a (.virt 942) := by
  have c24213 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24214 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24215 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_9
  simp only [← c24213, ← c24214, ← c24215] at e_372_9
  have hr := e_372_9
  linear_combination hr

theorem publicBatchWrapper86_f3697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 43) = a (.wire 7 19) * a (.virt 943) := by
  have c24216 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24217 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24218 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_10
  simp only [← c24216, ← c24217, ← c24218] at e_372_10
  have hr := e_372_10
  linear_combination hr

theorem publicBatchWrapper86_f3698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 47) = a (.wire 7 19) * a (.virt 944) := by
  have c24219 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24220 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24221 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_11
  simp only [← c24219, ← c24220, ← c24221] at e_372_11
  have hr := e_372_11
  linear_combination hr

theorem publicBatchWrapper86_f3699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 51) = a (.wire 7 19) * a (.virt 945) := by
  have c24222 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24223 := (publicBatchWrapper86_copies756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24224 := (publicBatchWrapper86_copies757 a h).1
  have e_372_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_12
  simp only [← c24222, ← c24223, ← c24224] at e_372_12
  have hr := e_372_12
  linear_combination hr

theorem publicBatchWrapper86_f3700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 55) = a (.wire 7 19) * a (.virt 946) := by
  have c24225 := (publicBatchWrapper86_copies757 a h).2.1
  have c24226 := (publicBatchWrapper86_copies757 a h).2.2.1
  have c24227 := (publicBatchWrapper86_copies757 a h).2.2.2.1
  have e_372_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_13
  simp only [← c24225, ← c24226, ← c24227] at e_372_13
  have hr := e_372_13
  linear_combination hr

theorem publicBatchWrapper86_f3701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 59) = a (.wire 7 19) * a (.virt 947) := by
  have c24228 := (publicBatchWrapper86_copies757 a h).2.2.2.2.1
  have c24229 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.1
  have c24230 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.1
  have e_372_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_14
  simp only [← c24228, ← c24229, ← c24230] at e_372_14
  have hr := e_372_14
  linear_combination hr

theorem publicBatchWrapper86_f3702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 63) = a (.wire 7 19) * a (.virt 948) := by
  have c24231 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.1
  have c24232 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.1
  have c24233 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.1
  have e_372_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_15
  simp only [← c24231, ← c24232, ← c24233] at e_372_15
  have hr := e_372_15
  linear_combination hr

theorem publicBatchWrapper86_f3703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 67) = a (.wire 7 19) * a (.virt 949) := by
  have c24234 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24235 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24236 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_16
  simp only [← c24234, ← c24235, ← c24236] at e_372_16
  have hr := e_372_16
  linear_combination hr

theorem publicBatchWrapper86_f3704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 71) = a (.wire 7 19) * a (.virt 950) := by
  have c24237 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24238 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24239 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_17
  simp only [← c24237, ← c24238, ← c24239] at e_372_17
  have hr := e_372_17
  linear_combination hr

theorem publicBatchWrapper86_f3705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 75) = a (.wire 7 19) * a (.virt 951) := by
  have c24240 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24241 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24242 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_18
  simp only [← c24240, ← c24241, ← c24242] at e_372_18
  have hr := e_372_18
  linear_combination hr

theorem publicBatchWrapper86_f3706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 372 79) = a (.wire 7 19) * a (.virt 952) := by
  have c24243 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24244 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24245 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_372_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row372 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_372_19
  simp only [← c24243, ← c24244, ← c24245] at e_372_19
  have hr := e_372_19
  linear_combination hr

theorem publicBatchWrapper86_f3707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 3) = a (.wire 7 19) * a (.virt 953) := by
  have c24246 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24247 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24248 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_0
  simp only [← c24246, ← c24247, ← c24248] at e_373_0
  have hr := e_373_0
  linear_combination hr

theorem publicBatchWrapper86_f3708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 7) = a (.wire 7 19) * a (.virt 954) := by
  have c24249 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24250 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24251 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_1
  simp only [← c24249, ← c24250, ← c24251] at e_373_1
  have hr := e_373_1
  linear_combination hr

theorem publicBatchWrapper86_f3709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 11) = a (.wire 7 19) * a (.virt 955) := by
  have c24252 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24253 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24254 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_2
  simp only [← c24252, ← c24253, ← c24254] at e_373_2
  have hr := e_373_2
  linear_combination hr

theorem publicBatchWrapper86_f3710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 15) = a (.wire 7 19) * a (.virt 956) := by
  have c24255 := (publicBatchWrapper86_copies757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24256 := (publicBatchWrapper86_copies758 a h).1
  have c24257 := (publicBatchWrapper86_copies758 a h).2.1
  have e_373_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_3
  simp only [← c24255, ← c24256, ← c24257] at e_373_3
  have hr := e_373_3
  linear_combination hr

theorem publicBatchWrapper86_f3711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 19) = a (.wire 7 19) * a (.virt 957) := by
  have c24258 := (publicBatchWrapper86_copies758 a h).2.2.1
  have c24259 := (publicBatchWrapper86_copies758 a h).2.2.2.1
  have c24260 := (publicBatchWrapper86_copies758 a h).2.2.2.2.1
  have e_373_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_4
  simp only [← c24258, ← c24259, ← c24260] at e_373_4
  have hr := e_373_4
  linear_combination hr

theorem publicBatchWrapper86_f3712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 23) = a (.wire 7 19) * a (.virt 958) := by
  have c24261 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.1
  have c24262 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.1
  have c24263 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.1
  have e_373_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_5
  simp only [← c24261, ← c24262, ← c24263] at e_373_5
  have hr := e_373_5
  linear_combination hr

theorem publicBatchWrapper86_f3713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 27) = a (.wire 7 19) * a (.virt 959) := by
  have c24264 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.1
  have c24265 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.1
  have c24266 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_373_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_6
  simp only [← c24264, ← c24265, ← c24266] at e_373_6
  have hr := e_373_6
  linear_combination hr

theorem publicBatchWrapper86_f3714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 31) = a (.wire 7 19) * a (.virt 960) := by
  have c24267 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24268 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24269 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_7
  simp only [← c24267, ← c24268, ← c24269] at e_373_7
  have hr := e_373_7
  linear_combination hr

theorem publicBatchWrapper86_f3715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 35) = a (.wire 7 19) * a (.virt 961) := by
  have c24270 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24271 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24272 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_8
  simp only [← c24270, ← c24271, ← c24272] at e_373_8
  have hr := e_373_8
  linear_combination hr

theorem publicBatchWrapper86_f3716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 39) = a (.wire 7 19) * a (.virt 962) := by
  have c24273 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24274 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24275 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_9
  simp only [← c24273, ← c24274, ← c24275] at e_373_9
  have hr := e_373_9
  linear_combination hr

theorem publicBatchWrapper86_f3717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 43) = a (.wire 7 19) * a (.virt 963) := by
  have c24276 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24277 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24278 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_10
  simp only [← c24276, ← c24277, ← c24278] at e_373_10
  have hr := e_373_10
  linear_combination hr

theorem publicBatchWrapper86_f3718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 47) = a (.wire 7 19) * a (.virt 964) := by
  have c24279 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24280 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24281 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_11
  simp only [← c24279, ← c24280, ← c24281] at e_373_11
  have hr := e_373_11
  linear_combination hr

theorem publicBatchWrapper86_f3719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 51) = a (.wire 7 19) * a (.virt 965) := by
  have c24282 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24283 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24284 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_12
  simp only [← c24282, ← c24283, ← c24284] at e_373_12
  have hr := e_373_12
  linear_combination hr

theorem publicBatchWrapper86_f3720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 55) = a (.wire 7 19) * a (.virt 966) := by
  have c24285 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24286 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24287 := (publicBatchWrapper86_copies758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_373_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_13
  simp only [← c24285, ← c24286, ← c24287] at e_373_13
  have hr := e_373_13
  linear_combination hr

theorem publicBatchWrapper86_f3721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 59) = a (.wire 7 19) * a (.virt 967) := by
  have c24288 := (publicBatchWrapper86_copies759 a h).1
  have c24289 := (publicBatchWrapper86_copies759 a h).2.1
  have c24290 := (publicBatchWrapper86_copies759 a h).2.2.1
  have e_373_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_14
  simp only [← c24288, ← c24289, ← c24290] at e_373_14
  have hr := e_373_14
  linear_combination hr

theorem publicBatchWrapper86_f3722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 63) = a (.wire 7 19) * a (.virt 968) := by
  have c24291 := (publicBatchWrapper86_copies759 a h).2.2.2.1
  have c24292 := (publicBatchWrapper86_copies759 a h).2.2.2.2.1
  have c24293 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.1
  have e_373_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_15
  simp only [← c24291, ← c24292, ← c24293] at e_373_15
  have hr := e_373_15
  linear_combination hr

theorem publicBatchWrapper86_f3723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 67) = a (.wire 7 19) * a (.virt 969) := by
  have c24294 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.1
  have c24295 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.1
  have c24296 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.1
  have e_373_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_16
  simp only [← c24294, ← c24295, ← c24296] at e_373_16
  have hr := e_373_16
  linear_combination hr

theorem publicBatchWrapper86_f3724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 71) = a (.wire 7 55) * a (.virt 1010) := by
  have c24297 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.1
  have c24298 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24299 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_17
  simp only [← c24297, ← c24298, ← c24299] at e_373_17
  have hr := e_373_17
  linear_combination hr

theorem publicBatchWrapper86_f3725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 75) = a (.wire 7 55) * a (.virt 1011) := by
  have c24300 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24301 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24302 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_18
  simp only [← c24300, ← c24301, ← c24302] at e_373_18
  have hr := e_373_18
  linear_combination hr

theorem publicBatchWrapper86_f3726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 373 79) = a (.wire 7 55) * a (.virt 1012) := by
  have c24303 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24304 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24305 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_373_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row373 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_373_19
  simp only [← c24303, ← c24304, ← c24305] at e_373_19
  have hr := e_373_19
  linear_combination hr

theorem publicBatchWrapper86_f3727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 3) = a (.wire 7 55) * a (.virt 1013) := by
  have c24306 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24307 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24308 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_0
  simp only [← c24306, ← c24307, ← c24308] at e_374_0
  have hr := e_374_0
  linear_combination hr

theorem publicBatchWrapper86_f3728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 7) = a (.wire 7 55) * a (.virt 1014) := by
  have c24309 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24310 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24311 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_1
  simp only [← c24309, ← c24310, ← c24311] at e_374_1
  have hr := e_374_1
  linear_combination hr

theorem publicBatchWrapper86_f3729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 11) = a (.wire 7 55) * a (.virt 1015) := by
  have c24312 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24313 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24314 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_2
  simp only [← c24312, ← c24313, ← c24314] at e_374_2
  have hr := e_374_2
  linear_combination hr

theorem publicBatchWrapper86_f3730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 15) = a (.wire 7 55) * a (.virt 1016) := by
  have c24315 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24316 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24317 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_3
  simp only [← c24315, ← c24316, ← c24317] at e_374_3
  have hr := e_374_3
  linear_combination hr

theorem publicBatchWrapper86_f3731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 19) = a (.wire 7 55) * a (.virt 1017) := by
  have c24318 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24319 := (publicBatchWrapper86_copies759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24320 := (publicBatchWrapper86_copies760 a h).1
  have e_374_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_4
  simp only [← c24318, ← c24319, ← c24320] at e_374_4
  have hr := e_374_4
  linear_combination hr

theorem publicBatchWrapper86_f3732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 23) = a (.wire 7 55) * a (.virt 1018) := by
  have c24321 := (publicBatchWrapper86_copies760 a h).2.1
  have c24322 := (publicBatchWrapper86_copies760 a h).2.2.1
  have c24323 := (publicBatchWrapper86_copies760 a h).2.2.2.1
  have e_374_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_5
  simp only [← c24321, ← c24322, ← c24323] at e_374_5
  have hr := e_374_5
  linear_combination hr

theorem publicBatchWrapper86_f3733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 27) = a (.wire 7 55) * a (.virt 1019) := by
  have c24324 := (publicBatchWrapper86_copies760 a h).2.2.2.2.1
  have c24325 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.1
  have c24326 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.1
  have e_374_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_6
  simp only [← c24324, ← c24325, ← c24326] at e_374_6
  have hr := e_374_6
  linear_combination hr

theorem publicBatchWrapper86_f3734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 31) = a (.wire 7 55) * a (.virt 1020) := by
  have c24327 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.1
  have c24328 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.1
  have c24329 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.1
  have e_374_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_7
  simp only [← c24327, ← c24328, ← c24329] at e_374_7
  have hr := e_374_7
  linear_combination hr

theorem publicBatchWrapper86_f3735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 35) = a (.wire 7 55) * a (.virt 1021) := by
  have c24330 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24331 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24332 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_8
  simp only [← c24330, ← c24331, ← c24332] at e_374_8
  have hr := e_374_8
  linear_combination hr

theorem publicBatchWrapper86_f3736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 39) = a (.wire 7 55) * a (.virt 1022) := by
  have c24333 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24334 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24335 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_9
  simp only [← c24333, ← c24334, ← c24335] at e_374_9
  have hr := e_374_9
  linear_combination hr

theorem publicBatchWrapper86_f3737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 43) = a (.wire 7 55) * a (.virt 1023) := by
  have c24336 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24337 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24338 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_10
  simp only [← c24336, ← c24337, ← c24338] at e_374_10
  have hr := e_374_10
  linear_combination hr

theorem publicBatchWrapper86_f3738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 47) = a (.wire 7 55) * a (.virt 1024) := by
  have c24339 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24340 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24341 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_11
  simp only [← c24339, ← c24340, ← c24341] at e_374_11
  have hr := e_374_11
  linear_combination hr

theorem publicBatchWrapper86_f3739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 51) = a (.wire 7 55) * a (.virt 1025) := by
  have c24342 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24343 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24344 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_12
  simp only [← c24342, ← c24343, ← c24344] at e_374_12
  have hr := e_374_12
  linear_combination hr

theorem publicBatchWrapper86_f3740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 55) = a (.wire 7 55) * a (.virt 1026) := by
  have c24345 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24346 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24347 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_13
  simp only [← c24345, ← c24346, ← c24347] at e_374_13
  have hr := e_374_13
  linear_combination hr

theorem publicBatchWrapper86_f3741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 59) = a (.wire 7 55) * a (.virt 1027) := by
  have c24348 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24349 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24350 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_14
  simp only [← c24348, ← c24349, ← c24350] at e_374_14
  have hr := e_374_14
  linear_combination hr

theorem publicBatchWrapper86_f3742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 63) = a (.wire 7 55) * a (.virt 1028) := by
  have c24351 := (publicBatchWrapper86_copies760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24352 := (publicBatchWrapper86_copies761 a h).1
  have c24353 := (publicBatchWrapper86_copies761 a h).2.1
  have e_374_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_15
  simp only [← c24351, ← c24352, ← c24353] at e_374_15
  have hr := e_374_15
  linear_combination hr

theorem publicBatchWrapper86_f3743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 67) = a (.wire 7 55) * a (.virt 1029) := by
  have c24354 := (publicBatchWrapper86_copies761 a h).2.2.1
  have c24355 := (publicBatchWrapper86_copies761 a h).2.2.2.1
  have c24356 := (publicBatchWrapper86_copies761 a h).2.2.2.2.1
  have e_374_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_16
  simp only [← c24354, ← c24355, ← c24356] at e_374_16
  have hr := e_374_16
  linear_combination hr

theorem publicBatchWrapper86_f3744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 71) = a (.wire 7 55) * a (.virt 1030) := by
  have c24357 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.1
  have c24358 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.1
  have c24359 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.1
  have e_374_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_17
  simp only [← c24357, ← c24358, ← c24359] at e_374_17
  have hr := e_374_17
  linear_combination hr

theorem publicBatchWrapper86_f3745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 75) = a (.wire 7 55) * a (.virt 1031) := by
  have c24360 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.1
  have c24361 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.1
  have c24362 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_374_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_18
  simp only [← c24360, ← c24361, ← c24362] at e_374_18
  have hr := e_374_18
  linear_combination hr

theorem publicBatchWrapper86_f3746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 374 79) = a (.wire 7 55) * a (.virt 1032) := by
  have c24363 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24364 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24365 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_374_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row374 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_374_19
  simp only [← c24363, ← c24364, ← c24365] at e_374_19
  have hr := e_374_19
  linear_combination hr

theorem publicBatchWrapper86_f3747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 3) = a (.wire 7 55) * a (.virt 1033) := by
  have c24366 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24367 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24368 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_0
  simp only [← c24366, ← c24367, ← c24368] at e_375_0
  have hr := e_375_0
  linear_combination hr

theorem publicBatchWrapper86_f3748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 7) = a (.wire 7 55) * a (.virt 1034) := by
  have c24369 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24370 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24371 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_1
  simp only [← c24369, ← c24370, ← c24371] at e_375_1
  have hr := e_375_1
  linear_combination hr

theorem publicBatchWrapper86_f3749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 11) = a (.wire 7 55) * a (.virt 1035) := by
  have c24372 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24373 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24374 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_2
  simp only [← c24372, ← c24373, ← c24374] at e_375_2
  have hr := e_375_2
  linear_combination hr

theorem publicBatchWrapper86_f3750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 15) = a (.wire 7 55) * a (.virt 1036) := by
  have c24375 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24376 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24377 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_3
  simp only [← c24375, ← c24376, ← c24377] at e_375_3
  have hr := e_375_3
  linear_combination hr

theorem publicBatchWrapper86_f3751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 19) = a (.wire 7 55) * a (.virt 1037) := by
  have c24378 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24379 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24380 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_4
  simp only [← c24378, ← c24379, ← c24380] at e_375_4
  have hr := e_375_4
  linear_combination hr

theorem publicBatchWrapper86_f3752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 23) = a (.wire 7 55) * a (.virt 1038) := by
  have c24381 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24382 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24383 := (publicBatchWrapper86_copies761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_375_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_5
  simp only [← c24381, ← c24382, ← c24383] at e_375_5
  have hr := e_375_5
  linear_combination hr

theorem publicBatchWrapper86_f3753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 27) = a (.wire 7 55) * a (.virt 1039) := by
  have c24384 := (publicBatchWrapper86_copies762 a h).1
  have c24385 := (publicBatchWrapper86_copies762 a h).2.1
  have c24386 := (publicBatchWrapper86_copies762 a h).2.2.1
  have e_375_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_6
  simp only [← c24384, ← c24385, ← c24386] at e_375_6
  have hr := e_375_6
  linear_combination hr

theorem publicBatchWrapper86_f3754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 31) = a (.wire 7 55) * a (.virt 1040) := by
  have c24387 := (publicBatchWrapper86_copies762 a h).2.2.2.1
  have c24388 := (publicBatchWrapper86_copies762 a h).2.2.2.2.1
  have c24389 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.1
  have e_375_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_7
  simp only [← c24387, ← c24388, ← c24389] at e_375_7
  have hr := e_375_7
  linear_combination hr

theorem publicBatchWrapper86_f3755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 35) = a (.wire 7 55) * a (.virt 1041) := by
  have c24390 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.1
  have c24391 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.1
  have c24392 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.1
  have e_375_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_8
  simp only [← c24390, ← c24391, ← c24392] at e_375_8
  have hr := e_375_8
  linear_combination hr

theorem publicBatchWrapper86_f3756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 39) = a (.wire 7 55) * a (.virt 1042) := by
  have c24393 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.1
  have c24394 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24395 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_9
  simp only [← c24393, ← c24394, ← c24395] at e_375_9
  have hr := e_375_9
  linear_combination hr

theorem publicBatchWrapper86_f3757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 43) = a (.wire 7 55) * a (.virt 1043) := by
  have c24396 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24397 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24398 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_10
  simp only [← c24396, ← c24397, ← c24398] at e_375_10
  have hr := e_375_10
  linear_combination hr

theorem publicBatchWrapper86_f3758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 47) = a (.wire 7 55) * a (.virt 1044) := by
  have c24399 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24400 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24401 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_11
  simp only [← c24399, ← c24400, ← c24401] at e_375_11
  have hr := e_375_11
  linear_combination hr

theorem publicBatchWrapper86_f3759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 51) = a (.wire 7 55) * a (.virt 1045) := by
  have c24402 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24403 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24404 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_12
  simp only [← c24402, ← c24403, ← c24404] at e_375_12
  have hr := e_375_12
  linear_combination hr

theorem publicBatchWrapper86_f3760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 55) = a (.wire 7 55) * a (.virt 1046) := by
  have c24405 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24406 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24407 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_13
  simp only [← c24405, ← c24406, ← c24407] at e_375_13
  have hr := e_375_13
  linear_combination hr

theorem publicBatchWrapper86_f3761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 59) = a (.wire 7 55) * a (.virt 1047) := by
  have c24408 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24409 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24410 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_14
  simp only [← c24408, ← c24409, ← c24410] at e_375_14
  have hr := e_375_14
  linear_combination hr

theorem publicBatchWrapper86_f3762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 63) = a (.wire 7 55) * a (.virt 1048) := by
  have c24411 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24412 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24413 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_375_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_15
  simp only [← c24411, ← c24412, ← c24413] at e_375_15
  have hr := e_375_15
  linear_combination hr

theorem publicBatchWrapper86_f3763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 67) = a (.wire 7 55) * a (.virt 1049) := by
  have c24414 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24415 := (publicBatchWrapper86_copies762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24416 := (publicBatchWrapper86_copies763 a h).1
  have e_375_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_16
  simp only [← c24414, ← c24415, ← c24416] at e_375_16
  have hr := e_375_16
  linear_combination hr

theorem publicBatchWrapper86_f3764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 71) = a (.wire 7 55) * a (.virt 1050) := by
  have c24417 := (publicBatchWrapper86_copies763 a h).2.1
  have c24418 := (publicBatchWrapper86_copies763 a h).2.2.1
  have c24419 := (publicBatchWrapper86_copies763 a h).2.2.2.1
  have e_375_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_17
  simp only [← c24417, ← c24418, ← c24419] at e_375_17
  have hr := e_375_17
  linear_combination hr

theorem publicBatchWrapper86_f3765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 75) = a (.wire 7 55) * a (.virt 1051) := by
  have c24420 := (publicBatchWrapper86_copies763 a h).2.2.2.2.1
  have c24421 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.1
  have c24422 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.1
  have e_375_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_18
  simp only [← c24420, ← c24421, ← c24422] at e_375_18
  have hr := e_375_18
  linear_combination hr

theorem publicBatchWrapper86_f3766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 375 79) = a (.wire 7 55) * a (.virt 1052) := by
  have c24423 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.1
  have c24424 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.1
  have c24425 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.1
  have e_375_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row375 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_375_19
  simp only [← c24423, ← c24424, ← c24425] at e_375_19
  have hr := e_375_19
  linear_combination hr

theorem publicBatchWrapper86_f3767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 3) = a (.wire 7 55) * a (.virt 1053) := by
  have c24426 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24427 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24428 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_0
  simp only [← c24426, ← c24427, ← c24428] at e_376_0
  have hr := e_376_0
  linear_combination hr

theorem publicBatchWrapper86_f3768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 7) = a (.wire 7 55) * a (.virt 1054) := by
  have c24429 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24430 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24431 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_1
  simp only [← c24429, ← c24430, ← c24431] at e_376_1
  have hr := e_376_1
  linear_combination hr

theorem publicBatchWrapper86_f3769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 11) = a (.wire 7 55) * a (.virt 1055) := by
  have c24432 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24433 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24434 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_2
  simp only [← c24432, ← c24433, ← c24434] at e_376_2
  have hr := e_376_2
  linear_combination hr

theorem publicBatchWrapper86_f3770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 15) = a (.wire 7 55) * a (.virt 1056) := by
  have c24435 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24436 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24437 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_3
  simp only [← c24435, ← c24436, ← c24437] at e_376_3
  have hr := e_376_3
  linear_combination hr

theorem publicBatchWrapper86_f3771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 19) = a (.wire 7 55) * a (.virt 1057) := by
  have c24438 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24439 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24440 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_4
  simp only [← c24438, ← c24439, ← c24440] at e_376_4
  have hr := e_376_4
  linear_combination hr

theorem publicBatchWrapper86_f3772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 23) = a (.wire 7 55) * a (.virt 1058) := by
  have c24441 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24442 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24443 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_5
  simp only [← c24441, ← c24442, ← c24443] at e_376_5
  have hr := e_376_5
  linear_combination hr

theorem publicBatchWrapper86_f3773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 27) = a (.wire 7 55) * a (.virt 1059) := by
  have c24444 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24445 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24446 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_6
  simp only [← c24444, ← c24445, ← c24446] at e_376_6
  have hr := e_376_6
  linear_combination hr

theorem publicBatchWrapper86_f3774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 31) = a (.wire 7 55) * a (.virt 1060) := by
  have c24447 := (publicBatchWrapper86_copies763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24448 := (publicBatchWrapper86_copies764 a h).1
  have c24449 := (publicBatchWrapper86_copies764 a h).2.1
  have e_376_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_7
  simp only [← c24447, ← c24448, ← c24449] at e_376_7
  have hr := e_376_7
  linear_combination hr

theorem publicBatchWrapper86_f3775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 35) = a (.wire 7 55) * a (.virt 1061) := by
  have c24450 := (publicBatchWrapper86_copies764 a h).2.2.1
  have c24451 := (publicBatchWrapper86_copies764 a h).2.2.2.1
  have c24452 := (publicBatchWrapper86_copies764 a h).2.2.2.2.1
  have e_376_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_8
  simp only [← c24450, ← c24451, ← c24452] at e_376_8
  have hr := e_376_8
  linear_combination hr

theorem publicBatchWrapper86_f3776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 39) = a (.wire 7 55) * a (.virt 1062) := by
  have c24453 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.1
  have c24454 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.1
  have c24455 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.1
  have e_376_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_9
  simp only [← c24453, ← c24454, ← c24455] at e_376_9
  have hr := e_376_9
  linear_combination hr

theorem publicBatchWrapper86_f3777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 43) = a (.wire 7 55) * a (.virt 1063) := by
  have c24456 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.1
  have c24457 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.1
  have c24458 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_376_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_10
  simp only [← c24456, ← c24457, ← c24458] at e_376_10
  have hr := e_376_10
  linear_combination hr

theorem publicBatchWrapper86_f3778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 47) = a (.wire 7 55) * a (.virt 1064) := by
  have c24459 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24460 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24461 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_11
  simp only [← c24459, ← c24460, ← c24461] at e_376_11
  have hr := e_376_11
  linear_combination hr

theorem publicBatchWrapper86_f3779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 51) = a (.wire 7 55) * a (.virt 1065) := by
  have c24462 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24463 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24464 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_12
  simp only [← c24462, ← c24463, ← c24464] at e_376_12
  have hr := e_376_12
  linear_combination hr

theorem publicBatchWrapper86_f3780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 55) = a (.wire 7 55) * a (.virt 1066) := by
  have c24465 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24466 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24467 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_13
  simp only [← c24465, ← c24466, ← c24467] at e_376_13
  have hr := e_376_13
  linear_combination hr

theorem publicBatchWrapper86_f3781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 59) = a (.wire 7 55) * a (.virt 1067) := by
  have c24468 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24469 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24470 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_14
  simp only [← c24468, ← c24469, ← c24470] at e_376_14
  have hr := e_376_14
  linear_combination hr

theorem publicBatchWrapper86_f3782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 63) = a (.wire 7 55) * a (.virt 1068) := by
  have c24471 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24472 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24473 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_15
  simp only [← c24471, ← c24472, ← c24473] at e_376_15
  have hr := e_376_15
  linear_combination hr

theorem publicBatchWrapper86_f3783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 67) = a (.wire 7 55) * a (.virt 1069) := by
  have c24474 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24475 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24476 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_376_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_16
  simp only [← c24474, ← c24475, ← c24476] at e_376_16
  have hr := e_376_16
  linear_combination hr

theorem publicBatchWrapper86_f3784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 71) = a (.wire 7 55) * a (.virt 1070) := by
  have c24477 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24478 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24479 := (publicBatchWrapper86_copies764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_376_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_17
  simp only [← c24477, ← c24478, ← c24479] at e_376_17
  have hr := e_376_17
  linear_combination hr

theorem publicBatchWrapper86_f3785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 75) = a (.wire 7 55) * a (.virt 1071) := by
  have c24480 := (publicBatchWrapper86_copies765 a h).1
  have c24481 := (publicBatchWrapper86_copies765 a h).2.1
  have c24482 := (publicBatchWrapper86_copies765 a h).2.2.1
  have e_376_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_18
  simp only [← c24480, ← c24481, ← c24482] at e_376_18
  have hr := e_376_18
  linear_combination hr

theorem publicBatchWrapper86_f3786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 376 79) = a (.wire 7 55) * a (.virt 1072) := by
  have c24483 := (publicBatchWrapper86_copies765 a h).2.2.2.1
  have c24484 := (publicBatchWrapper86_copies765 a h).2.2.2.2.1
  have c24485 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.1
  have e_376_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row376 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_376_19
  simp only [← c24483, ← c24484, ← c24485] at e_376_19
  have hr := e_376_19
  linear_combination hr

theorem publicBatchWrapper86_f3787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 3) = a (.wire 7 55) * a (.virt 1073) := by
  have c24486 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.1
  have c24487 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.1
  have c24488 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.1
  have e_377_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_0
  simp only [← c24486, ← c24487, ← c24488] at e_377_0
  have hr := e_377_0
  linear_combination hr

theorem publicBatchWrapper86_f3788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 7) = a (.wire 7 55) * a (.virt 1074) := by
  have c24489 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.1
  have c24490 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24491 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_1
  simp only [← c24489, ← c24490, ← c24491] at e_377_1
  have hr := e_377_1
  linear_combination hr

theorem publicBatchWrapper86_f3789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 11) = a (.wire 7 55) * a (.virt 1075) := by
  have c24492 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24493 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24494 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_2
  simp only [← c24492, ← c24493, ← c24494] at e_377_2
  have hr := e_377_2
  linear_combination hr

theorem publicBatchWrapper86_f3790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 15) = a (.wire 7 55) * a (.virt 1076) := by
  have c24495 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24496 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24497 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_3
  simp only [← c24495, ← c24496, ← c24497] at e_377_3
  have hr := e_377_3
  linear_combination hr

theorem publicBatchWrapper86_f3791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 19) = a (.wire 7 55) * a (.virt 1077) := by
  have c24498 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24499 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24500 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_4
  simp only [← c24498, ← c24499, ← c24500] at e_377_4
  have hr := e_377_4
  linear_combination hr

theorem publicBatchWrapper86_f3792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 23) = a (.wire 7 55) * a (.virt 1078) := by
  have c24501 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24502 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24503 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_5
  simp only [← c24501, ← c24502, ← c24503] at e_377_5
  have hr := e_377_5
  linear_combination hr

theorem publicBatchWrapper86_f3793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 27) = a (.wire 7 55) * a (.virt 1079) := by
  have c24504 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24505 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24506 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_6
  simp only [← c24504, ← c24505, ← c24506] at e_377_6
  have hr := e_377_6
  linear_combination hr

theorem publicBatchWrapper86_f3794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 31) = a (.wire 7 55) * a (.virt 1080) := by
  have c24507 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24508 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24509 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_7
  simp only [← c24507, ← c24508, ← c24509] at e_377_7
  have hr := e_377_7
  linear_combination hr

theorem publicBatchWrapper86_f3795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 35) = a (.wire 7 55) * a (.virt 1081) := by
  have c24510 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24511 := (publicBatchWrapper86_copies765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24512 := (publicBatchWrapper86_copies766 a h).1
  have e_377_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_8
  simp only [← c24510, ← c24511, ← c24512] at e_377_8
  have hr := e_377_8
  linear_combination hr

theorem publicBatchWrapper86_f3796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 39) = a (.wire 7 55) * a (.virt 1082) := by
  have c24513 := (publicBatchWrapper86_copies766 a h).2.1
  have c24514 := (publicBatchWrapper86_copies766 a h).2.2.1
  have c24515 := (publicBatchWrapper86_copies766 a h).2.2.2.1
  have e_377_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_9
  simp only [← c24513, ← c24514, ← c24515] at e_377_9
  have hr := e_377_9
  linear_combination hr

theorem publicBatchWrapper86_f3797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 43) = a (.wire 7 55) * a (.virt 1083) := by
  have c24516 := (publicBatchWrapper86_copies766 a h).2.2.2.2.1
  have c24517 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.1
  have c24518 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.1
  have e_377_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_10
  simp only [← c24516, ← c24517, ← c24518] at e_377_10
  have hr := e_377_10
  linear_combination hr

theorem publicBatchWrapper86_f3798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 47) = a (.wire 7 55) * a (.virt 1084) := by
  have c24519 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.1
  have c24520 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.1
  have c24521 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.1
  have e_377_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_11
  simp only [← c24519, ← c24520, ← c24521] at e_377_11
  have hr := e_377_11
  linear_combination hr

theorem publicBatchWrapper86_f3799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 51) = a (.wire 7 55) * a (.virt 1085) := by
  have c24522 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24523 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24524 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_12
  simp only [← c24522, ← c24523, ← c24524] at e_377_12
  have hr := e_377_12
  linear_combination hr

theorem publicBatchWrapper86_f3800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 55) = a (.wire 7 55) * a (.virt 1086) := by
  have c24525 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24526 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24527 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_13
  simp only [← c24525, ← c24526, ← c24527] at e_377_13
  have hr := e_377_13
  linear_combination hr

theorem publicBatchWrapper86_f3801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 59) = a (.wire 7 55) * a (.virt 1087) := by
  have c24528 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24529 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24530 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_14
  simp only [← c24528, ← c24529, ← c24530] at e_377_14
  have hr := e_377_14
  linear_combination hr

theorem publicBatchWrapper86_f3802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 63) = a (.wire 7 55) * a (.virt 1088) := by
  have c24531 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24532 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24533 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_15
  simp only [← c24531, ← c24532, ← c24533] at e_377_15
  have hr := e_377_15
  linear_combination hr

theorem publicBatchWrapper86_f3803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 67) = a (.wire 7 55) * a (.virt 1089) := by
  have c24534 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24535 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24536 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_16
  simp only [← c24534, ← c24535, ← c24536] at e_377_16
  have hr := e_377_16
  linear_combination hr

theorem publicBatchWrapper86_f3804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 71) = a (.wire 7 55) * a (.virt 1090) := by
  have c24537 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24538 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24539 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_17
  simp only [← c24537, ← c24538, ← c24539] at e_377_17
  have hr := e_377_17
  linear_combination hr

theorem publicBatchWrapper86_f3805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 75) = a (.wire 7 55) * a (.virt 1091) := by
  have c24540 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24541 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24542 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_377_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_18
  simp only [← c24540, ← c24541, ← c24542] at e_377_18
  have hr := e_377_18
  linear_combination hr

theorem publicBatchWrapper86_f3806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 377 79) = a (.wire 7 55) * a (.virt 1092) := by
  have c24543 := (publicBatchWrapper86_copies766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24544 := (publicBatchWrapper86_copies767 a h).1
  have c24545 := (publicBatchWrapper86_copies767 a h).2.1
  have e_377_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row377 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_377_19
  simp only [← c24543, ← c24544, ← c24545] at e_377_19
  have hr := e_377_19
  linear_combination hr

theorem publicBatchWrapper86_f3807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 3) = a (.wire 7 55) * a (.virt 1093) := by
  have c24546 := (publicBatchWrapper86_copies767 a h).2.2.1
  have c24547 := (publicBatchWrapper86_copies767 a h).2.2.2.1
  have c24548 := (publicBatchWrapper86_copies767 a h).2.2.2.2.1
  have e_378_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_0
  simp only [← c24546, ← c24547, ← c24548] at e_378_0
  have hr := e_378_0
  linear_combination hr

theorem publicBatchWrapper86_f3808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 7) = a (.wire 7 55) * a (.virt 1094) := by
  have c24549 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.1
  have c24550 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.1
  have c24551 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.1
  have e_378_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_1
  simp only [← c24549, ← c24550, ← c24551] at e_378_1
  have hr := e_378_1
  linear_combination hr

theorem publicBatchWrapper86_f3809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 11) = a (.wire 7 55) * a (.virt 1095) := by
  have c24552 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.1
  have c24553 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.1
  have c24554 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_378_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_2
  simp only [← c24552, ← c24553, ← c24554] at e_378_2
  have hr := e_378_2
  linear_combination hr

theorem publicBatchWrapper86_f3810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 15) = a (.wire 7 55) * a (.virt 1096) := by
  have c24555 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24556 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24557 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_3
  simp only [← c24555, ← c24556, ← c24557] at e_378_3
  have hr := e_378_3
  linear_combination hr

theorem publicBatchWrapper86_f3811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 19) = a (.wire 7 55) * a (.virt 1097) := by
  have c24558 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24559 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24560 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_4
  simp only [← c24558, ← c24559, ← c24560] at e_378_4
  have hr := e_378_4
  linear_combination hr

theorem publicBatchWrapper86_f3812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 23) = a (.wire 7 55) * a (.virt 1098) := by
  have c24561 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24562 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24563 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_5
  simp only [← c24561, ← c24562, ← c24563] at e_378_5
  have hr := e_378_5
  linear_combination hr

theorem publicBatchWrapper86_f3813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 27) = a (.wire 7 55) * a (.virt 1099) := by
  have c24564 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24565 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24566 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_6
  simp only [← c24564, ← c24565, ← c24566] at e_378_6
  have hr := e_378_6
  linear_combination hr

theorem publicBatchWrapper86_f3814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 31) = a (.wire 7 55) * a (.virt 1100) := by
  have c24567 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24568 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24569 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_7
  simp only [← c24567, ← c24568, ← c24569] at e_378_7
  have hr := e_378_7
  linear_combination hr

theorem publicBatchWrapper86_f3815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 35) = a (.wire 7 55) * a (.virt 1101) := by
  have c24570 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24571 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24572 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_8
  simp only [← c24570, ← c24571, ← c24572] at e_378_8
  have hr := e_378_8
  linear_combination hr

theorem publicBatchWrapper86_f3816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 39) = a (.wire 7 55) * a (.virt 1102) := by
  have c24573 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24574 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24575 := (publicBatchWrapper86_copies767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_378_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_9
  simp only [← c24573, ← c24574, ← c24575] at e_378_9
  have hr := e_378_9
  linear_combination hr

theorem publicBatchWrapper86_f3817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 43) = a (.wire 7 55) * a (.virt 1103) := by
  have c24576 := (publicBatchWrapper86_copies768 a h).1
  have c24577 := (publicBatchWrapper86_copies768 a h).2.1
  have c24578 := (publicBatchWrapper86_copies768 a h).2.2.1
  have e_378_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_10
  simp only [← c24576, ← c24577, ← c24578] at e_378_10
  have hr := e_378_10
  linear_combination hr

theorem publicBatchWrapper86_f3818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 47) = a (.wire 7 55) * a (.virt 1104) := by
  have c24579 := (publicBatchWrapper86_copies768 a h).2.2.2.1
  have c24580 := (publicBatchWrapper86_copies768 a h).2.2.2.2.1
  have c24581 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.1
  have e_378_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_11
  simp only [← c24579, ← c24580, ← c24581] at e_378_11
  have hr := e_378_11
  linear_combination hr

theorem publicBatchWrapper86_f3819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 51) = a (.wire 7 55) * a (.virt 1105) := by
  have c24582 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.1
  have c24583 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.1
  have c24584 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.1
  have e_378_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_12
  simp only [← c24582, ← c24583, ← c24584] at e_378_12
  have hr := e_378_12
  linear_combination hr

theorem publicBatchWrapper86_f3820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 55) = a (.wire 7 55) * a (.virt 1106) := by
  have c24585 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.1
  have c24586 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24587 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_13
  simp only [← c24585, ← c24586, ← c24587] at e_378_13
  have hr := e_378_13
  linear_combination hr

theorem publicBatchWrapper86_f3821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 59) = a (.wire 7 55) * a (.virt 1107) := by
  have c24588 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24589 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24590 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_14
  simp only [← c24588, ← c24589, ← c24590] at e_378_14
  have hr := e_378_14
  linear_combination hr

theorem publicBatchWrapper86_f3822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 63) = a (.wire 7 55) * a (.virt 1108) := by
  have c24591 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24592 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24593 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_15
  simp only [← c24591, ← c24592, ← c24593] at e_378_15
  have hr := e_378_15
  linear_combination hr

theorem publicBatchWrapper86_f3823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 67) = a (.wire 7 55) * a (.virt 1109) := by
  have c24594 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24595 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24596 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_16
  simp only [← c24594, ← c24595, ← c24596] at e_378_16
  have hr := e_378_16
  linear_combination hr

theorem publicBatchWrapper86_f3824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 71) = a (.wire 7 55) * a (.virt 1110) := by
  have c24597 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24598 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24599 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_17
  simp only [← c24597, ← c24598, ← c24599] at e_378_17
  have hr := e_378_17
  linear_combination hr

theorem publicBatchWrapper86_f3825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 75) = a (.wire 7 55) * a (.virt 1111) := by
  have c24600 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24601 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24602 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_18
  simp only [← c24600, ← c24601, ← c24602] at e_378_18
  have hr := e_378_18
  linear_combination hr

end Plonky2Spec.Generated
